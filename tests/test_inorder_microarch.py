"""
========================================================================
tests/test_inorder_microarch.py
========================================================================
Microarchitecture-specific verification suite for the 5-stage pipelined
in-order RV64GC core (`in-order`, `InOrderRV64GCCoreRTL`), verifying:
  1. Full EX-to-EX, MEM/WB-to-EX, and WB-to-ID integer & FP forwarding
     (back-to-back RAW chains, x0 non-forwarding, store-data forwarding).
  2. Load-use 1-cycle stall correctness (integer and FP loads followed
     immediately by ALU/branch/store/FMA consumers) and stall-during-WB
     operand retention (no lost WB bypass during MEM/FDIV stalls).
  3. Dynamic Branch Prediction Unit (BTB + 2-bit GShare BHT + 8-entry
     RAS): tight loop IPC significantly exceeds non-pipelined `fsm`
     (> 0.80 IPC on taken loop backedges), misprediction squash cancels
     speculative side effects (stores, illegal ops, traps), and call/ret
     nesting exercises the RAS accurately.
  4. Multi-cycle FDIV/FSQRT EX stall concurrent with MEM stalls and FP
     RAW hazards.
  5. I-cache coherence on self-modifying code (store-address snooping
     and `FENCE.I` invalidation).

Author : Moyang Wang (moyangwang@gmail.com)
"""

from rv64gc_linux.sim import run_simulation

from conftest import compile_rv64_asm_to_bin

_ASM_HEADER = r"""
.section .text.init
.global _start

.equ SYSCON_BASE, 0x00100000

.macro PASS
  li t0, SYSCON_BASE
  li t1, 0x5555
  sw t1, 0(t0)
1: j 1b
.endm

.macro FAIL code
  li t0, SYSCON_BASE
  li t1, ((\code << 16) | 0x3333)
  sw t1, 0(t0)
1: j 1b
.endm
"""


def _run_inorder(asm_src: str, max_cycles: int = 50_000, backend: str = "rust_compiled"):
  blob = compile_rv64_asm_to_bin(_ASM_HEADER + asm_src)
  return run_simulation(
      backend=backend,
      core="in-order",
      bios_bytes=blob,
      dram_size=4 * 1024 * 1024,
      mtime_div=4,
      max_cycles=max_cycles,
      quiet=True,
  )


def test_inorder_forwarding_and_load_use_hazards():
  """Verify EX-EX, MEM/WB-EX, WB-ID forwarding, x0 masking, store-data
  forwarding, and back-to-back load-use stalls for both integer and FP."""
  asm = r"""
_start:
  # Enable FPU (mstatus.FS = Initial)
  li t0, (1 << 13)
  csrs mstatus, t0

  # 1. Back-to-back EX->EX RAW chain + x0 must never forward
  li t1, 10
  addi t1, t1, 5        # 15 (EX->EX)
  addi t1, t1, 7        # 22 (EX->EX)
  add  t2, t1, t1       # 44 (EX->EX both operands)
  addi x0, t2, 99       # must NOT forward into x0!
  add  t3, x0, t2       # must be 44, not 143+44
  li   t4, 44
  bne  t3, t4, fail1

  # 2. Load-use hazard into ALU, branch, and store data
  la   s0, scratch
  li   t0, 0x12345678
  sd   t0, 0(s0)
  ld   t1, 0(s0)        # load-use into next instruction!
  addi t2, t1, 1        # must stall 1 cycle and see 0x12345678
  li   t3, 0x12345679
  bne  t2, t3, fail2

  ld   t1, 0(s0)
  bne  t1, t0, fail3    # load-use directly into branch comparator

  ld   t1, 0(s0)
  sd   t1, 8(s0)        # load-use directly into store write-data!
  ld   t2, 8(s0)
  bne  t2, t0, fail4

  # 3. Stall-during-WB forwarding retention (misaligned store stalls MEM
  #    while older WB writes a register needed by EX!)
  li   a0, 100
  addi a1, a0, 23       # a1 = 123 (will be in WB during misaligned sd stall)
  sd   a0, 3(s0)        # misaligned store -> stalls MEM for 16+ cycles
  addi a2, a1, 7        # enters EX right behind sd, depends on a1 in WB!
  li   a3, 130
  bne  a2, a3, fail5

  # 4. FP forwarding + FP load-use + FDIV stall concurrent with MEM
  li   t0, 6
  fcvt.d.l f1, t0       # f1 = 6.0
  li   t0, 2
  fcvt.d.l f2, t0       # f2 = 2.0
  fadd.d   f3, f1, f2   # f3 = 8.0 (EX->EX FP bypass)
  fmul.d   f4, f3, f2   # f4 = 16.0 (EX->EX FP bypass)
  fsd      f4, 16(s0)   # store FP bypassed value
  fld      f5, 16(s0)   # FP load-use
  fdiv.d   f6, f5, f2   # f6 = 8.0 (multi-cycle FDIV immediately after fld!)
  fmadd.d  f7, f6, f2, f1  # 8.0*2.0 + 6.0 = 22.0 (bypass from FDIV!)
  fcvt.l.d t5, f7, rtz
  li   t6, 22
  bne  t5, t6, fail6

  PASS

fail1: FAIL 1
fail2: FAIL 2
fail3: FAIL 3
fail4: FAIL 4
fail5: FAIL 5
fail6: FAIL 6

.section .bss
.align 4
scratch: .space 64
"""
  res = _run_inorder(asm)
  assert res.poweroff and res.exit_code == 0, f"Forwarding/hazard test failed: {res}"


def test_inorder_branch_predictor_ipc_and_mispred_squash():
  """Verify dynamic BTB/BHT/RAS achieves high pipelined IPC (>0.80) on a
  tight loop (far higher than FSM) and cleanly squashes speculative
  side-effects on branch mispredictions."""
  asm = r"""
_start:
  la   s0, sentinel
  sd   x0, 0(s0)

  # 1. Warm up & execute 400-iteration ALU loop (5 insts/iter -> ~2000 insts)
  #    With 0-bubble predicted taken loop branch and 0-bubble ALU bypass,
  #    in-order pipeline should sustain > 0.85 IPC!
  li   t0, 400
  li   t1, 0
  li   t2, 3
  rdcycle   s1
  rdinstret s2
loop:
  add  t1, t1, t2
  addi t2, t2, 1
  xor  t1, t1, t2
  addi t0, t0, -1
  bnez t0, loop
  rdcycle   s3
  rdinstret s4

  sub  s5, s3, s1       # delta cycles
  sub  s6, s4, s2       # delta instret (~2000)

  # Assert IPC > 0.80: 5 * instret > 4 * cycles
  li   t4, 5
  mul  a0, s6, t4
  li   t4, 4
  mul  a1, s5, t4
  bltu a0, a1, fail_ipc

  # 2. Speculative wrong-path store & illegal op must NEVER take effect
  li   t0, 1
  bnez t0, skip_bad     # initially mispredicted not-taken!
  sd   t0, 0(s0)        # MUST BE SQUASHED!
  .word 0xFFFFFFFF      # MUST BE SQUASHED!
skip_bad:
  ld   t3, 0(s0)
  bnez t3, fail_squash

  # 3. Nested function calls exercising 8-entry RAS
  li   a0, 5
  call rec_sum
  li   t4, 15
  bne  a0, t4, fail_ras

  PASS

rec_sum:
  beqz a0, rec_base
  addi sp, sp, -16
  sd   ra, 8(sp)
  sd   a0, 0(sp)
  addi a0, a0, -1
  call rec_sum
  ld   t0, 0(sp)
  ld   ra, 8(sp)
  addi sp, sp, 16
  add  a0, a0, t0
  ret
rec_base:
  ret

fail_ipc:    FAIL 1
fail_squash: FAIL 2
fail_ras:    FAIL 3

.section .bss
.align 4
sentinel: .space 16
_stack:   .space 1024
"""
  # Initialize sp cleanly before nested call
  asm = asm.replace("_start:\n", "_start:\n  la sp, _stack + 1024\n")
  res = _run_inorder(asm)
  assert res.poweroff and res.exit_code == 0, f"BPU/IPC/RAS test failed: {res}"
  ipc = res.instret / res.cycles
  assert ipc > 0.70, f"Expected pipelined IPC > 0.70 overall, got {ipc:.3f} ({res})"


def test_inorder_icache_store_snoop_and_fence_i():
  """Verify store-address I-cache snoop invalidation and FENCE.I coherence."""
  asm = r"""
_start:
  # Call self-modifying function twice: first returns 11, then patched to 99
  call dyn_fn
  li   t0, 11
  bne  a0, t0, fail1

  # Patch `addi a0, x0, 11` -> `addi a0, x0, 99` (0x06300513) WITHOUT fence.i first
  la   t1, dyn_fn
  li   t2, 0x06300513
  sw   t2, 0(t1)
  call dyn_fn
  li   t0, 99
  bne  a0, t0, fail2

  # Patch again to `addi a0, x0, 123` (0x07B00513) WITH fence.i
  li   t2, 0x07B00513
  sw   t2, 0(t1)
  fence.i
  call dyn_fn
  li   t0, 123
  bne  a0, t0, fail3

  PASS

.align 3
.option push
.option norvc
dyn_fn:
  addi a0, x0, 11
  ret
.option pop

fail1: FAIL 1
fail2: FAIL 2
fail3: FAIL 3
"""
  res = _run_inorder(asm)
  assert res.poweroff and res.exit_code == 0, f"I-cache coherence test failed: {res}"
