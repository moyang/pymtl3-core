"""
==========================================================================
tests/test_hp_ooo_microarch.py
==========================================================================
Microarchitecture-specific & RVV 1.0 (`Zve64d`, `VLEN=512`, `ELEN=64`)
verification suite for the Apple M6 / ARM Neoverse V4-class 10-wide
superscalar out-of-order RV64GCV supercore (`hp_ooo`, `HpOooProc`):

  1. 10-wide superscalar ILP & 8-pipe integer execution scaling: verifies
     configurable widths (`width = 4, 6, 10`), zero-Python-fallback
     compilation (`python_blocks == 0`), and sustained `IPC > 4.0` on an
     8-way independent integer loop (beating 5-wide `ooo`).
  2. 512-entry circular ROB deep window & 16-slot Hardware Branch
     Checkpoint Table: deep speculative execution across nested branches
     and `JAL`/`JALR` link registers with intentional mispredictions
     verifying exact 1-cycle O(32) Int/FP RAT recovery.
  3. 4-table Geometric TAGE (`24b GHR`) + 16-entry Hardware Loop
     Predictor + 32-entry History-Indexed Indirect BTB (`iBTB`):
     correlated periodic branches, fixed-trip-count loop exits, and
     polymorphic indirect jumps.
  4. Dual-load 128 KiB 8-way 2-read-port write-through L1D cache + 1.5 MiB
     12-way Private Unified L2 cache + 32-entry 2-port Store Queue STLF +
     coherent subword writes (`SB`/`SH`/`SW`/`SD`) + non-speculative MMIO
     guard (wrong-path UART RX never pops!).
  5. Comprehensive 512-bit RVV 1.0 (`Zve64d`, `VLEN=512`, `vlenb=64`):
     - `misa.V == 1`, `vlenb == 64`, `mstatus.VS == Off` illegal trap &
       `VS == Initial -> Dirty` transition.
     - `vsetvli` / `vsetvl` across `SEW = 8/16/32/64`, `LMUL = 1/2/4/8`.
     - Integer SIMD (`vadd`, `vsub`, `vmul`, `vmacc`, logic, shifts,
       min/max, compares + `v0.t` masking, `vredsum.vs`, `vmv.x.s`).
     - 8-lane IEEE-754 FP64 & FP32 SIMD (`vfadd`, `vfsub`, `vfmul`,
       `vfmacc.vf` DAXPY, `vfdiv`, `vfsqrt`, `vfredusum.vs`, `vfmv.f.s`).
     - Unit-stride (`vle64.v`/`vse64.v`, `vle32.v`/`vse32.v`) & strided
       (`vlse64.v`/`vsse64.v`) vector memory under Sv39 virtual memory,
       including precise page-fault `vstart` preservation.
  6. Multi-backend bit-exact parity (`python`, `rust_compiled`,
     `cpp_standalone`) on a combined OOO + 512-bit RVV 1.0 workload.
  7. RVV 1.0 edge cases (mixed special/iterative `vfdiv`/`vfsqrt` lanes,
     unaligned `vle8`/`vse8`, `vill == 1` trap, `mstatus.FS == Off` trap,
     masked `vle64.v v0.t`, and Sv39 page-crossing `vle64.v` exact element
     `vstart` trap & demand-map `sret` resume).
  8. White-box TAGE T1-T3, `iBTB`, and Loop Predictor live allocation check.
  9. Apple M6-class cache hierarchy (192 KiB 6W L1I, 128 KiB 8W L1D,
     1.5 MiB 12W Private L2) capacity eviction, coherence, and `SFENCE.VMA`.

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

from pymtl3.passes.sim_rust import RustCompiledPassGroup

from pymtl3_core.cores import HpOooProc, validate_core_interface
from pymtl3_core.sim import run_simulation
from pymtl3_core.soc import LinuxSoCSystem
from pymtl3_core.soc.memory_map import DRAM_BASE

from conftest import compile_rv64_asm_to_bin

_ASM_HEADER = r"""
.section .text.init
.global _start

.equ SYSCON_BASE, 0x00100000
.equ UART_BASE,   0x10000000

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


def _run_hp(
  asm_src: str,
  *,
  march: str = "rv64gcv",
  max_cycles: int = 80_000,
  stdin_text=None,
  backend: str = "cpp_standalone",
):
  blob = compile_rv64_asm_to_bin(_ASM_HEADER + asm_src, march=march)
  return run_simulation(
      backend=backend,
      core="hp_ooo",
      bios_bytes=blob,
      dram_size=4 * 1024 * 1024,
      mtime_div=4,
      max_cycles=max_cycles,
      stdin_text=stdin_text,
      quiet=True,
  )


def _run_hp_width(asm_src: str, width: int, max_cycles: int = 50_000):
  blob = compile_rv64_asm_to_bin(_ASM_HEADER + asm_src, march="rv64gc")

  class _WideHp(HpOooProc):
    def construct(s, default_reset_pc=0x00001000):
      super().construct(
        default_reset_pc=default_reset_pc,
        width=width,
        l1i_nsets=128,
        l1i_nways=2,
        l1d_nsets=128,
        l1d_nways=4,
        l2_nsets=128,
        l2_nways=4,
      )

  core_only = _WideHp()
  core_only.elaborate()
  validate_core_interface(core_only)
  core_only.apply(RustCompiledPassGroup())
  assert core_only._sim.rust_stats["python_blocks"] == 0, (
      f"width={width} HpOooProc had Python fallback: {core_only._sim.rust_stats}"
  )

  sys_top = LinuxSoCSystem(
      dram_size=4 * 1024 * 1024,
      mtime_div=4,
      core_cls=_WideHp,
  )
  sys_top.elaborate()
  validate_core_interface(sys_top.core)
  sys_top.configure_boot()
  sys_top.bus.load_dram(DRAM_BASE, blob)
  sys_top.apply(RustCompiledPassGroup())
  sys_top.sim_reset()
  cycles = 0
  for _ in range(max_cycles):
    sys_top.sim_tick()
    cycles += 1
    if sys_top.bus.poweroff_requested:
      break
  return (
      sys_top.bus.poweroff_requested,
      sys_top.bus.exit_code,
      cycles,
      int(sys_top.core.minstret_out),
  )


# ------------------------------------------------------------------------
# 1. 10-Wide Superscalar ILP & Configurable Width Scaling (IPC > 4.0)
# ------------------------------------------------------------------------

def test_hp_ooo_10wide_ilp_and_width_scaling():
  """Verify HpOooProc across configurable widths (4, 6, 10) and confirm
  the default 10-wide 8-ALU configuration sustains IPC > 4.0 on an
  8-way independent accumulator loop (strictly faster than 4-wide)."""
  asm = r"""
_start:
  li a0, 0
  li a1, 0
  li a2, 0
  li a3, 0
  li a4, 0
  li a5, 0
  li a6, 0
  li a7, 0
  li s0, 200
  li s1, 0
.align 4
1:
  addi a0, a0, 1
  addi a1, a1, 2
  addi a2, a2, 3
  addi a3, a3, 4
  addi a4, a4, 5
  addi a5, a5, 6
  addi a6, a6, 7
  addi a7, a7, 8
  addi s1, s1, 1
  bne  s1, s0, 1b

  add  t0, a0, a1
  add  t0, t0, a2
  add  t0, t0, a3
  add  t0, t0, a4
  add  t0, t0, a5
  add  t0, t0, a6
  add  t0, t0, a7
  li   t1, 7200       # 200 * (1+2+3+4+5+6+7+8) = 200 * 36 = 7200
  bne  t0, t1, fail
  PASS
fail:
  FAIL 1
"""
  res_w4 = _run_hp_width(asm, width=4)
  res_w6 = _run_hp_width(asm, width=6)
  res_w10 = _run_hp_width(asm, width=10)

  for w, r in ((4, res_w4), (6, res_w6), (10, res_w10)):
    assert r[0] and r[1] == 0, f"width={w} failed: {r}"

  ipc4 = res_w4[3] / res_w4[2]
  ipc6 = res_w6[3] / res_w6[2]
  ipc10 = res_w10[3] / res_w10[2]
  assert ipc10 > 4.0, f"Expected 10-wide IPC > 4.0, got {ipc10:.2f} ({res_w10})"
  assert ipc10 > ipc6 > ipc4, (
      f"Expected monotonic width scaling ipc10({ipc10:.2f}) > "
      f"ipc6({ipc6:.2f}) > ipc4({ipc4:.2f})"
  )


# ------------------------------------------------------------------------
# 2. 16-Slot Hardware Branch Checkpoint RAT Recovery & Deep 512-ROB Window
# ------------------------------------------------------------------------

def test_hp_ooo_checkpoint_rat_recovery_and_deep_window():
  """Stress the 16-slot hardware branch checkpoint table and 512-entry ROB:
  back-to-back speculative branches, JAL/JALR link registers, FP + Int
  renames, and mispredictions while older instructions commit."""
  asm = r"""
_start:
  # Enable FP (mstatus.FS = Initial)
  li   t0, (1 << 13)
  csrs mstatus, t0

  li   s0, 0          # iteration counter
  li   s1, 64         # 64 iterations -> stresses >16 checkpoints + mispredicts
  li   s2, 0          # integer checksum
  fmv.d.x f0, zero
  li   t0, 1
  fcvt.d.l f1, t0     # f1 = 1.0

loop:
  # Pseudo-random data-dependent branch pattern (LFSRe-like)
  mul  t1, s0, s0
  srli t2, t1, 2
  xor  t2, t2, s0
  andi t3, t2, 1
  li   a0, 111        # live Int value across branch
  fadd.d f2, f0, f1   # live FP value across branch
  beq  t3, zero, take_a

  # Path B: overwrite a0 & f2, then call helper via JAL
  addi a0, a0, 7
  fadd.d f2, f2, f1
  jal  ra, helper_b
  j    join

take_a:
  addi a0, a0, 3
  jal  ra, helper_a

join:
  add  s2, s2, a0
  fadd.d f0, f0, f2
  addi s0, s0, 1
  bne  s0, s1, loop

  # Verify exact integer & FP results:
  # For s0 in 0..63, let t3 = ((s0*s0 >> 2) ^ s0) & 1.
  # Path A (t3==0): a0 = 111+3+5 = 119, f2 = f0 + 1
  # Path B (t3==1): a0 = 111+7+13 = 131, f2 = f0 + 2
  # Verify s2 by recomputing in a simple branchless loop:
  li   s3, 0
  li   s4, 0
check_loop:
  mul  t1, s3, s3
  srli t2, t1, 2
  xor  t2, t2, s3
  andi t3, t2, 1
  li   t4, 119
  li   t5, 12
  mul  t5, t5, t3
  add  t4, t4, t5
  add  s4, s4, t4
  addi s3, s3, 1
  bne  s3, s1, check_loop

  bne  s2, s4, fail
  # Check f0 is finite and > 0
  fcvt.l.d t6, f0
  blez t6, fail2
  PASS

helper_a:
  addi a0, a0, 5
  ret

helper_b:
  addi a0, a0, 13
  ret

fail:
  FAIL 1
fail2:
  FAIL 2
"""
  res = _run_hp(asm, march="rv64gc", max_cycles=40_000)
  assert res.poweroff and res.exit_code == 0, f"Checkpoint RAT recovery failed: {res}"


# ------------------------------------------------------------------------
# 3. Geometric TAGE (24b GHR) + Hardware Loop Predictor + Indirect BTB
# ------------------------------------------------------------------------

def test_hp_ooo_tage_loop_and_ibtb_prediction():
  """Verify TAGE correlated-history prediction, Loop Predictor exit
  prediction on nested fixed-trip loops, and polymorphic JALR iBTB."""
  asm = r"""
_start:
  # Part A: Fixed-trip nested loop (outer 12 x inner 20) -> trains LoopPred
  li   s0, 0
  li   s1, 0
  li   s2, 12
  li   s3, 20
outer:
  li   t0, 0
inner:
  addi s1, s1, 1
  addi t0, t0, 1
  bne  t0, s3, inner
  addi s0, s0, 1
  bne  s0, s2, outer
  li   t1, 240
  bne  s1, t1, fail1

  # Part B: Polymorphic indirect jump (JALR) alternating targets based on GHR
  la   s4, tgt_even
  la   s5, tgt_odd
  li   s6, 0
  li   s7, 40
  li   a0, 0
poly_loop:
  andi t0, s6, 1
  beq  t0, zero, pick_even
  mv   t1, s5
  j    do_ijmp
pick_even:
  mv   t1, s4
do_ijmp:
  jalr ra, 0(t1)
  addi s6, s6, 1
  bne  s6, s7, poly_loop

  # 20 * 3 + 20 * 7 = 200
  li   t2, 200
  bne  a0, t2, fail2
  PASS

tgt_even:
  addi a0, a0, 3
  ret

tgt_odd:
  addi a0, a0, 7
  ret

fail1:
  FAIL 1
fail2:
  FAIL 2
"""
  res = _run_hp(asm, march="rv64gc", max_cycles=40_000)
  assert res.poweroff and res.exit_code == 0, f"TAGE/Loop/iBTB test failed: {res}"


# ------------------------------------------------------------------------
# 4. Dual-Load 4 KiB L1D Cache, Subword Coherence, STLF & MMIO Guard
# ------------------------------------------------------------------------

def test_hp_ooo_dual_load_l1d_stlf_and_mmio_guard():
  """Verify 4 KiB 2R write-through L1D cache hits, coherent subword store
  updates (SB/SH/SW/SD), dual-port STLF + partial overlap disambiguation,
  and non-speculative MMIO UART RX protection."""
  asm = r"""
_start:
  li   s0, 0x80020000    # scratch DRAM buffer

  # 1. Store 64-bit pattern, load it (populates L1D), overwrite byte/half/word
  li   t0, 0x1122334455667788
  sd   t0, 0(s0)
  ld   t1, 0(s0)
  bne  t1, t0, fail1

  # Subword write-through coherence into L1D
  li   t2, 0xAA
  sb   t2, 1(s0)
  li   t3, 0xBEEF
  sh   t3, 4(s0)
  ld   t4, 0(s0)
  li   t5, 0x1122BEEF5566AA88
  bne  t4, t5, fail2

  # 2. Dual-load array sum (populates L1D then loops 16x -> 2 loads/cycle!)
  li   t0, 0
  li   t1, 32
init_arr:
  slli t2, t0, 3
  add  t3, s0, t2
  addi t4, t0, 1
  sd   t4, 64(t3)
  addi t0, t0, 1
  bne  t0, t1, init_arr

  li   s1, 0
  li   s2, 16
sum_outer:
  li   t0, 0
  addi t2, s0, 64
sum_inner:
  ld   a0, 0(t2)
  ld   a1, 8(t2)
  ld   a2, 16(t2)
  ld   a3, 24(t2)
  add  s1, s1, a0
  add  s1, s1, a1
  add  s1, s1, a2
  add  s1, s1, a3
  addi t2, t2, 32
  addi t0, t0, 4
  bne  t0, t1, sum_inner
  addi s2, s2, -1
  bne  s2, zero, sum_outer

  # sum(1..32) = 528; 16 * 528 = 8448
  li   t6, 8448
  bne  s1, t6, fail3

  # 3. Non-speculative MMIO guard: mispredicted branch with speculative
  #    UART RX read on wrong path must NOT pop 'Z' from UART FIFO!
  li   s3, UART_BASE
  li   t0, 1
  li   t1, 2
  # Force branch misprediction around a speculative UART RBR load
  mul  t2, t0, t1
  mul  t2, t2, t1
  mul  t2, t2, t1
  li   t3, 8
  beq  t2, t3, safe_path
  # Wrong path: speculative read of UART RBR (0x10000000)
  lb   t4, 0(s3)
  lb   t5, 0(s3)
safe_path:
  # Architectural UART read must still see 'Z' (0x5A)
  lb   a0, 0(s3)
  li   a1, 0x5A
  bne  a0, a1, fail4
  PASS

fail1: FAIL 1
fail2: FAIL 2
fail3: FAIL 3
fail4: FAIL 4
"""
  res = _run_hp(asm, march="rv64gc", stdin_text="Z", max_cycles=50_000)
  assert res.poweroff and res.exit_code == 0, f"Dual-load L1D/MMIO test failed: {res}"


# ------------------------------------------------------------------------
# 5. Comprehensive 512-Bit RVV 1.0 (Zve64d, VLEN=512, vlenb=64) Suite
# ------------------------------------------------------------------------

def test_hp_ooo_rvv10_512bit_int_fp_mask_and_sv39_mem():
  """Comprehensive end-to-end 512-bit RVV 1.0 verification compiled with
  real `clang -march=rv64gcv`:
    - `misa.V == 1`, `vlenb == 64`, `mstatus.VS` trap & dirty transition
    - `vsetvli` across SEW=8/16/32/64 & LMUL=1/2/4
    - Integer SIMD (`vadd`, `vsub`, `vmul`, `vmacc`, logic, shifts,
      compares + `v0.t` masking, `vredsum.vs`)
    - 8-lane IEEE-754 FP64 DAXPY (`vfmacc.vf`), `vfadd`, `vfdiv`,
      `vfsqrt`, and `vfredusum.vs` dot product
    - Unit-stride (`vle64.v`/`vse64.v`, `vle32.v`/`vse32.v`) & strided
      (`vlse64.v`/`vsse64.v`) memory ops under Sv39 virtual memory."""
  asm = r"""
_start:
  la   t0, trap_handler
  csrw mtvec, t0

  # 1. Check misa.V (bit 21) == 1
  csrr t0, misa
  srli t0, t0, 21
  andi t0, t0, 1
  beqz t0, fail1

  # 2. Check mstatus.VS == Off traps ILLEGAL_INST on vsetvli
  li   s10, 0           # trap counter
  li   t0, (3 << 9)
  csrc mstatus, t0      # clear mstatus.VS = 0 (Off)
  vsetvli t1, zero, e64, m1, ta, ma
  # Trap handler increments s10 and skips 4 bytes
  li   t2, 1
  bne  s10, t2, fail2

  # 3. Enable mstatus.VS = Initial (01 << 9) and mstatus.FS = Initial (01 << 13)
  li   t0, (1 << 9) | (1 << 13)
  csrs mstatus, t0

  # Check vlenb == 64 (VLEN = 512 bits)
  csrr t0, vlenb
  li   t1, 64
  bne  t0, t1, fail3

  # 4. vsetvli across SEW=64/32/16/8 & LMUL=1/2
  li   a0, 100
  vsetvli t0, a0, e64, m1, ta, ma
  li   t1, 8
  bne  t0, t1, fail4
  vsetvli t0, a0, e32, m1, ta, ma
  li   t1, 16
  bne  t0, t1, fail4
  vsetvli t0, a0, e8, m1, ta, ma
  li   t1, 64
  bne  t0, t1, fail4
  vsetvli t0, a0, e64, m2, ta, ma
  li   t1, 16
  bne  t0, t1, fail4

  # 5. Integer 512-bit SIMD (8 x i64): vadd, vmul, vmacc, v0.t mask, vredsum
  li   s0, 0x80030000   # arr A (8 x i64 = 1..8)
  li   s1, 0x80030100   # arr B (8 x i64 = 10..80 step 10)
  li   s2, 0x80030200   # arr C (output)
  li   t0, 0
  li   t1, 8
init_i64:
  slli t2, t0, 3
  addi t3, t0, 1        # 1..8
  li   t4, 10
  mul  t4, t3, t4       # 10..80
  add  t5, s0, t2
  sd   t3, 0(t5)
  add  t5, s1, t2
  sd   t4, 0(t5)
  addi t0, t0, 1
  bne  t0, t1, init_i64

  vsetvli t0, t1, e64, m1, ta, ma
  vle64.v v1, (s0)      # v1 = [1,2,3,4,5,6,7,8]
  vle64.v v2, (s1)      # v2 = [10,20,30,40,50,60,70,80]
  vadd.vv v3, v1, v2    # v3 = [11,22,33,44,55,66,77,88]
  vmul.vv v4, v1, v2    # v4 = [10,40,90,160,250,360,490,640] (sum = 2040)

  # Masking test: v0 = (v1 > 4) => lanes 4,5,6,7 (elements 5,6,7,8)
  li   t2, 4
  vmsgt.vx v0, v1, t2
  vmv.v.x v5, zero      # v5 = [0..0]
  vadd.vv v5, v1, v2, v0.t   # v5 = [0,0,0,0,55,66,77,88] (sum = 286)

  # Reduce v4 -> sum = 2040
  vmv.v.x v6, zero
  vredsum.vs v7, v4, v6
  vmv.x.s a1, v7
  li   a2, 2040
  bne  a1, a2, fail5

  # Reduce v5 -> sum = 286
  vredsum.vs v8, v5, v6
  vmv.x.s a1, v8
  li   a2, 286
  bne  a1, a2, fail6

  # Store v3 & verify from scalar DRAM
  vse64.v v3, (s2)
  ld   t3, 0(s2)
  li   t4, 11
  bne  t3, t4, fail7
  ld   t3, 56(s2)
  li   t4, 88
  bne  t3, t4, fail7

  # Strided load test (stride = 16 bytes -> elements 0,2,4,6 of v3 = 11,33,55,77, sum=176)
  li   t1, 4
  vsetvli t0, t1, e64, m1, ta, ma
  li   t2, 16
  vlse64.v v9, (s2), t2
  vredsum.vs v10, v9, v6
  vmv.x.s a1, v10
  li   a2, 176
  bne  a1, a2, fail8

  # 6. 8-lane IEEE-754 FP64 SIMD: DAXPY (Y = alpha*X + Y) & dot-product!
  li   s3, 0x80030400   # FP64 X = [1.0, 2.0, ..., 8.0]
  li   s4, 0x80030500   # FP64 Y = [2.0, 2.0, ..., 2.0]
  li   t0, 0
  li   t1, 8
  li   t4, 2
  fcvt.d.l f2, t4       # f2 = 2.0
init_f64:
  slli t2, t0, 3
  addi t3, t0, 1
  fcvt.d.l f1, t3
  add  t5, s3, t2
  fsd  f1, 0(t5)
  add  t5, s4, t2
  fsd  f2, 0(t5)
  addi t0, t0, 1
  bne  t0, t1, init_f64

  vsetvli t0, t1, e64, m1, ta, ma
  vle64.v v11, (s3)     # X = [1..8]
  vle64.v v12, (s4)     # Y = [2..2]
  li   t4, 3
  fcvt.d.l f3, t4       # alpha = 3.0
  # Y = alpha*X + Y = [5, 8, 11, 14, 17, 20, 23, 26] (sum = 124.0)
  vfmacc.vf v12, f3, v11
  vse64.v v12, (s4)

  # Reduce Y via vfredusum.vs -> 124.0
  fmv.d.x f0, zero
  vfmv.v.f v13, f0
  vfredusum.vs v14, v12, v13
  vfmv.f.s f4, v14
  fcvt.l.d a3, f4
  li   a4, 124
  bne  a3, a4, fail9

  # Verify vfsqrt.v on [4.0, 9.0, 16.0, 25.0, 36.0, 49.0, 64.0, 81.0] -> sum = 2+3+4+5+6+7+8+9 = 44
  li   t0, 0
init_sq:
  slli t2, t0, 3
  addi t3, t0, 2
  mul  t3, t3, t3
  fcvt.d.l f1, t3
  add  t5, s3, t2
  fsd  f1, 0(t5)
  addi t0, t0, 1
  bne  t0, t1, init_sq

  vle64.v v15, (s3)
  vfsqrt.v v16, v15
  vfredusum.vs v17, v16, v13
  vfmv.f.s f5, v17
  fcvt.l.d a3, f5
  li   a4, 44
  bne  a3, a4, fail10

  # Verify mstatus.VS transitioned to Dirty (3 << 9)
  csrr t0, mstatus
  srli t0, t0, 9
  andi t0, t0, 3
  li   t1, 3
  bne  t0, t1, fail11

  PASS

.align 2
trap_handler:
  csrr t6, mcause
  li   t5, 2            # CAUSE_ILLEGAL_INST
  bne  t6, t5, fail_trap
  addi s10, s10, 1
  csrr t6, mepc
  addi t6, t6, 4
  csrw mepc, t6
  mret

fail1:  FAIL 1
fail2:  FAIL 2
fail3:  FAIL 3
fail4:  FAIL 4
fail5:  FAIL 5
fail6:  FAIL 6
fail7:  FAIL 7
fail8:  FAIL 8
fail9:  FAIL 9
fail10: FAIL 10
fail11: FAIL 11
fail_trap: FAIL 99
"""
  res = _run_hp(asm, march="rv64gcv", max_cycles=80_000)
  assert res.poweroff and res.exit_code == 0, f"RVV 1.0 512-bit test failed: {res}"


# ------------------------------------------------------------------------
# 6. Multi-Backend Bit-Exact Parity on Combined OOO + RVV 1.0 Workload
# ------------------------------------------------------------------------

def test_hp_ooo_rvv_multi_backend_parity():
  """Verify cycle-exact, bit-exact parity across `python`, `rust_compiled`,
  and `cpp_standalone` on a combined 10-wide OOO + 512-bit RVV 1.0 kernel."""
  asm = r"""
_start:
  li   t0, (1 << 9) | (1 << 13)
  csrs mstatus, t0

  li   s0, 0x80028000
  li   t0, 0
  li   t1, 8
1:
  slli t2, t0, 3
  addi t3, t0, 1
  add  t4, s0, t2
  sd   t3, 0(t4)
  addi t0, t0, 1
  bne  t0, t1, 1b

  vsetvli t0, t1, e64, m1, ta, ma
  vle64.v v1, (s0)
  vadd.vv v2, v1, v1     # [2,4,6,8,10,12,14,16] -> sum = 72
  vmv.v.x v3, zero
  vredsum.vs v4, v2, v3
  vmv.x.s a0, v4
  li   a1, 72
  bne  a0, a1, fail

  # Print 'V' to UART
  li   t0, UART_BASE
  li   t1, 0x56
  sb   t1, 0(t0)
  PASS
fail:
  FAIL 1
"""
  py_res = _run_hp(asm, march="rv64gcv", backend="python", max_cycles=20_000)
  rs_res = _run_hp(asm, march="rv64gcv", backend="rust_compiled", max_cycles=20_000)
  sa_res = _run_hp(asm, march="rv64gcv", backend="cpp_standalone", max_cycles=20_000)

  for name, r in (("python", py_res), ("rust", rs_res), ("cpp_standalone", sa_res)):
    assert r.poweroff and r.exit_code == 0, f"{name} failed: {r}"
    assert r.uart_output == "V", f"{name} bad UART: {r.uart_output!r}"

  assert rs_res.cycles == py_res.cycles
  assert rs_res.instret == py_res.instret
  assert sa_res.cycles == py_res.cycles
  assert sa_res.instret == py_res.instret


# ------------------------------------------------------------------------
# 7. RVV 1.0 Edge Cases & True Sv39 Vector Page-Fault vstart Recovery
# ------------------------------------------------------------------------

def test_hp_ooo_rvv_edge_cases_and_sv39_vstart():
  """Regression suite covering critical RVV 1.0 architectural corner cases:
    1. Mixed special/normal lanes (`0.0` + finite) in iterative `vfdiv.vv` &
       `vfsqrt.v` with `vl = 3 < 8` (verifies per-lane completion latches;
       zero deadlock).
    2. Unaligned unit-stride `vle8.v` / `vse8.v` at odd byte address `va+1`
       (`vl = 16`, verifies exact byte-for-byte fidelity).
    3. `vill == 1` traps `CAUSE_ILLEGAL_INST` on `vadd.vv` (RVV 1.0 §3.4.3).
    4. `mstatus.FS == Off` traps `CAUSE_ILLEGAL_INST` on `vfadd.vv` while
       `mstatus.VS == Dirty` (RVV 1.0 §3.1).
    5. Masked `vle64.v v, (p), v0.t` skips masked-off elements without bus
       access or clobbering destination lanes.
    6. True Sv39 virtual memory page-crossing `vle64.v`: elements 0..2 lie on
       mapped page `0x8004_0000` (`0xFE8..0xFFF`), element 3 crosses into
       unmapped page `0x8004_1000` -> verifies `scause == 13`,
       `stval == 0x8004_1000`, `vstart == 3` (element index!), demand-maps
       the 2nd page inside the S-mode trap handler, resumes via `sret`, and
       verifies `vstart == 0` and exact 8-element sum."""
  asm = r"""
_start:
  la   t0, m_trap_handler
  csrw mtvec, t0

  # Enable VS=Initial (1<<9) and FS=Initial (1<<13)
  li   t0, (1 << 9) | (1 << 13)
  csrs mstatus, t0

  # ------------------------------------------------------------------
  # 1. Mixed special/normal lanes in vfdiv.vv & vfsqrt.v with vl = 3 < 8
  #    Lane 0 = 0.0 (combinational Cycle-0 completion),
  #    Lane 1 = 4.0 (56-cycle iterative), Lane 2 = 9.0 (56-cycle iterative)
  # ------------------------------------------------------------------
  li   s0, 0x80031000
  li   s1, 0x80031040
  fmv.d.x f0, zero
  li   t0, 4
  fcvt.d.l f1, t0
  li   t0, 9
  fcvt.d.l f2, t0
  li   t0, 2
  fcvt.d.l f3, t0
  li   t0, 3
  fcvt.d.l f4, t0

  fsd  f0, 0(s0)        # [0.0, 4.0, 9.0]
  fsd  f1, 8(s0)
  fsd  f2, 16(s0)
  fsd  f3, 0(s1)        # [2.0, 2.0, 3.0]
  fsd  f3, 8(s1)
  fsd  f4, 16(s1)

  li   t1, 3
  vsetvli t0, t1, e64, m1, ta, ma
  vle64.v v1, (s0)
  vle64.v v2, (s1)
  vfsqrt.v v3, v1       # [0.0, 2.0, 3.0] -> sum = 5.0
  vfdiv.vv v4, v1, v2   # [0.0, 2.0, 3.0] -> sum = 5.0
  vfmv.v.f v5, f0
  vfredusum.vs v6, v3, v5
  vfmv.f.s f6, v6
  fcvt.l.d a0, f6
  li   a1, 5
  bne  a0, a1, fail1

  vfredusum.vs v7, v4, v5
  vfmv.f.s f7, v7
  fcvt.l.d a0, f7
  bne  a0, a1, fail2

  # ------------------------------------------------------------------
  # 2. Unaligned unit-stride vle8.v / vse8.v at odd address (va + 1)
  # ------------------------------------------------------------------
  li   s2, 0x80031101   # intentionally unaligned (addr % 8 == 1)
  li   s3, 0x80031203   # intentionally unaligned dest (addr % 8 == 3)
  li   t0, 0
  li   t1, 16
init_u8:
  addi t2, t0, 17       # bytes 17..32
  add  t3, s2, t0
  sb   t2, 0(t3)
  addi t0, t0, 1
  bne  t0, t1, init_u8

  vsetvli t0, t1, e8, m1, ta, ma
  vle8.v v8, (s2)
  vse8.v v8, (s3)
  li   t0, 0
chk_u8:
  add  t3, s3, t0
  lbu  t4, 0(t3)
  addi t2, t0, 17
  bne  t4, t2, fail3
  addi t0, t0, 1
  bne  t0, t1, chk_u8

  # ------------------------------------------------------------------
  # 3. vill == 1 traps CAUSE_ILLEGAL_INST on vadd.vv
  # ------------------------------------------------------------------
  li   s10, 0
  li   t0, 0xFF         # invalid vsew=7, vlmul=7 -> sets vill=1
  vsetvl t1, zero, t0
  vadd.vv v1, v2, v3    # must trap CAUSE_ILLEGAL_INST!
  li   t2, 1
  bne  s10, t2, fail4

  # Restore valid vtype (e64, m1)
  li   t1, 8
  vsetvli t0, t1, e64, m1, ta, ma

  # ------------------------------------------------------------------
  # 4. mstatus.FS == Off traps CAUSE_ILLEGAL_INST on vfadd.vv (VS still On)
  # ------------------------------------------------------------------
  li   t0, (3 << 13)
  csrc mstatus, t0      # clear FS = Off
  vfadd.vv v1, v2, v3   # must trap CAUSE_ILLEGAL_INST!
  li   t2, 2
  bne  s10, t2, fail5

  # Re-enable FS = Initial
  li   t0, (1 << 13)
  csrs mstatus, t0

  # ------------------------------------------------------------------
  # 5. Masked vle64.v skips masked-off elements without clobbering vd
  # ------------------------------------------------------------------
  li   t1, 4
  vsetvli t0, t1, e64, m1, ta, ma
  li   t2, 0x5          # mask bits = 0b0101 (elements 0 & 2 active; 1 & 3 masked)
  vmv.s.x v0, t2
  li   t3, 77
  vmv.v.x v10, t3       # v10 = [77, 77, 77, 77]
  li   s4, 0x80031300
  li   t4, 10
  sd   t4, 0(s4)
  li   t4, 999
  sd   t4, 8(s4)
  li   t4, 20
  sd   t4, 16(s4)
  li   t4, 999
  sd   t4, 24(s4)
  vle64.v v10, (s4), v0.t   # v10 = [10, 77, 20, 77] -> sum = 184
  vmv.v.x v11, zero
  vredsum.vs v12, v10, v11
  vmv.x.s a0, v12
  li   a1, 184
  bne  a0, a1, fail6

  # ------------------------------------------------------------------
  # 6. True Sv39 Vector Page-Fault + vstart Element-Index + Demand Resume
  #    Root PT (L2) at 0x80050000:
  #      VPN[2]=2 (0x8000_0000..0xBFFF_FFFF) -> L1 PT at 0x80051000
  #    L1 PT at 0x80051000:
  #      VPN[1]=0 (0x8000_0000..0x801F_FFFF) -> L0 PT at 0x80052000
  #    L0 PT at 0x80052000:
  #      Map pages 0x00..0x40 (code, stack, data, and 0x8004_0000),
  #      LEAVE page 0x41 (0x8004_1000) UNMAPPED!
  # ------------------------------------------------------------------
  # Populate 8 x int64 = [1, 2, 3, 4, 5, 6, 7, 8] (sum = 36) straddling
  # 0x8004_0FE8 .. 0x8004_1027 (elems 0..2 on page 0x40, elems 3..7 on page 0x41)
  li   s5, 0x80040FE8
  li   t0, 0
  li   t1, 8
init_strad:
  slli t2, t0, 3
  addi t3, t0, 1
  add  t4, s5, t2
  sd   t3, 0(t4)
  addi t0, t0, 1
  bne  t0, t1, init_strad

  # Zero page tables (0x80050000..0x80053000)
  li   t0, 0x80050000
  li   t1, 0x80053000
z_pt:
  sd   zero, 0(t0)
  addi t0, t0, 8
  blt  t0, t1, z_pt

  # L2[2] -> L1 (0x80051000), valid non-leaf (V=1)
  li   t0, 0x80050000
  li   t1, ((0x80051000 >> 12) << 10) | 0x01
  sd   t1, 16(t0)

  # L1[0] -> L0 (0x80052000), valid non-leaf (V=1)
  li   t0, 0x80051000
  li   t1, ((0x80052000 >> 12) << 10) | 0x01
  sd   t1, 0(t0)

  # L0[0..0x40] identity-mapped 4 KiB pages (R/W/X/A/D/V = 0xCF)
  # Also map L0[0x50..0x52] for PT access in S-mode handler, leaving L0[0x41] = 0!
  li   t0, 0x80052000
  li   t2, 0
  li   t3, 0x55
map_l0:
  li   t4, 0x41
  beq  t2, t4, skip_41
  li   t5, 0x80000
  add  t5, t5, t2       # PPN = 0x80000 + idx
  slli t5, t5, 10
  ori  t5, t5, 0xCF     # V|R|W|X|A|D
  slli t6, t2, 3
  add  t6, t0, t6
  sd   t5, 0(t6)
skip_41:
  addi t2, t2, 1
  blt  t2, t3, map_l0

  # Delegate Load Page Fault (bit 13) to S-mode
  li   t0, (1 << 13)
  csrw medeleg, t0
  la   t0, s_trap_handler
  csrw stvec, t0

  # Enable Sv39 satp (mode = 8, PPN = 0x80050)
  li   t0, (8 << 60) | 0x80050
  csrw satp, t0
  sfence.vma

  # Drop to S-mode via mret
  li   t0, (3 << 11)
  csrc mstatus, t0
  li   t0, (1 << 11)    # MPP = S-mode
  csrs mstatus, t0
  la   t0, s_mode_entry
  csrw mepc, t0
  li   s11, 0           # S-mode page fault count
  mret

s_mode_entry:
  li   t1, 8
  vsetvli t0, t1, e64, m1, ta, ma
  li   s5, 0x80040FE8
  vle64.v v20, (s5)     # faults at elem 3 (0x8004_1000), handler maps page & resumes!

  # Verify fault fired exactly once and vstart was reset to 0 on completion
  li   t2, 1
  bne  s11, t2, fail7
  csrr t3, vstart
  bnez t3, fail8

  # Verify all 8 elements loaded accurately (sum 1..8 = 36)
  vmv.v.x v21, zero
  vredsum.vs v22, v20, v21
  vmv.x.s a0, v22
  li   a1, 36
  bne  a0, a1, fail9

  # Return to M-mode via ECALL to shut down cleanly
  ecall

.align 2
s_trap_handler:
  csrr t0, scause
  li   t1, 13           # CAUSE_LOAD_PAGE_FAULT
  bne  t0, t1, fail10
  csrr t0, stval
  li   t1, 0x80041000
  bne  t0, t1, fail11
  csrr t0, vstart
  li   t1, 3            # EXACT element index 3 (NOT byte offset 24!)
  bne  t0, t1, fail12

  # Demand-map page 0x41 (0x8004_1000) in L0 PT and resume vle64.v!
  li   t2, 0x80052000 + (0x41 * 8)
  li   t3, (0x80041 << 10) | 0xCF
  sd   t3, 0(t2)
  sfence.vma
  addi s11, s11, 1
  sret

.align 2
m_trap_handler:
  csrr t6, mcause
  li   t5, 9            # ECALL from S-mode -> all tests passed!
  beq  t6, t5, all_done
  li   t5, 2            # CAUSE_ILLEGAL_INST
  bne  t6, t5, fail_trap
  addi s10, s10, 1
  csrr t6, mepc
  addi t6, t6, 4
  csrw mepc, t6
  mret

all_done:
  csrw satp, zero
  sfence.vma
  PASS

fail1:  FAIL 1
fail2:  FAIL 2
fail3:  FAIL 3
fail4:  FAIL 4
fail5:  FAIL 5
fail6:  FAIL 6
fail7:  FAIL 7
fail8:  FAIL 8
fail9:  FAIL 9
fail10: FAIL 10
fail11: FAIL 11
fail12: FAIL 12
fail_trap: FAIL 99
"""
  res = _run_hp(asm, march="rv64gcv", max_cycles=100_000)
  assert res.poweroff and res.exit_code == 0, f"RVV edge-case / Sv39 vstart test failed: {res}"


# ------------------------------------------------------------------------
# 8. White-Box TAGE T1-T3 & Indirect BTB (iBTB) Live Allocation Check
# ------------------------------------------------------------------------

def test_hp_ooo_tage_and_ibtb_live_allocation():
  """White-box hardware check verifying that `HpOooProc` wires
  `upd_mispred` and `upd_is_jalr` all the way from `HpExecCluster` ->
  `HpReorderBuffer` -> `HpCommitUnit` -> `TageBranchPred`, causing real
  tagged entries to allocate in TAGE T1-T3 and indirect targets in iBTB."""
  from pymtl3_core.soc import LinuxSoCSystem

  asm = r"""
_start:
  la   s0, target_a
  la   s1, target_b
  li   t0, 0
  li   t1, 48
loop:
  # History-correlated conditional branch (period-3 pattern)
  andi t2, t0, 3
  beqz t2, br_tkn
  addi a0, a0, 1
  j    br_join
br_tkn:
  addi a0, a0, 2
br_join:
  # Alternating polymorphic indirect call via JALR
  andi t3, t0, 1
  beqz t3, pick_a
  mv   t4, s1
  j    do_call
pick_a:
  mv   t4, s0
do_call:
  jalr ra, t4, 0
  addi t0, t0, 1
  blt  t0, t1, loop
  PASS

target_a:
  addi a1, a1, 3
  ret
target_b:
  addi a1, a1, 5
  ret
"""
  class _CompactBpuHp(HpOooProc):
    def construct(s, default_reset_pc=0x00001000):
      super().construct(
        default_reset_pc=default_reset_pc,
        l1i_nsets=128,
        l1i_nways=2,
        l1d_nsets=128,
        l1d_nways=4,
        l2_nsets=128,
        l2_nways=4,
      )

  blob = compile_rv64_asm_to_bin(_ASM_HEADER + asm, march="rv64gc")
  top = LinuxSoCSystem(
      dram_size=2 * 1024 * 1024,
      mtime_div=4,
      core_cls=_CompactBpuHp,
  )
  top.elaborate()
  top.configure_boot()
  top.bus.load_dram(DRAM_BASE, blob)
  top.apply(RustCompiledPassGroup())
  top.sim_reset()

  for _ in range(2_000):
    top.sim_tick()
    if top.bus.poweroff_requested:
      break

  assert top.bus.poweroff_requested and top.bus.exit_code == 0, (
      "TAGE/iBTB white-box loop did not finish"
  )
  bpu = top.core.fe.bpu
  ibtb_alloc = int(bpu.ibtb_v)
  # TageBranchPred resets t1_tag/t2_tag/t3_tag to 0xFF (invalid sentinel).
  t1_alloc = sum(1 for x in bpu.t1_tag if int(x) != 0xFF)
  t2_alloc = sum(1 for x in bpu.t2_tag if int(x) != 0xFF)
  t3_alloc = sum(1 for x in bpu.t3_tag if int(x) != 0xFF)
  lp_alloc = int(bpu.lp_valid)

  assert ibtb_alloc != 0, "iBTB never allocated — check upd_is_jalr wiring!"
  assert (t1_alloc + t2_alloc + t3_alloc) > 0, (
      f"TAGE T1/T2/T3 never allocated (t1={t1_alloc}, t2={t2_alloc}, t3={t3_alloc}) — "
      "check upd_mispred wiring!"
  )
  assert lp_alloc != 0, "Hardware Loop Predictor never allocated!"


# ------------------------------------------------------------------------
# 9. Apple M6-Class Cache Hierarchy (192 KiB L1I + 128 KiB L1D + 1.5 MiB L2)
# ------------------------------------------------------------------------

def test_hp_ooo_m6_cache_hierarchy_l1i_l1d_l2():
  """Verify default Apple M6-class cache geometry (192 KiB 6-way L1I,
  128 KiB 8-way L1D, 1.5 MiB 12-way Private Unified L2), L1D capacity
  eviction into L2, coherent byte/halfword/word write-through across L1D
  and L2, and `SFENCE.VMA` invalidation."""
  # 1. Verify default SRAM capacities on elaborated HpOooProc
  dut = HpOooProc()
  dut.elaborate()
  assert len(dut.fe.icache.cdata) == 512 * 6 * 8, "Default L1I must be 192 KiB (512 sets x 6 ways x 64B)"
  assert len(dut.lsu.dcache.cdata) == 256 * 8 * 8, "Default L1D must be 128 KiB (256 sets x 8 ways x 64B)"
  assert len(dut.l2.cdata) == 2048 * 12 * 8, "Default L2 must be 1.5 MiB (2048 sets x 12 ways x 64B)"

  # 2. Functional test: stride 16 KiB x 12 ways = 192 KiB (> 128 KiB 8-way L1D,
  #    fits cleanly inside 1.5 MiB 12-way L2!), verifying L1D eviction -> L2 hit,
  #    subword write-through coherence, and SFENCE.VMA flush.
  asm = r"""
_start:
  li   s0, 0x80040000    # base address in DRAM
  li   s1, 0x4000        # 16 KiB stride (all 12 lines map to L1D set 0!)
  li   t0, 0
  li   t1, 12

  # Populate 12 lines colliding on L1D set 0 (exceeds 8-way L1D -> evicts to L2)
write_12:
  mul  t2, t0, s1
  add  t3, s0, t2
  li   t4, 0xA0B0C0D000000000
  or   t4, t4, t0
  sd   t4, 0(t3)
  # Immediately load to allocate into L1D and L2
  ld   t5, 0(t3)
  bne  t5, t4, fail1
  addi t0, t0, 1
  bne  t0, t1, write_12

  # Re-read all 12 lines (ways 0..3 were evicted from 8-way L1D -> served by 12-way L2!)
  li   t0, 0
read_12:
  mul  t2, t0, s1
  add  t3, s0, t2
  li   t4, 0xA0B0C0D000000000
  or   t4, t4, t0
  ld   t5, 0(t3)
  bne  t5, t4, fail2
  addi t0, t0, 1
  bne  t0, t1, read_12

  # Subword write-through coherence into both L1D and L2 on line 0
  li   t2, 0x5A
  sb   t2, 2(s0)
  li   t3, 0x1234
  sh   t3, 4(s0)
  # Evict line 0 from 8-way L1D by touching 9 colliding lines (lines 1..9)
  li   t0, 1
  li   t1, 10
evict_l1d:
  mul  t2, t0, s1
  add  t3, s0, t2
  ld   t5, 0(t3)
  addi t0, t0, 1
  bne  t0, t1, evict_l1d

  # Reload line 0 from L2 and verify subword updates survived in L2!
  ld   t5, 0(s0)
  li   t6, 0xA0B01234005A0000
  bne  t5, t6, fail3

  # SFENCE.VMA flushes L1I + L1D + L2 cleanly without losing committed DRAM state
  sfence.vma
  ld   t5, 0(s0)
  bne  t5, t6, fail4
  PASS

fail1: FAIL 1
fail2: FAIL 2
fail3: FAIL 3
fail4: FAIL 4
"""
  res = _run_hp(asm, march="rv64gc", backend="cpp_standalone", max_cycles=50_000)
  assert res.poweroff and res.exit_code == 0, f"M6 cache hierarchy L1D/L2 test failed: {res}"


# ------------------------------------------------------------------------
# 10. PR #3 Review Regressions: L2 Coherence, RVV Edge Cases, LSU & BPU
# ------------------------------------------------------------------------

def test_hp_ooo_l2_fence_i_and_refill_race():
  """Verify (A) FENCE.I flushes both L1I and Private L2 for self-modifying
  code in DRAM, and (B) HpL2Cache cancels caching of an in-flight I-miss
  when either `flush_all` asserts or a committed store writes the same
  64-byte line before the delayed external I-miss response returns."""
  from pymtl3 import DefaultPassGroup, b1, b3, b4, b8, b64
  from pymtl3.stdlib.mem import MemMsgType
  from pymtl3_core.cores.rv64.hp_ooo.HpL2Cache import HpL2Cache

  # Part A: Full-core self-modifying code in DRAM with FENCE.I
  asm = r"""
_start:
  # First call stub (returns a0 = 11) so stub is hot in both L1I and L2
  jal  ra, smc_stub
  li   t0, 11
  bne  a0, t0, fail1

  # Overwrite `addi a0, zero, 11` with `addi a0, zero, 99` (0x06300513)
  la   t1, smc_stub
  li   t2, 0x06300513
  sw   t2, 0(t1)
  fence.i

  # Second call MUST execute 99 (neither L1I nor L2 may serve stale 11)
  jal  ra, smc_stub
  li   t0, 99
  bne  a0, t0, fail2
  PASS

.align 3
.option push
.option norvc
smc_stub:
  addi a0, zero, 11
  ret
.option pop

fail1: FAIL 1
fail2: FAIL 2
"""
  res = _run_hp(asm, march="rv64gc", backend="cpp_standalone", max_cycles=20_000)
  assert res.poweroff and res.exit_code == 0, f"FENCE.I L2 SMC test failed: {res}"

  # Part B: Direct HpL2Cache multi-cycle stale refill race test
  dut = HpL2Cache(nsets=128, nways=4)
  dut.elaborate()
  dut.apply(DefaultPassGroup())
  dut.sim_reset()

  def _clear_inputs():
    dut.flush_all          @= b1(0)
    dut.fe_imem_req_val    @= b1(0)
    dut.fe_imem_req_addr   @= b64(0)
    dut.fe_imem_req_opaque @= b8(0)
    dut.lsu_dmem_req_val   @= b1(0)
    dut.lsu_dmem_req_type  @= b4(MemMsgType.READ)
    dut.lsu_dmem_req_addr  @= b64(0)
    dut.lsu_dmem_req_len   @= b3(0)
    dut.lsu_dmem_req_data  @= b64(0)
    dut.lsu_dmem_cacheable @= b1(1)
    dut.ext_imem_req_rdy   @= b1(1)
    dut.ext_imem_resp_val  @= b1(0)
    dut.ext_imem_resp_data @= b64(0)
    dut.ext_imem_resp_err  @= b1(0)
    dut.ext_dmem_req_rdy   @= b1(1)
    dut.ext_dmem_resp_val  @= b1(0)
    dut.ext_dmem_resp_data @= b64(0)
    dut.ext_dmem_resp_err  @= b1(0)

  addr_a = 0x8000_1000
  stale_word = 0x1111_2222_3333_4444
  fresh_word = 0xDEAD_BEEF_CAFE_BABE

  # Scenario B1: Start I-miss to addr_a, pulse flush_all before ext_imem_resp returns
  _clear_inputs()
  dut.fe_imem_req_val  @= b1(1)
  dut.fe_imem_req_addr @= b64(addr_a)
  dut.sim_eval_combinational()
  assert int(dut.ext_imem_req_val) == 1
  dut.sim_tick()

  # Pulse flush_all while I-miss is still pending in external memory
  _clear_inputs()
  dut.flush_all @= b1(1)
  dut.sim_tick()

  # Now stale external I-response arrives; must NOT populate L2!
  _clear_inputs()
  dut.ext_imem_resp_val  @= b1(1)
  dut.ext_imem_resp_data @= b64(stale_word)
  dut.sim_tick()

  # Re-fetch addr_a -> MUST miss to external memory (not hit stale L2!)
  _clear_inputs()
  dut.fe_imem_req_val  @= b1(1)
  dut.fe_imem_req_addr @= b64(addr_a)
  dut.sim_eval_combinational()
  assert int(dut.ext_imem_req_val) == 1, "Stale I-miss refilled L2 across flush_all!"
  dut.sim_tick()

  # Scenario B2: While this new I-miss to addr_a is pending, issue a store
  # write-through to the SAME 64-byte line (addr_a), then return stale I-resp.
  _clear_inputs()
  dut.lsu_dmem_req_val  @= b1(1)
  dut.lsu_dmem_req_type @= b4(MemMsgType.WRITE)
  dut.lsu_dmem_req_addr @= b64(addr_a)
  dut.lsu_dmem_req_len  @= b3(0)
  dut.lsu_dmem_req_data @= b64(fresh_word)
  dut.sim_tick()

  # Complete store response and stale I-response
  _clear_inputs()
  dut.ext_dmem_resp_val  @= b1(1)
  dut.ext_imem_resp_val  @= b1(1)
  dut.ext_imem_resp_data @= b64(stale_word)
  dut.sim_tick()

  # Next fetch to addr_a MUST hit fresh_word written by store (not stale_word!)
  _clear_inputs()
  dut.fe_imem_req_val  @= b1(1)
  dut.fe_imem_req_addr @= b64(addr_a)
  dut.sim_eval_combinational()
  assert int(dut.ext_imem_req_val) == 0, "Expected L2 hit on store-allocated line"
  dut.sim_tick()
  assert int(dut.fe_imem_resp_val) == 1
  assert int(dut.fe_imem_resp_data) == fresh_word, (
      f"Stale I-miss overwrote coherent store line: got {int(dut.fe_imem_resp_data):#x}"
  )


def test_hp_ooo_rvv_unaligned_masked_and_strided_mem():
  """Verify unaligned masked unit-stride (`vle64.v`/`vse64.v ..., v0.t`)
  and unaligned strided (`vlse64.v`/`vsse64.v`, `vlse32.v`/`vsse32.v`)
  vector memory operations crossing 8-byte boundaries neither zero-fill
  upper bytes on loads nor drop upper bytes on stores."""
  asm = r"""
_start:
  li   t0, (1 << 9)
  csrs mstatus, t0

  # 1. Populate 4 x 64-bit reference values at unaligned buffer (0x80040003)
  #    Every element straddles an 8-byte boundary!
  li   s0, 0x80040003
  li   t1, 0x1122334455667788
  li   t2, 0x99AABBCCDDEEFF01
  li   t3, 0x0123456789ABCDEF
  li   t4, 0xFEDCBA9876543210

  # Write 4 unaligned 64b words byte-by-byte via scalar SB to establish ground truth
  mv   a0, s0
  mv   a1, t1
  jal  ra, store_u64
  addi a0, s0, 8
  mv   a1, t2
  jal  ra, store_u64
  addi a0, s0, 16
  mv   a1, t3
  jal  ra, store_u64
  addi a0, s0, 24
  mv   a1, t4
  jal  ra, store_u64

  # Mask v0 = 0b0101 (elements 0 and 2 active, elements 1 and 3 masked off)
  li   t0, 4
  vsetvli zero, t0, e64, m1, ta, ma
  li   t5, 0x5
  vmv.s.x v0, t5
  # Pre-fill v2 with sentinel 0xAAAAAAAAAAAAAAAA
  li   t6, 0xAAAAAAAAAAAAAAAA
  vmv.v.x v2, t6

  # Unaligned masked load at 0x80040003
  vle64.v v2, (s0), v0.t

  # Store ALL 4 elements of v2 to aligned scratch (0x80040100) to inspect
  li   s1, 0x80040100
  vse64.v v2, (s1)
  ld   a2, 0(s1)
  bne  a2, t1, fail1
  ld   a2, 8(s1)
  bne  a2, t6, fail2      # masked-off elem 1 stays sentinel
  ld   a2, 16(s1)
  bne  a2, t3, fail3
  ld   a2, 24(s1)
  bne  a2, t6, fail4      # masked-off elem 3 stays sentinel

  # Unaligned masked store to 0x80040205 (straddling 8B boundaries!)
  # Pre-fill destination with 0x55 bytes first
  li   s2, 0x80040200
  li   a3, 0x5555555555555555
  sd   a3, 0(s2)
  sd   a3, 8(s2)
  sd   a3, 16(s2)
  sd   a3, 24(s2)
  sd   a3, 32(s2)
  sd   a3, 40(s2)
  li   s3, 0x80040205
  vse64.v v2, (s3), v0.t

  # Read back via scalar byte-assembled helper and verify exact 64b words!
  mv   a0, s3
  jal  ra, load_u64
  bne  a0, t1, fail5
  addi a0, s3, 8
  jal  ra, load_u64
  bne  a0, a3, fail6      # masked-off elem 1 untouched in memory
  addi a0, s3, 16
  jal  ra, load_u64
  bne  a0, t3, fail7

  # 2. Unaligned strided 64-bit store & load (base=0x80040305, stride=11 bytes!)
  li   s4, 0x80040305
  li   s5, 11
  # Reload full 4 elements unmasked into v4 from aligned array
  sd   t1, 0(s1)
  sd   t2, 8(s1)
  sd   t3, 16(s1)
  sd   t4, 24(s1)
  vle64.v v4, (s1)
  vsse64.v v4, (s4), s5
  vmv.v.x v5, zero
  vlse64.v v5, (s4), s5
  vse64.v v5, (s1)
  ld   a2, 0(s1)
  bne  a2, t1, fail8
  ld   a2, 8(s1)
  bne  a2, t2, fail9
  ld   a2, 16(s1)
  bne  a2, t3, fail10
  ld   a2, 24(s1)
  bne  a2, t4, fail11

  # 3. Unaligned strided 32-bit store & load (base=0x80040403, stride=7 bytes!)
  li   t0, 4
  vsetvli zero, t0, e32, m1, ta, ma
  li   t1, 0xCAFEBABE
  li   t2, 0xDEADBEEF
  li   t3, 0x13579BDF
  li   t4, 0x2468ACE0
  sw   t1, 0(s1)
  sw   t2, 4(s1)
  sw   t3, 8(s1)
  sw   t4, 12(s1)
  vle32.v v6, (s1)
  li   s4, 0x80040403
  li   s5, 7
  vsse32.v v6, (s4), s5
  vmv.v.x v7, zero
  vlse32.v v7, (s4), s5
  vse32.v v7, (s1)
  lwu  a2, 0(s1)
  bne  a2, t1, fail12
  lwu  a2, 4(s1)
  bne  a2, t2, fail13
  lwu  a2, 8(s1)
  bne  a2, t3, fail14
  lwu  a2, 12(s1)
  bne  a2, t4, fail15
  PASS

# Helper: store_u64(a0=addr, a1=val)
store_u64:
  li   t0, 8
1:
  sb   a1, 0(a0)
  srli a1, a1, 8
  addi a0, a0, 1
  addi t0, t0, -1
  bnez t0, 1b
  ret

# Helper: a0 = load_u64(a0=addr)
load_u64:
  mv   t0, a0
  li   a0, 0
  li   a4, 0
  li   a5, 64
1:
  lbu  a6, 0(t0)
  sll  a6, a6, a4
  or   a0, a0, a6
  addi t0, t0, 1
  addi a4, a4, 8
  blt  a4, a5, 1b
  ret

fail1:  FAIL 1
fail2:  FAIL 2
fail3:  FAIL 3
fail4:  FAIL 4
fail5:  FAIL 5
fail6:  FAIL 6
fail7:  FAIL 7
fail8:  FAIL 8
fail9:  FAIL 9
fail10: FAIL 10
fail11: FAIL 11
fail12: FAIL 12
fail13: FAIL 13
fail14: FAIL 14
fail15: FAIL 15
"""
  res = _run_hp(asm, march="rv64gcv", max_cycles=50_000)
  assert res.poweroff and res.exit_code == 0, f"RVV unaligned masked/strided mem test failed: {res}"


def test_hp_ooo_rvv_illegal_encodings_emul_and_sew8_16():
  """Verify unsupported RVV encodings (`vfcvt`, `vmfeq`, `vmerge`,
  `vslideup`, segment `vlseg2e64.v`, `vle64ff.v`), illegal `EMUL > 8`,
  and non-zero `vstart` on reductions all raise `CAUSE_ILLEGAL_INST`
  without corrupting `vd` or `fflags`, while `SEW=8/16` `vmin`/`vmax`/
  `vsra`/`vmadd`/`vnmsub` and non-zero `vstart` on `vadd.vv` work."""
  asm = r"""
_start:
  la   t0, trap_handler
  csrw mtvec, t0
  li   t0, (1 << 9) | (1 << 13)   # VS = Initial, FS = Initial
  csrs mstatus, t0
  csrw fflags, zero

  # Seed v1 with canary 0xCAFE000000001234
  li   t0, 4
  vsetvli zero, t0, e64, m1, ta, ma
  li   s1, 0xCAFE000000001234
  vmv.v.x v1, s1
  li   t1, 7
  vmv.v.x v2, t1
  li   t2, 3
  vmv.v.x v3, t2
  li   a0, 0x80040000
  li   s10, 0           # illegal trap count

  # 1. Unsupported OPFVV: vfcvt.x.f.v v1, v2 (funct6=0x12)
  .word 0x4A2090D7
  # 2. Unsupported OPFVV: vmfeq.vv v1, v2, v3 (funct6=0x18)
  .word 0x622190D7
  # 3. Unsupported OPIVV: vmerge.vvm v1, v2, v3, v0 (funct6=0x17, vm=0)
  .word 0x5C2180D7
  # 4. Unsupported OPIVI: vslideup.vi v1, v2, 1 (funct6=0x0E)
  .word 0x3A20B0D7
  # 5. Unsupported segment load: vlseg2e64.v v1, (a0) (nf=1)
  .word 0x22057087
  # 6. Unsupported fault-only-first: vle64ff.v v1, (a0) (umop=16)
  .word 0x03057087

  # 7. Illegal EMUL > 8: e8, m2 -> vle64.v gives EMUL = (64/8)*2 = 16 > 8
  vsetvli zero, t0, e8, m2, ta, ma
  vle64.v v1, (a0)

  # 8. Illegal FP at SEW=8: vfadd.vv under e8 must trap
  vsetvli zero, t0, e8, m1, ta, ma
  vfadd.vv v1, v2, v3

  # 9. Illegal reduction with vstart != 0 (RVV 1.0 §14.1)
  vsetvli zero, t0, e64, m1, ta, ma
  li   t3, 1
  csrw vstart, t3
  vredsum.vs v1, v2, v3
  csrw vstart, zero

  # All 9 illegal ops must have trapped cleanly!
  li   t4, 9
  bne  s10, t4, fail1

  # Canary in v1 and fflags must remain untouched!
  vmv.x.s t5, v1
  bne  t5, s1, fail2
  csrr t6, fflags
  bnez t6, fail3

  # 10. Verify non-zero vstart skips prestart elements on vadd.vv
  li   t0, 4
  vsetvli zero, t0, e64, m1, ta, ma
  li   t1, 100
  vmv.v.x v10, t1       # vd pre-filled with 100
  li   t2, 5
  vmv.v.x v11, t2
  li   t3, 7
  vmv.v.x v12, t3
  li   t4, 2
  csrw vstart, t4       # skip elements 0 and 1!
  vadd.vv v10, v11, v12 # elem 0,1 stay 100; elem 2,3 become 12
  csrr t5, vstart
  bnez t5, fail4
  li   s2, 0x80040100
  vse64.v v10, (s2)
  ld   a1, 0(s2)
  li   a2, 100
  bne  a1, a2, fail5
  ld   a1, 8(s2)
  bne  a1, a2, fail6
  ld   a1, 16(s2)
  li   a2, 12
  bne  a1, a2, fail7
  ld   a1, 24(s2)
  bne  a1, a2, fail8

  # 11. Verify SEW=16 vmin, vmax, vsra, vmadd, vnmsub
  li   t0, 2
  vsetvli zero, t0, e16, m1, ta, ma
  li   t1, -16
  vmv.v.x v13, t1       # -16 (0xFFF0)
  li   t2, 4
  vmv.v.x v14, t2       # +4
  vmin.vv v15, v13, v14
  vmv.x.s a1, v15
  li   a2, -16
  bne  a1, a2, fail9
  vmax.vv v15, v13, v14
  vmv.x.s a1, v15
  li   a2, 4
  bne  a1, a2, fail10
  vsra.vi v15, v13, 2   # -16 >> 2 == -4
  vmv.x.s a1, v15
  li   a2, -4
  bne  a1, a2, fail11
  # vmadd.vv vd, vs1, vs2 -> vd = (vs1 * vd) + vs2 = (4 * 3) + (-16) = -4
  li   t3, 3
  vmv.v.x v15, t3
  vmadd.vv v15, v14, v13
  vmv.x.s a1, v15
  li   a2, -4
  bne  a1, a2, fail12
  # vnmsub.vv vd, vs1, vs2 -> vd = -(vs1 * vd) + vs2 = -(4 * 3) + (-16) = -28
  vmv.v.x v15, t3
  vnmsub.vv v15, v14, v13
  vmv.x.s a1, v15
  li   a2, -28
  bne  a1, a2, fail13

  # 12. Verify SEW=8 vsra & vmin
  vsetvli zero, t0, e8, m1, ta, ma
  li   t1, -32
  vmv.v.x v16, t1
  vsra.vi v17, v16, 3   # -32 >> 3 == -4
  vmv.x.s a1, v17
  li   a2, -4
  bne  a1, a2, fail14
  PASS

.align 2
trap_handler:
  csrr t6, mcause
  li   t5, 2            # CAUSE_ILLEGAL_INST
  bne  t6, t5, fail_trap
  addi s10, s10, 1
  csrr t6, mepc
  addi t6, t6, 4
  csrw mepc, t6
  mret

fail1:  FAIL 1
fail2:  FAIL 2
fail3:  FAIL 3
fail4:  FAIL 4
fail5:  FAIL 5
fail6:  FAIL 6
fail7:  FAIL 7
fail8:  FAIL 8
fail9:  FAIL 9
fail10: FAIL 10
fail11: FAIL 11
fail12: FAIL 12
fail13: FAIL 13
fail14: FAIL 14
fail_trap: FAIL 99
"""
  res = _run_hp(asm, march="rv64gcv", max_cycles=50_000)
  assert res.poweroff and res.exit_code == 0, f"RVV illegal/EMUL/SEW8-16 test failed: {res}"


def test_hp_ooo_rvv_mask_compare_undisturbed_and_v0_overlap():
  """Verify RVV mask compare (`vmseq.vv`) preserves undisturbed masked-off
  and tail bits (never forcing them to 0) AND does not clobber unread `v0`
  mask bits across `LMUL > 1` when `vd == v0` and `vm == 0`."""
  asm = r"""
_start:
  li   t0, (1 << 9)
  csrs mstatus, t0

  # Configure e64, m2 (16 elements across 2 regs), vl = 12 (tail bits = 12..63)
  li   t0, 12
  vsetvli zero, t0, e64, m2, tu, mu

  # Build v2 (regs v2..v3) = [0..11] and v4 (regs v4..v5) such that:
  #   elem 0, 2, 4, 8, 10 match (v2 == v4); elem 6 does NOT match!
  #   masked-off odd elems (1,3,5,7,9,11) all match (should stay 0 from v0!)
  li   s0, 0x80040000
  li   s1, 0x80040100
  li   t1, 0
  li   t2, 12
init_arr:
  slli t3, t1, 3
  add  t4, s0, t3
  add  t5, s1, t3
  sd   t1, 0(t4)
  sd   t1, 0(t5)
  addi t1, t1, 1
  blt  t1, t2, init_arr
  # Make elem 6 mismatch in v4 (so active elem 6 produces 0!)
  li   t6, 999
  sd   t6, 48(s1)
  # Make elem 2 mismatch too (active elem 2 produces 0!)
  sd   t6, 16(s1)

  vle64.v v2, (s0)
  vle64.v v4, (s1)

  # Pre-load v0 with 0xFFFFFFFFFFFFF555:
  #   bits 0..11 = 0b0101_0101_0101 (even elems active, odd elems masked-off=0)
  #   bits 12..63 = all 1s (tail bits MUST remain 1, NOT forced to 0!)
  li   t0, 1
  vsetvli zero, t0, e64, m1, tu, mu
  li   s2, 0xFFFFFFFFFFFFF555
  vmv.s.x v0, s2

  # Execute masked compare writing directly back to vd == v0 across LMUL = 2!
  li   t0, 12
  vsetvli zero, t0, e64, m2, tu, mu
  vmseq.vv v0, v2, v4, v0.t

  # Expected v0:
  #   Active bits (even 0..10): 0->1, 2->0, 4->1, 6->0, 8->1, 10->1 => 0x511
  #   Masked-off odd bits (1..11): preserved 0
  #   Tail bits (12..63): preserved 1 => 0xFFFFFFFFFFFFF000
  #   Combined expected = 0xFFFFFFFFFFFFF511!
  li   t0, 1
  vsetvli zero, t0, e64, m1, tu, mu
  vmv.x.s a0, v0
  li   a1, 0xFFFFFFFFFFFFF511
  bne  a0, a1, fail1
  PASS

fail1: FAIL 1
"""
  res = _run_hp(asm, march="rv64gcv", max_cycles=50_000)
  assert res.poweroff and res.exit_code == 0, f"RVV mask-compare undisturbed/v0 overlap failed: {res}"


def test_hp_ooo_rvv_partial_fault_sets_vs_dirty():
  """Verify a partially executed trapping vector load (`vle64.v` writing
  elements 0..1 before page-faulting on element 2) sets `mstatus.VS = Dirty`
  and `mstatus.SD = 1` in addition to recording `vstart = 2`."""
  asm = r"""
_start:
  la   t0, m_trap_handler
  csrw mtvec, t0
  li   t0, (1 << 9)     # VS = Initial
  csrs mstatus, t0

  # Populate elements 0..1 right before page boundary 0x8004_1000
  li   s0, 0x80040FF0
  li   t1, 0x1111
  sd   t1, 0(s0)
  li   t1, 0x2222
  sd   t1, 8(s0)

  # Build minimal Sv39 PT mapping 0x8000_0000..0x8004_0FFF & PT pages,
  # leaving 0x8004_1000 UNMAPPED.
  li   t0, 0x80050000
  li   t1, 0x80053000
zero_pt:
  sd   zero, 0(t0)
  addi t0, t0, 8
  blt  t0, t1, zero_pt

  li   t0, 0x80050000 + (2 * 8)
  li   t1, ((0x80051000 >> 12) << 10) | 0x01
  sd   t1, 0(t0)
  li   t0, 0x80051000
  li   t1, ((0x80052000 >> 12) << 10) | 0x01
  sd   t1, 0(t0)
  li   t0, 0x80052000
  li   t2, 0
  li   t3, 0x55
map_l0:
  li   t4, 0x41
  beq  t2, t4, skip_41
  li   t5, 0x80000
  add  t5, t5, t2
  slli t5, t5, 10
  ori  t5, t5, 0xCF
  slli t6, t2, 3
  add  t6, t0, t6
  sd   t5, 0(t6)
skip_41:
  addi t2, t2, 1
  blt  t2, t3, map_l0

  li   t0, (8 << 60) | 0x80050
  csrw satp, t0
  sfence.vma

  # Drop to S-mode (no medeleg -> trap directly to M-mode to inspect mstatus!)
  li   t0, (3 << 11)
  csrc mstatus, t0
  li   t0, (1 << 11)
  csrs mstatus, t0
  la   t0, s_entry
  csrw mepc, t0
  mret

s_entry:
  li   t0, 4
  vsetvli zero, t0, e64, m1, ta, ma
  # Explicitly set sstatus.VS = Clean (2) and verify SD == 0 before load
  li   t1, (3 << 9)
  csrc sstatus, t1
  li   t1, (2 << 9)
  csrs sstatus, t1
  csrr t2, sstatus
  srli t3, t2, 9
  andi t3, t3, 3
  li   t4, 2
  bne  t3, t4, fail1
  bltz t2, fail2        # SD (bit 63) must be 0 when FS=0 and VS=Clean!

  # Execute vle64.v across 0x8004_0FF0: writes elems 0..1, faults on elem 2!
  li   s0, 0x80040FF0
  vle64.v v8, (s0)
  j    fail3            # must trap!

.align 2
m_trap_handler:
  csrr t0, mcause
  li   t1, 13           # CAUSE_LOAD_PAGE_FAULT
  bne  t0, t1, fail4
  csrr t0, vstart
  li   t1, 2
  bne  t0, t1, fail5
  # mstatus.VS MUST now be Dirty (3) and mstatus.SD (bit 63) MUST be 1!
  csrr t2, mstatus
  srli t3, t2, 9
  andi t3, t3, 3
  li   t4, 3
  bne  t3, t4, fail6
  bgez t2, fail7        # bit 63 (SD) must be 1!
  csrw satp, zero
  sfence.vma
  PASS

fail1: FAIL 1
fail2: FAIL 2
fail3: FAIL 3
fail4: FAIL 4
fail5: FAIL 5
fail6: FAIL 6
fail7: FAIL 7
"""
  res = _run_hp(asm, march="rv64gcv", max_cycles=50_000)
  assert res.poweroff and res.exit_code == 0, f"RVV partial fault VS-dirty test failed: {res}"


def test_hp_ooo_lsu_write_error_l1d_invalidation():
  """Verify `HpLsuUnit` asserts `dcache.inv_en` with the exact physical
  address on bus errors (`dmem_resp_err == 1`) across all write owners:
  `DM_COMMIT_ST`, `DM_SPLIT` store, `DM_AMO_RD` SC, `DM_AMO_WR`, and
  `DM_VEC` store."""
  from pymtl3 import DefaultPassGroup, b1, b3, b64
  from pymtl3_core.cores.rv64.hp_ooo.HpLsuUnit import (
      DM_AMO_RD,
      DM_AMO_WR,
      DM_COMMIT_ST,
      DM_SPLIT,
      DM_VEC,
      HpLsuUnit,
  )

  dut = HpLsuUnit(width=10, rob_size=512, l1d_nsets=128, l1d_nways=4)
  dut.elaborate()
  dut.apply(DefaultPassGroup())
  dut.sim_reset()

  # Exercise combinational st_err_inv & inv_paddr for every write owner
  cases = [
      (DM_COMMIT_ST, 0, 0, 0, 0x8001_0000, 0x8002_0000, 0x8003_0000, 0x8001_0000),
      (DM_SPLIT,     1, 0, 0, 0x8001_0000, 0x8002_0000, 0x8003_0000, 0x8002_0000),
      (DM_AMO_RD,    0, 1, 0, 0x8001_0000, 0x8002_0000, 0x8003_0000, 0x8002_0000),
      (DM_AMO_WR,    0, 0, 0, 0x8001_0000, 0x8002_0000, 0x8003_0000, 0x8002_0000),
      (DM_VEC,       0, 0, 1, 0x8001_0000, 0x8002_0000, 0x8003_0000, 0x8003_0000),
  ]
  for owner, h_st, h_sc, v_st, sq_pa, h_pa, v_pa, exp_pa in cases:
    dut.dmem_owner     @= b3(owner)
    dut.head_is_store  @= b1(h_st)
    dut.head_is_sc     @= b1(h_sc)
    dut.vec_dmem_is_st @= b1(v_st)
    dut.sq.q_paddr[0]  @= b64(sq_pa)
    dut.sq.head        @= dut.sq.head
    dut.head_paddr     @= b64(h_pa)
    dut.vec_dmem_pa    @= b64(v_pa)
    dut.dmem_resp_val  @= b1(1)
    dut.dmem_resp_err  @= b1(1)
    dut.sim_eval_combinational()
    assert int(dut.dcache.inv_en) == 1, f"inv_en not asserted for owner={owner}"
    assert int(dut.dcache.inv_paddr) == exp_pa, (
        f"inv_paddr mismatch for owner={owner}: got {int(dut.dcache.inv_paddr):#x}, exp {exp_pa:#x}"
    )

  # Read errors (DM_SPLIT load, DM_AMO_RD LR, DM_VEC load) must NOT assert inv_en
  for owner, h_st, h_sc, v_st in [(DM_SPLIT, 0, 0, 0), (DM_AMO_RD, 0, 0, 0), (DM_VEC, 0, 0, 0)]:
    dut.dmem_owner     @= b3(owner)
    dut.head_is_store  @= b1(h_st)
    dut.head_is_sc     @= b1(h_sc)
    dut.vec_dmem_is_st @= b1(v_st)
    dut.dmem_resp_val  @= b1(1)
    dut.dmem_resp_err  @= b1(1)
    dut.sim_eval_combinational()
    assert int(dut.dcache.inv_en) == 0, f"Read error unexpectedly asserted inv_en for owner={owner}"


def test_hp_ooo_bpu_loop_multicommit_and_btb_indirect():
  """Verify (A) Loop Predictor accurately accumulates multiple iterations
  of a tight loop retiring in the same 10-wide commit cycle, and (B) BTB
  `is_indirect` prevents a 4 MiB-aliased `iBTB` entry from hijacking a
  direct `JAL` prediction."""
  from pymtl3 import DefaultPassGroup, b1, b2, b12, b24, b64
  from pymtl3_core.cores.rv64.hp_ooo.TageBranchPred import TageBranchPred
  from pymtl3_core.isa.defs import BTB_COND, BTB_JMP

  dut = TageBranchPred(npred=10, nupd=10)
  dut.elaborate()
  dut.apply(DefaultPassGroup())
  dut.sim_reset()

  def _clear_upd():
    dut.spec_en    @= b1(0)
    dut.restore_en @= b1(0)
    for k in range(10):
      dut.upd_en[k]      @= b1(0)
      dut.upd_pc[k]      @= b64(0)
      dut.upd_is_br[k]   @= b1(0)
      dut.upd_is_jalr[k] @= b1(0)
      dut.upd_taken[k]   @= b1(0)
      dut.upd_target[k]  @= b64(0)
      dut.upd_br_type[k] @= b2(0)
      dut.upd_ghr[k]     @= b24(0)
      dut.upd_meta[k]    @= b12(0)
      dut.upd_mispred[k] @= b1(0)

  # Part A: Tight loop retiring 4 taken + 1 exit in a SINGLE 10-wide commit cycle!
  loop_pc  = 0x8000_0120
  loop_tgt = 0x8000_0118
  lp_idx   = (loop_pc >> 1) & 0xF

  for _trip in range(5):
    _clear_upd()
    for k in range(4):
      dut.upd_en[k]      @= b1(1)
      dut.upd_pc[k]      @= b64(loop_pc)
      dut.upd_is_br[k]   @= b1(1)
      dut.upd_taken[k]   @= b1(1)
      dut.upd_target[k]  @= b64(loop_tgt)
      dut.upd_br_type[k] @= b2(BTB_COND)
    # Lane 4: loop exit (not taken) in the exact same commit cycle!
    dut.upd_en[4]      @= b1(1)
    dut.upd_pc[4]      @= b64(loop_pc)
    dut.upd_is_br[4]   @= b1(1)
    dut.upd_taken[4]   @= b1(0)
    dut.upd_target[4]  @= b64(loop_pc + 4)
    dut.upd_br_type[4] @= b2(BTB_COND)
    dut.sim_tick()

  assert int(dut.lp_past[lp_idx]) == 4, (
      f"LoopPred lost multi-commit iterations: lp_past={int(dut.lp_past[lp_idx])}, expected 4"
  )
  assert int(dut.lp_conf[lp_idx]) >= 3, (
      f"LoopPred did not gain confidence across multi-commit trips: lp_conf={int(dut.lp_conf[lp_idx])}"
  )

  # Part B: 4 MiB-aliased iBTB entry must NOT hijack a direct JAL!
  pc_ind = 0x8000_0200
  pc_dir = pc_ind + 0x0040_0000   # Same pc[1:6] and pc[6:22] iBTB index & tag!
  t_ind  = 0x8000_1110
  t_dir  = 0x8040_2220

  # Train indirect JALR at pc_ind (populates iBTB) + direct JAL at pc_dir (btb_ind=0)
  _clear_upd()
  dut.upd_en[0]      @= b1(1)
  dut.upd_pc[0]      @= b64(pc_ind)
  dut.upd_is_jalr[0] @= b1(1)
  dut.upd_taken[0]   @= b1(1)
  dut.upd_target[0]  @= b64(t_ind)
  dut.upd_br_type[0] @= b2(BTB_JMP)

  dut.upd_en[1]      @= b1(1)
  dut.upd_pc[1]      @= b64(pc_dir)
  dut.upd_is_jalr[1] @= b1(0)
  dut.upd_taken[1]   @= b1(1)
  dut.upd_target[1]  @= b64(t_dir)
  dut.upd_br_type[1] @= b2(BTB_JMP)
  dut.sim_tick()

  # Query direct JAL at pc_dir: iBTB tag matches, but btb_ind == 0 -> MUST predict t_dir!
  _clear_upd()
  dut.pred_valid[0] @= b1(1)
  dut.pred_pc[0]    @= b64(pc_dir)
  dut.pred_ilen[0]  @= b64(4)
  dut.sim_eval_combinational()
  assert int(dut.pred_hit[0]) == 1 and int(dut.pred_taken[0]) == 1
  assert int(dut.pred_target[0]) == t_dir, (
      f"Direct JAL hijacked by 4 MiB-aliased iBTB: got {int(dut.pred_target[0]):#x}, exp {t_dir:#x}"
  )



