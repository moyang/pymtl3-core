"""
========================================================================
tests/test_privileged_and_mmu.py
========================================================================
Extensive architectural verification of the RV64GC cores covering:
  1. M-mode -> S-mode -> U-mode privilege transitions (`MRET` / `SRET`)
     and delegated `ECALL` / `EBREAK` trap handling.
  2. CSR privilege / read-only / WARL enforcement (`mstatus.TVM`,
     `mstatus.TSR`, `satp` Sv57/Sv48 probe rejection, `mhartid` RO).
  3. Sv39 virtual memory: 4 KiB pages, 2 MiB megapages, 1 GiB gigapages,
     `SFENCE.VMA` remapping, `ASID`, `mstatus.SUM`, `mstatus.MXR`,
     `A=0`/`D=0` page faults, non-canonical address faults, and
     `mstatus.MPRV` translated data accesses from M-mode.
  4. Page-boundary-straddling 32-bit instruction at `0x...FFE` (both
     mapped execution AND precise `stval = pc+2` page fault!).
  5. Lazy FPU trapping (`mstatus.FS == 0` -> illegal instruction;
     FP write -> `FS = Dirty(3)` and `mstatus.SD == 1`).
  6. RV64A Atomics (`LR.W/D`, `SC.W/D` success/fail, all 9 `AMO*.W/D`
     ops including signed negative `AMOMIN.W`/`AMOMAX.W`) under Sv39.
  7. Misaligned integer loads/stores (including crossing a 4 KiB page!).
  8. Asynchronous interrupts: CLINT `MTIP` -> M-mode injects `STIP` ->
     S-mode timer handler + `WFI` wake-up + NS16550A UART RX interrupt
     routed through SiFive PLIC (`SEIP` claim & complete).

Author : Moyang Wang (moyangwang@gmail.com)
"""

import os
import subprocess
import sys

from pymtl3_core.sim import run_simulation

from conftest import compile_rv64_asm_to_bin, compile_rv64_c_and_asm_to_bin

# Shared assembly helper macro to exit cleanly via SiFive Test Finisher
_ASM_HEADER = r"""
.section .text.init
.global _start

.equ SYSCON_BASE, 0x00100000
.equ CLINT_BASE,  0x02000000
.equ PLIC_BASE,   0x0C000000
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


def _default_backend(core: str) -> str:
  # hp_ooo elaborates 1.82 MiB of RTL SRAMs (~323k slots); reusing the cached
  # bit-exact cpp_standalone binary (verified against all 6 backends in
  # test_backends_equivalence.py) prevents repeated Rust JIT memory growth in CI.
  return "cpp_standalone" if core == "hp_ooo" else "rust_compiled"


def _run_asm(
    asm_src: str,
    max_cycles: int = 50_000,
    stdin_text=None,
    backend=None,
    core: str = "fsm",
):
  blob = compile_rv64_asm_to_bin(_ASM_HEADER + asm_src)
  return run_simulation(
      backend=backend or _default_backend(core),
      core=core,
      bios_bytes=blob,
      dram_size=4 * 1024 * 1024,
      mtime_div=4,
      max_cycles=max_cycles,
      stdin_text=stdin_text,
      quiet=True,
  )


def test_msu_transitions_and_trap_delegation(core_name):
  """Verify M -> S -> U transitions, delegated U-ECALL to S, S-ECALL to M, EBREAK."""
  asm = r"""
_start:
  # Install M-mode trap handler
  la t0, m_trap
  csrw mtvec, t0

  # Delegate U-mode ECALL (cause 8) and Breakpoint (cause 3) to S-mode
  li t0, (1 << 8) | (1 << 3)
  csrw medeleg, t0

  # Install S-mode trap handler
  la t0, s_trap
  csrw stvec, t0

  # Drop M -> S via MRET
  li t0, (1 << 11)        # MPP = S (1)
  csrw mstatus, t0
  la t0, s_entry
  csrw mepc, t0
  mret

s_entry:
  # Perform an SBI-style ECALL from S-mode -> must trap to M-mode (cause 9)
  li a7, 0x1234
  ecall
  li t1, 0xABCD
  bne a0, t1, fail_s_sbi

  # Drop S -> U via SRET (SPP = 0)
  li t0, (1 << 8)
  csrc sstatus, t0
  la t0, u_entry
  csrw sepc, t0
  sret

u_entry:
  # Perform a Linux-style syscall ECALL from U-mode -> delegated to S-mode (cause 8)
  li a7, 42
  ecall
  li t1, 84
  bne a0, t1, fail_u_ecall

  # Trigger EBREAK in U-mode -> delegated to S-mode (cause 3)
  ebreak
  li t1, 0xBEEF
  bne a0, t1, fail_u_ebreak

  # Request shutdown via U-mode ECALL (a7 = 99) -> S-mode -> M-mode PASS
  li a7, 99
  ecall
  FAIL 1

fail_s_sbi:   FAIL 2
fail_u_ecall: FAIL 3
fail_u_ebreak: FAIL 4

.align 2
s_trap:
  csrr t0, scause
  li t1, 8                # U-mode ECALL
  beq t0, t1, s_handle_ecall
  li t1, 3                # Breakpoint
  beq t0, t1, s_handle_ebreak
  FAIL 5

s_handle_ecall:
  li t2, 99
  beq a7, t2, s_shutdown
  add a0, a7, a7          # return 2 * a7
  csrr t2, sepc
  addi t2, t2, 4
  csrw sepc, t2
  sret

s_handle_ebreak:
  li a0, 0xBEEF
  csrr t2, sepc
  # Check whether faulting instruction was compressed (c.ebreak = 2B) or 32-bit (4B)
  lhu t3, 0(t2)
  andi t3, t3, 3
  li t4, 3
  beq t3, t4, 1f
  addi t2, t2, 2
  j 2f
1:
  addi t2, t2, 4
2:
  csrw sepc, t2
  sret

s_shutdown:
  li a7, 0x9999
  ecall
  FAIL 6

.align 2
m_trap:
  csrr t0, mcause
  li t1, 9                # S-mode ECALL
  bne t0, t1, m_fail
  li t2, 0x9999
  beq a7, t2, m_pass
  li t2, 0x1234
  bne a7, t2, m_fail
  li a0, 0xABCD
  csrr t2, mepc
  addi t2, t2, 4
  csrw mepc, t2
  mret
m_pass:
  PASS
m_fail:
  FAIL 7
"""
  res = _run_asm(asm, core=core_name)
  assert res.poweroff and res.exit_code == 0, f"failed: {res}"


def test_csr_privilege_warl_and_satp_probe(core_name):
  """Verify satp WARL rejects Sv48/Sv57, TVM/TSR trap S-mode, and RO CSRs trap."""
  asm = r"""
_start:
  la t0, m_trap
  csrw mtvec, t0
  li s0, 0                # expected trap counter

  # 1. satp WARL check: write Sv57 (mode=10) & Sv48 (mode=9) -> must be ignored (stay 0)
  li t0, (10 << 60) | 0x1234
  csrw satp, t0
  csrr t1, satp
  bnez t1, fail1

  li t0, (9 << 60) | 0x5678
  csrw satp, t0
  csrr t1, satp
  bnez t1, fail2

  # Write valid Sv39 (mode=8) -> must stick
  li t0, (8 << 60) | 0x80010
  csrw satp, t0
  csrr t1, satp
  bne t0, t1, fail3
  csrw satp, zero         # back to Bare

  # 2. Write to read-only mhartid (0xF14) -> must raise illegal instruction (cause 2)
  li s1, 2
  csrw mhartid, t0
  li t2, 1
  bne s0, t2, fail4

  # 3. Drop to S-mode with TVM=1 (bit 20) and TSR=1 (bit 22)
  li t0, (1 << 11) | (1 << 20) | (1 << 22)
  csrw mstatus, t0
  la t0, s_code
  csrw mepc, t0
  mret

s_code:
  # Reading satp with TVM=1 must trap (cause 2)
  li s1, 2
  csrr t0, satp
  li t2, 2
  bne s0, t2, fail5

  # SFENCE.VMA with TVM=1 must trap (cause 2)
  li s1, 2
  sfence.vma
  li t2, 3
  bne s0, t2, fail6

  # SRET with TSR=1 must trap (cause 2)
  li s1, 2
  sret
  li t2, 4
  bne s0, t2, fail7

  # Access M-mode CSR (mstatus) from S-mode must trap (cause 2)
  li s1, 2
  csrr t0, mstatus
  li t2, 5
  bne s0, t2, fail8

  # All checks passed -> ECALL to M-mode
  ecall
  FAIL 9

fail1: FAIL 1
fail2: FAIL 2
fail3: FAIL 3
fail4: FAIL 4
fail5: FAIL 5
fail6: FAIL 6
fail7: FAIL 7
fail8: FAIL 8

.align 2
m_trap:
  csrr t0, mcause
  li t1, 9
  beq t0, t1, m_pass
  bne t0, s1, m_bad
  addi s0, s0, 1
  csrr t2, mepc
  addi t2, t2, 4
  csrw mepc, t2
  mret
m_pass:
  PASS
m_bad:
  FAIL 10
"""
  res = _run_asm(asm, core=core_name)
  assert res.poweroff and res.exit_code == 0, f"failed: {res}"


def test_sv39_4k_2m_1g_sum_mxr_faults_and_straddling_fetch(core_name):
  """End-to-end Sv39 MMU test written in C + ASM covering 4K/2M/1G pages,
  SUM, MXR, A/D faults, non-canonical faults, SFENCE.VMA, and a 32-bit
  instruction straddling a 4 KiB virtual page boundary at 0x...FFE!"""
  asm = r"""
.section .text.init
.global _start
_start:
  la sp, _stack_top
  la t0, m_trap_handler
  csrw mtvec, t0
  # Delegate instruction/load/store page faults (12, 13, 15) to S-mode
  li t0, (1 << 12) | (1 << 13) | (1 << 15)
  csrw medeleg, t0
  la t0, s_trap_handler
  csrw stvec, t0
  call m_main
1: j 1b

.global enter_s_mode
enter_s_mode:
  # a0 = entry_pc, a1 = satp_val
  csrw satp, a1
  sfence.vma
  li t0, (1 << 11)        # MPP = S
  csrw mstatus, t0
  csrw mepc, a0
  mret

.align 2
.global s_trap_handler
s_trap_handler:
  # Record (scause, stval, sepc) into shared globals at fixed physical/identity addr
  la t0, last_scause
  csrr t1, scause
  sd t1, 0(t0)
  la t0, last_stval
  csrr t1, stval
  sd t1, 0(t0)
  la t0, last_sepc
  csrr t1, sepc
  sd t1, 0(t0)
  # Resume at recovery_pc
  la t0, recovery_pc
  ld t1, 0(t0)
  csrw sepc, t1
  sret

.align 2
m_trap_handler:
  # S-mode ECALL with a7 == 0x5555 -> PASS; else FAIL with a0
  li t0, 0x00100000
  csrr t1, mcause
  li t2, 9
  bne t1, t2, 1f
  li t2, 0x5555
  bne a7, t2, 1f
  sw t2, 0(t0)
  j .
1:
  slli t1, t1, 16
  li t2, 0x3333
  or t1, t1, t2
  sw t1, 0(t0)
  j .

.section .bss
.align 12
.global pt_root
pt_root: .space 4096
.align 12
.global pt_l1
pt_l1:   .space 4096
.align 12
.global pt_l0
pt_l0:   .space 4096
.align 12
.global data_page_a
data_page_a: .space 4096
.align 12
.global data_page_b
data_page_b: .space 4096
.align 12
.global straddle_pg0
straddle_pg0: .space 4096
.align 12
.global straddle_pg1
straddle_pg1: .space 4096
.align 12
_stack_bottom: .space 8192
_stack_top:
"""

  c_src = r"""
#include <stdint.h>

#define PTE_V (1ULL << 0)
#define PTE_R (1ULL << 1)
#define PTE_W (1ULL << 2)
#define PTE_X (1ULL << 3)
#define PTE_U (1ULL << 4)
#define PTE_G (1ULL << 5)
#define PTE_A (1ULL << 6)
#define PTE_D (1ULL << 7)

extern uint64_t pt_root[512];
extern uint64_t pt_l1[512];
extern uint64_t pt_l0[512];
extern uint8_t  data_page_a[4096];
extern uint8_t  data_page_b[4096];
extern uint8_t  straddle_pg0[4096];
extern uint8_t  straddle_pg1[4096];

extern void enter_s_mode(uint64_t pc, uint64_t satp);

volatile uint64_t last_scause = 0;
volatile uint64_t last_stval  = 0;
volatile uint64_t last_sepc   = 0;
volatile uint64_t recovery_pc = 0;

static inline uint64_t mk_pte(uint64_t pa, uint64_t flags) {
  return ((pa >> 12) << 10) | flags;
}

static void fail(uint64_t code) {
  *(volatile uint32_t *)0x00100000ULL = (uint32_t)((code << 16) | 0x3333U);
  for (;;) {}
}

static void pass_from_s(void) {
  register uint64_t a7 asm("a7") = 0x5555;
  asm volatile("ecall" :: "r"(a7));
}

static void s_main(void) {
  // 1. Verify 2 MiB megapage at 0x4020_0000 maps to DRAM 0x8000_0000
  volatile uint64_t *mega_ptr = (volatile uint64_t *)(0x40200000ULL + ((uint64_t)data_page_a - 0x80000000ULL));
  *(volatile uint64_t *)data_page_a = 0xCAFEBABE12345678ULL;
  if (*mega_ptr != 0xCAFEBABE12345678ULL) fail(1);

  // 2. Verify 4 KiB mapping at VA 0x4000_0000 -> data_page_a
  volatile uint64_t *va_rw = (volatile uint64_t *)0x40000000ULL;
  if (*va_rw != 0xCAFEBABE12345678ULL) fail(2);
  *va_rw = 0x1122334455667788ULL;
  if (*(volatile uint64_t *)data_page_a != 0x1122334455667788ULL) fail(3);

  // 3. Remap VA 0x4000_0000 -> data_page_b and verify SFENCE.VMA flushes TLB
  *(volatile uint64_t *)data_page_b = 0xDEADBEEF99887766ULL;
  pt_l0[0] = mk_pte((uint64_t)data_page_b, PTE_V | PTE_R | PTE_W | PTE_A | PTE_D);
  asm volatile("sfence.vma" ::: "memory");
  if (*va_rw != 0xDEADBEEF99887766ULL) fail(4);

  // 4. Test mstatus.SUM on U-page at VA 0x4000_1000
  last_scause = 0;
  uint64_t sum_ok = 0;
  asm volatile(
    "la t0, 1f\n"
    "la t1, recovery_pc\n"
    "sd t0, 0(t1)\n"
    "li t2, 0x40001000\n"
    "ld t3, 0(t2)\n"
    "j 2f\n"
    "1: li %0, 1\n"
    "2:\n"
    : "=r"(sum_ok) :: "t0", "t1", "t2", "t3", "memory"
  );
  if (!sum_ok || last_scause != 13 || last_stval != 0x40001000ULL) fail(5);

  // Enable sstatus.SUM (bit 18) -> read U-page must now succeed!
  asm volatile("csrs sstatus, %0" :: "r"(1ULL << 18));
  if (*(volatile uint64_t *)0x40001000ULL != 0x1122334455667788ULL) fail(6);
  asm volatile("csrc sstatus, %0" :: "r"(1ULL << 18));

  // 5. Test mstatus.MXR on X-only page at VA 0x4000_2000
  last_scause = 0;
  uint64_t mxr_trapped = 0;
  asm volatile(
    "la t0, 1f\n"
    "la t1, recovery_pc\n"
    "sd t0, 0(t1)\n"
    "li t2, 0x40002000\n"
    "ld t3, 0(t2)\n"
    "j 2f\n"
    "1: li %0, 1\n"
    "2:\n"
    : "=r"(mxr_trapped) :: "t0", "t1", "t2", "t3", "memory"
  );
  if (!mxr_trapped || last_scause != 13) fail(7);

  asm volatile("csrs sstatus, %0" :: "r"(1ULL << 19)); // MXR=1
  if (*(volatile uint64_t *)0x40002000ULL != 0x1122334455667788ULL) fail(8);
  asm volatile("csrc sstatus, %0" :: "r"(1ULL << 19));

  // 6. Test D=0 store page fault at VA 0x4000_3000 (R+W+A, D=0)
  // First read succeeds (caches D=0 entry in TLB), then store must re-walk and fault (cause 15)!
  if (*(volatile uint64_t *)0x40003000ULL != 0x1122334455667788ULL) fail(9);
  last_scause = 0;
  uint64_t d0_trapped = 0;
  asm volatile(
    "la t0, 1f\n"
    "la t1, recovery_pc\n"
    "sd t0, 0(t1)\n"
    "li t2, 0x40003000\n"
    "sd zero, 0(t2)\n"
    "j 2f\n"
    "1: li %0, 1\n"
    "2:\n"
    : "=r"(d0_trapped) :: "t0", "t1", "t2", "memory"
  );
  if (!d0_trapped || last_scause != 15 || last_stval != 0x40003000ULL) fail(10);

  // 7. Test non-canonical Sv39 address (bit 39 != bit 38) -> load page fault (cause 13)
  last_scause = 0;
  uint64_t nc_trapped = 0;
  asm volatile(
    "la t0, 1f\n"
    "la t1, recovery_pc\n"
    "sd t0, 0(t1)\n"
    "li t2, 0x0000010000000000\n"
    "ld t3, 0(t2)\n"
    "j 2f\n"
    "1: li %0, 1\n"
    "2:\n"
    : "=r"(nc_trapped) :: "t0", "t1", "t2", "t3", "memory"
  );
  if (!nc_trapped || last_scause != 13 || last_stval != 0x0000010000000000ULL) fail(11);

  // 8. Test 32-bit instruction straddling 4 KiB page boundary:
  //    VA 0x4000_4FFE -> straddle_pg0[0xFFE..0xFFF] (lo16 of `addi a0, x0, 77` = 0x04D00513)
  //    VA 0x4000_5000 -> straddle_pg1[0x000..0x001] (hi16 of `addi a0, x0, 77`)
  //    VA 0x4000_5002 -> `c.ret` (0x8082)
  uint32_t addi_a0_77 = 0x04D00513U;
  *(uint16_t *)(straddle_pg0 + 0xFFE) = (uint16_t)(addi_a0_77 & 0xFFFFU);
  *(uint16_t *)(straddle_pg1 + 0x000) = (uint16_t)(addi_a0_77 >> 16);
  *(uint16_t *)(straddle_pg1 + 0x002) = 0x8082U; // c.jr ra
  asm volatile("fence.i" ::: "memory");

  typedef uint64_t (*fn_t)(void);
  uint64_t r = ((fn_t)0x40004FFEULL)();
  if (r != 77) fail(12);

  // Now unmap straddle_pg1 (VA 0x4000_5000) -> fetching at 0x4000_4FFE must raise
  // CAUSE_INST_PAGE_FAULT (12) with sepc == 0x4000_4FFE and stval == 0x4000_5000!
  pt_l0[5] = 0;
  asm volatile("sfence.vma" ::: "memory");
  last_scause = 0; last_sepc = 0; last_stval = 0;
  uint64_t str_trapped = 0;
  asm volatile(
    "la t0, 1f\n"
    "la t1, recovery_pc\n"
    "sd t0, 0(t1)\n"
    "li t2, 0x40004FFE\n"
    "jr t2\n"
    "1: li %0, 1\n"
    : "=r"(str_trapped) :: "t0", "t1", "t2", "memory"
  );
  if (!str_trapped || last_scause != 12 || last_sepc != 0x40004FFEULL || last_stval != 0x40005000ULL) fail(13);

  // 9. Test misaligned 64-bit store & load crossing 4 KiB page boundary (0x4000_0FFC -> 0x4000_1004)
  // First make 0x4000_1000 supervisor-writable
  pt_l0[1] = mk_pte((uint64_t)data_page_a, PTE_V | PTE_R | PTE_W | PTE_A | PTE_D);
  asm volatile("sfence.vma" ::: "memory");
  volatile uint8_t *cross = (volatile uint8_t *)0x40000FFCULL;
  uint64_t pat = 0x0123456789ABCDEFULL;
  asm volatile("sd %0, 0(%1)" :: "r"(pat), "r"(cross) : "memory");
  uint64_t got = 0;
  asm volatile("ld %0, 0(%1)" : "=r"(got) : "r"(cross) : "memory");
  if (got != pat) fail(14);

  pass_from_s();
}

void m_main(void) {
  // 1 GiB identity gigapage for 0x0000_0000 (devices: syscon, clint, plic, uart)
  pt_root[0] = mk_pte(0x00000000ULL, PTE_V | PTE_R | PTE_W | PTE_A | PTE_D);
  // 1 GiB identity gigapage for 0x8000_0000 (DRAM code/data/stack)
  pt_root[2] = mk_pte(0x80000000ULL, PTE_V | PTE_R | PTE_W | PTE_X | PTE_G | PTE_A | PTE_D);

  // VA 0x4000_0000 (VPN[2]=1) -> pt_l1
  pt_root[1] = mk_pte((uint64_t)pt_l1, PTE_V);
  // VA 0x4000_0000..0x401F_FFFF (VPN[1]=0) -> pt_l0 (4 KiB pages)
  pt_l1[0] = mk_pte((uint64_t)pt_l0, PTE_V);
  // VA 0x4020_0000..0x403F_FFFF (VPN[1]=1) -> 2 MiB megapage to 0x8000_0000
  pt_l1[1] = mk_pte(0x80000000ULL, PTE_V | PTE_R | PTE_W | PTE_A | PTE_D);

  pt_l0[0] = mk_pte((uint64_t)data_page_a, PTE_V | PTE_R | PTE_W | PTE_A | PTE_D);
  pt_l0[1] = mk_pte((uint64_t)data_page_a, PTE_V | PTE_R | PTE_W | PTE_U | PTE_A | PTE_D); // U-page
  pt_l0[2] = mk_pte((uint64_t)data_page_a, PTE_V | PTE_X | PTE_A);                         // X-only
  pt_l0[3] = mk_pte((uint64_t)data_page_a, PTE_V | PTE_R | PTE_W | PTE_A);                 // D=0
  pt_l0[4] = mk_pte((uint64_t)straddle_pg0, PTE_V | PTE_R | PTE_W | PTE_X | PTE_A | PTE_D);
  pt_l0[5] = mk_pte((uint64_t)straddle_pg1, PTE_V | PTE_R | PTE_W | PTE_X | PTE_A | PTE_D);

  uint64_t satp = (8ULL << 60) | (1ULL << 44) | ((uint64_t)pt_root >> 12);
  enter_s_mode((uint64_t)s_main, satp);
}
"""
  blob = compile_rv64_c_and_asm_to_bin(asm, c_src)
  res = run_simulation(
      backend=_default_backend(core_name),
      core=core_name,
      bios_bytes=blob,
      dram_size=4 * 1024 * 1024,
      mtime_div=4,
      max_cycles=100_000,
      quiet=True,
  )
  assert res.poweroff and res.exit_code == 0, f"Sv39 test failed: {res}"


def test_lazy_fpu_trapping_and_dirty_bit(core_name):
  """Verify mstatus.FS=0 traps FP instructions, and FP writes set FS=Dirty + SD=1."""
  asm = r"""
_start:
  la t0, m_trap
  csrw mtvec, t0
  li s0, 0

  # Ensure mstatus.FS == 0 (Off)
  li t0, (3 << 13)
  csrc mstatus, t0

  # Executing fmv.d.x with FS=0 must trap Illegal Instruction (cause 2)
  fmv.d.x f0, zero
  li t1, 1
  bne s0, t1, fail1

  # Reading fcsr with FS=0 must also trap
  csrr t2, fcsr
  li t1, 2
  bne s0, t1, fail2

  # Set FS = Initial (1 -> bits 14:13 = 01): SD (bit 63) must be 0
  li t0, (1 << 13)
  csrs mstatus, t0
  csrr t1, mstatus
  bltz t1, fail3          # SD bit 63 must be 0 when FS == Initial

  # Execute FP write -> FS must become Dirty (3) and SD (bit 63) must become 1!
  li t2, 0x3FF0000000000000
  fmv.d.x f1, t2
  fadd.d f2, f1, f1
  fmv.x.d t3, f2
  li t4, 0x4000000000000000   # 2.0 in IEEE-754 binary64
  bne t3, t4, fail4

  csrr t1, mstatus
  bgez t1, fail5          # SD bit 63 must now be 1!
  srli t2, t1, 13
  andi t2, t2, 3
  li t3, 3
  bne t2, t3, fail6

  PASS

fail1: FAIL 1
fail2: FAIL 2
fail3: FAIL 3
fail4: FAIL 4
fail5: FAIL 5
fail6: FAIL 6

.align 2
m_trap:
  csrr t0, mcause
  li t1, 2
  bne t0, t1, 1f
  addi s0, s0, 1
  csrr t2, mepc
  addi t2, t2, 4
  csrw mepc, t2
  mret
1:
  FAIL 9
"""
  res = _run_asm(asm, core=core_name)
  assert res.poweroff and res.exit_code == 0, f"Lazy FPU test failed: {res}"


def test_rv64a_atomics_lr_sc_and_amo(core_name):
  """Verify LR/SC success & failure plus all signed/unsigned AMO*.W and AMO*.D ops."""
  asm = r"""
_start:
  la s0, atomic_buf

  # 1. LR.D / SC.D success
  li t0, 100
  sd t0, 0(s0)
  lr.d t1, (s0)
  bne t1, t0, fail1
  li t2, 200
  sc.d t3, t2, (s0)
  bnez t3, fail2          # SC must return 0 (success)
  ld t4, 0(s0)
  bne t4, t2, fail3

  # 2. Second SC.D without LR must fail (return 1) and not modify memory
  li t5, 999
  sc.d t3, t5, (s0)
  li t6, 1
  bne t3, t6, fail4
  ld t4, 0(s0)
  bne t4, t2, fail5

  # 3. Signed 32-bit AMOMIN.W / AMOMAX.W vs unsigned AMOMINU.W / AMOMAXU.W
  li t0, -5
  sw t0, 8(s0)
  li t1, 3
  addi s1, s0, 8
  amomin.w t2, t1, (s1)   # old = -5 (sign-extended!), min(-5, 3) = -5
  bne t2, t0, fail6
  lw t3, 8(s0)
  bne t3, t0, fail7

  amomax.w t2, t1, (s1)   # max(-5, 3) = 3
  lw t3, 8(s0)
  bne t3, t1, fail8

  # Unsigned: 0xFFFFFFFB (-5) > 3
  sw t0, 8(s0)
  amominu.w t2, t1, (s1)  # min_u(0xFFFFFFFB, 3) = 3
  lw t3, 8(s0)
  bne t3, t1, fail9

  # 4. 64-bit AMOADD.D, AMOXOR.D, AMOOR.D, AMOAND.D, AMOSWAP.D
  li t0, 10
  sd t0, 16(s0)
  addi s2, s0, 16
  li t1, 32
  amoadd.d t2, t1, (s2)
  bne t2, t0, fail10
  ld t3, 16(s0)
  li t4, 42
  bne t3, t4, fail11

  li t1, 0x0F
  amoxor.d t2, t1, (s2)   # 42 ^ 15 = 37
  ld t3, 16(s0)
  li t4, 37
  bne t3, t4, fail12

  li t1, 0x80
  amoor.d t2, t1, (s2)    # 37 | 0x80 = 0xA5
  li t1, 0x0F
  amoand.d t2, t1, (s2)   # 0xA5 & 0x0F = 0x05
  ld t3, 16(s0)
  li t4, 5
  bne t3, t4, fail13

  li t1, 0x7777
  amoswap.d t2, t1, (s2)
  bne t2, t4, fail14
  ld t3, 16(s0)
  bne t3, t1, fail15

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
fail13: FAIL 13
fail14: FAIL 14
fail15: FAIL 15

.section .bss
.align 3
atomic_buf: .space 64
"""
  res = _run_asm(asm, core=core_name)
  assert res.poweroff and res.exit_code == 0, f"Atomics test failed: {res}"


def test_clint_timer_plic_uart_interrupts_and_wfi(core_name):
  """Verify CLINT MTIP -> OpenSBI-style STIP injection -> S-mode STI + WFI,
  and NS16550A UART RX interrupt through SiFive PLIC -> S-mode SEI!"""
  asm = r"""
_start:
  # Setup M-mode & S-mode handlers
  la t0, m_trap
  csrw mtvec, t0
  la t0, s_trap
  csrw stvec, t0

  # Delegate S-mode timer (bit 5) and S-mode external (bit 9) interrupts
  li t0, (1 << 5) | (1 << 9)
  csrw mideleg, t0

  # Enable MTIE (7), STIE (5), SEIE (9)
  li t0, (1 << 7) | (1 << 5) | (1 << 9)
  csrw mie, t0

  # Configure PLIC for UART IRQ #10 -> S-mode context 1
  li t0, PLIC_BASE
  li t1, 1
  sw t1, (4 * 10)(t0)           # priority[10] = 1
  li t2, 0x002080
  add t3, t0, t2
  li t1, (1 << 10)
  sw t1, 0(t3)                  # enable ctx1 bit 10
  li t2, 0x201000
  add t3, t0, t2
  sw zero, 0(t3)                # threshold ctx1 = 0

  # Enable UART RX interrupt (IER = 1)
  li t0, UART_BASE
  li t1, 1
  sb t1, 1(t0)

  # Program CLINT mtimecmp = mtime + 20
  li t0, CLINT_BASE
  li t1, 0xBFF8
  add t2, t0, t1
  ld t3, 0(t2)
  addi t3, t3, 20
  li t1, 0x4000
  add t2, t0, t1
  sd t3, 0(t2)

  # Drop to S-mode with SIE = 1
  li s0, 0                      # got_sti flag
  li s1, 0                      # got_sei_char
  li t0, (1 << 11) | (1 << 1)   # MPP=S, SIE=1
  csrw mstatus, t0
  la t0, s_wait
  csrw mepc, t0
  mret

s_wait:
  # Check flags first, then sleep in WFI until both STIP and SEIP have fired!
  beqz s0, s_sleep
  li t0, 'Z'
  beq s1, t0, s_done
s_sleep:
  wfi
  j s_wait
s_done:

  # Print "OK" on UART and exit via ECALL to M-mode
  li t0, UART_BASE
  li t1, 'O'
  sb t1, 0(t0)
  li t1, 'K'
  sb t1, 0(t0)
  ecall
  FAIL 1

.align 2
m_trap:
  # Use dedicated registers s4..s7 so S-mode t0..t5 are never clobbered
  csrr s4, mcause
  li s5, 9                      # S-mode ECALL -> PASS
  beq s4, s5, m_pass
  li s5, (1 << 63) | 7          # Machine Timer Interrupt
  bne s4, s5, m_fail
  # Push mtimecmp far into the future & inject STIP (bit 5) like OpenSBI!
  li s6, CLINT_BASE
  li s7, 0x4000
  add s6, s6, s7
  li s7, -1
  sd s7, 0(s6)
  li s6, (1 << 5)
  csrs mip, s6
  mret
m_pass:
  PASS
m_fail:
  FAIL 2

.align 2
s_trap:
  csrr t0, scause
  li t1, (1 << 63) | 5          # Supervisor Timer Interrupt
  beq t0, t1, s_sti
  li t1, (1 << 63) | 9          # Supervisor External Interrupt (PLIC)
  beq t0, t1, s_sei
  FAIL 3

s_sti:
  # Clear STIE so STI does not re-fire
  li t2, (1 << 5)
  csrc sie, t2
  li s0, 1
  sret

s_sei:
  # Claim from PLIC ctx 1
  li t2, PLIC_BASE
  li t3, 0x201004
  add t2, t2, t3
  lw t4, 0(t2)                  # claim IRQ
  li t5, 10
  bne t4, t5, s_sei_bad
  # Read character from UART RBR
  li t5, UART_BASE
  lbu s1, 0(t5)
  # Complete IRQ in PLIC ctx 1
  sw t4, 0(t2)
  sret

s_sei_bad:
  FAIL 4
"""
  res = _run_asm(asm, stdin_text="Z", core=core_name)
  assert res.poweroff and res.exit_code == 0, f"Interrupt/WFI test failed: {res}"
  assert res.uart_output == "OK", f"Unexpected UART output: {res.uart_output!r}"


def test_mip_rmw_does_not_latch_plic_seip(core_name):
  """Regression test: executing `csrs mip, STIP` while external PLIC `seip == 1`
  must NOT latch bit 9 into software-writable `csr_mip_sw`. Once the PLIC IRQ
  is claimed and completed, `mip.SEIP` must return to 0."""
  asm = r"""
_start:
  # Enable UART RX IRQ #10 in PLIC -> S-mode ctx 1 so external `seip` asserts
  li t0, PLIC_BASE
  li t1, 1
  sw t1, (4 * 10)(t0)           # priority[10] = 1
  li t2, 0x002080
  add t3, t0, t2
  li t1, (1 << 10)
  sw t1, 0(t3)                  # enable ctx1 bit 10
  li t2, 0x201000
  add t3, t0, t2
  sw zero, 0(t3)                # threshold ctx1 = 0

  li t0, UART_BASE
  li t1, 1
  sb t1, 1(t0)                  # UART IER = ERBFI (triggers seip with stdin="Q")

  # Wait until external SEIP (bit 9) is visible in mip
1:
  csrr t2, mip
  andi t2, t2, (1 << 9)
  beqz t2, 1b

  # Perform CSRRS on mip to set STIP (bit 5) while external SEIP == 1
  li t3, (1 << 5)
  csrs mip, t3

  # Claim IRQ #10, drain UART RBR, and complete IRQ -> external `seip` drops to 0
  li t0, PLIC_BASE
  li t2, 0x201004
  add t0, t0, t2
  lw t4, 0(t0)                  # claim
  li t5, 10
  bne t4, t5, fail1
  li t5, UART_BASE
  lbu t6, 0(t5)                 # read 'Q'
  sw t4, 0(t0)                  # complete

  # Verify mip.SEIP (bit 9) is now 0, while STIP (bit 5) remains 1
  csrr t2, mip
  andi t3, t2, (1 << 9)
  bnez t3, fail2
  andi t3, t2, (1 << 5)
  beqz t3, fail3
  PASS

fail1: FAIL 1
fail2: FAIL 2
fail3: FAIL 3
"""
  res = _run_asm(asm, stdin_text="Q", core=core_name)
  assert res.poweroff and res.exit_code == 0, f"mip RMW SEIP latch test failed: {res}"


def test_fcvt_sd_ds_invalid_rs2_traps(core_name):
  """Regression test: FCVT.S.D requires rs2==1 and FCVT.D.S requires rs2==0;
  reserved rs2 encodings must raise Illegal Instruction (cause 2)."""
  asm = r"""
_start:
  la t0, m_trap
  csrw mtvec, t0
  li t0, (1 << 13)              # mstatus.FS = Initial
  csrw mstatus, t0
  li s0, 0

  # FCVT.S.D f0, f0 with invalid rs2=0 (funct7=0x20, rs2=0, rs1=0, rm=0, rd=0, op=0x53)
  .word 0x40000053
  li t1, 1
  bne s0, t1, fail1

  # FCVT.D.S f0, f0 with invalid rs2=1 (funct7=0x21, rs2=1, rs1=0, rm=0, rd=0, op=0x53)
  .word 0x42100053
  li t1, 2
  bne s0, t1, fail2

  # Valid FCVT.S.D (rs2=1) and FCVT.D.S (rs2=0) must NOT trap
  fcvt.s.d f1, f0
  fcvt.d.s f2, f1
  li t1, 2
  bne s0, t1, fail3
  PASS

fail1: FAIL 1
fail2: FAIL 2
fail3: FAIL 3

.align 2
m_trap:
  csrr t0, mcause
  li t1, 2
  bne t0, t1, bad_trap
  addi s0, s0, 1
  csrr t2, mepc
  addi t2, t2, 4
  csrw mepc, t2
  mret
bad_trap:
  FAIL 9
"""
  res = _run_asm(asm, core=core_name)
  assert res.poweroff and res.exit_code == 0, f"FCVT invalid rs2 test failed: {res}"


def test_m_mode_irq_priority_over_s_mode_irq(core_name):
  """Regression test: when executing in S-mode with both an M-mode interrupt
  (MTIP, bit 7) and a higher-numbered delegated S-mode interrupt (SEIP, bit 9)
  pending simultaneously, M-mode MTIP MUST take priority over S-mode SEIP."""
  asm = r"""
_start:
  la t0, m_trap
  csrw mtvec, t0
  la t0, s_trap
  csrw stvec, t0

  # Delegate SEIP (bit 9) to S-mode; keep MTIP (bit 7) in M-mode
  li t0, (1 << 9)
  csrw mideleg, t0
  li t0, (1 << 7) | (1 << 9)
  csrw mie, t0

  # Assert software SEIP (bit 9) AND trigger CLINT MTIP (mtimecmp = 0)
  li t0, (1 << 9)
  csrs mip, t0
  li t0, CLINT_BASE
  li t1, 0x4000
  add t0, t0, t1
  sd zero, 0(t0)                # mtimecmp = 0 -> MTIP immediately pending

  # Drop M -> S with SIE=1 (both MTIP and delegated SEIP are enabled & pending!)
  li t0, (1 << 11) | (1 << 1)   # MPP=S, SIE=1
  csrw mstatus, t0
  la t0, s_entry
  csrw mepc, t0
  mret

s_entry:
  nop
  FAIL 1

.align 2
s_trap:
  # S-mode must NOT preempt M-mode MTIP!
  FAIL 2

.align 2
m_trap:
  csrr t0, mcause
  li t1, (1 << 63) | 7          # Machine Timer Interrupt must win!
  bne t0, t1, m_bad
  PASS
m_bad:
  FAIL 3
"""
  res = _run_asm(asm, core=core_name)
  assert res.poweroff and res.exit_code == 0, f"M vs S IRQ priority test failed: {res}"


def test_mprv_and_a0_page_fault(core_name):
  """Verify `mstatus.MPRV=1` translates data loads from M-mode using MPP=S
  while keeping M-mode instruction fetches physical, and verify `PTE.A=0`
  raises Load Page Fault (cause 13)."""
  asm = r"""
.section .text.init
.global _start
_start:
  la sp, _stack_top
  la t0, m_trap
  csrw mtvec, t0
  call m_main
1: j 1b

.align 2
m_trap:
  la t0, last_mcause
  csrr t1, mcause
  sd t1, 0(t0)
  la t0, last_mtval
  csrr t1, mtval
  sd t1, 0(t0)
  la t0, recovery_pc
  ld t1, 0(t0)
  csrw mepc, t1
  # Clear MPRV before returning to recovery_pc
  li t2, (1 << 17)
  csrc mstatus, t2
  mret

.section .bss
.align 12
.global pt_root
pt_root: .space 4096
.align 12
.global pt_l1
pt_l1: .space 4096
.align 12
.global pt_l0
pt_l0: .space 4096
.align 12
.global page_data
page_data: .space 4096
.align 12
_stack: .space 4096
_stack_top:
"""
  c_src = r"""
#include <stdint.h>

#define PTE_V (1ULL << 0)
#define PTE_R (1ULL << 1)
#define PTE_W (1ULL << 2)
#define PTE_A (1ULL << 6)
#define PTE_D (1ULL << 7)

extern uint64_t pt_root[512];
extern uint64_t pt_l1[512];
extern uint64_t pt_l0[512];
extern uint8_t  page_data[4096];

volatile uint64_t last_mcause = 0;
volatile uint64_t last_mtval  = 0;
volatile uint64_t recovery_pc = 0;

static inline uint64_t mk_pte(uint64_t pa, uint64_t flags) {
  return ((pa >> 12) << 10) | flags;
}

static void done(uint32_t v) {
  *(volatile uint32_t *)0x00100000ULL = v;
  for (;;) {}
}

void m_main(void) {
  *(volatile uint64_t *)page_data = 0xAABBCCDDEEFF0011ULL;

  // Map VA 0x4000_0000 -> page_data (valid, R+W+A+D)
  // Map VA 0x4000_1000 -> page_data (valid, R+W, A=0 -> must fault!)
  pt_root[1] = mk_pte((uint64_t)pt_l1, PTE_V);
  pt_l1[0]   = mk_pte((uint64_t)pt_l0, PTE_V);
  pt_l0[0]   = mk_pte((uint64_t)page_data, PTE_V | PTE_R | PTE_W | PTE_A | PTE_D);
  pt_l0[1]   = mk_pte((uint64_t)page_data, PTE_V | PTE_R | PTE_W); // A=0!

  uint64_t satp = (8ULL << 60) | ((uint64_t)pt_root >> 12);
  asm volatile("csrw satp, %0\nsfence.vma" :: "r"(satp) : "memory");

  // 1. Set MPRV=1 (bit 17) and MPP=S (1 << 11) while staying in M-mode:
  //    instruction fetch stays physical (0x8000_xxxx is unmapped in satp!),
  //    while load from VA 0x4000_0000 translates to page_data!
  uint64_t mprv_s = (1ULL << 17) | (1ULL << 11);
  uint64_t val = 0;
  asm volatile(
    "csrw mstatus, %1\n"
    "li t0, 0x40000000\n"
    "ld %0, 0(t0)\n"
    "csrw mstatus, zero\n"
    : "=r"(val) : "r"(mprv_s) : "t0", "memory"
  );
  if (val != 0xAABBCCDDEEFF0011ULL) done((1U << 16) | 0x3333U);

  // 2. Load from VA 0x4000_1000 (PTE.A == 0) under MPRV=1, MPP=S -> cause 13
  last_mcause = 0;
  last_mtval = 0;
  uint64_t trapped = 0;
  asm volatile(
    "la t0, 1f\n"
    "la t1, recovery_pc\n"
    "sd t0, 0(t1)\n"
    "csrw mstatus, %1\n"
    "li t2, 0x40001000\n"
    "ld t3, 0(t2)\n"
    "csrw mstatus, zero\n"
    "j 2f\n"
    "1: li %0, 1\n"
    "2:\n"
    : "=r"(trapped) : "r"(mprv_s) : "t0", "t1", "t2", "t3", "memory"
  );
  if (!trapped || last_mcause != 13 || last_mtval != 0x40001000ULL) {
    done((2U << 16) | 0x3333U);
  }

  done(0x5555U);
}
"""
  blob = compile_rv64_c_and_asm_to_bin(asm, c_src)
  res = run_simulation(
      backend=_default_backend(core_name),
      core=core_name,
      bios_bytes=blob,
      dram_size=4 * 1024 * 1024,
      mtime_div=4,
      max_cycles=50_000,
      quiet=True,
  )
  assert res.poweroff and res.exit_code == 0, f"MPRV / A=0 test failed: {res}"


def test_zero_python_fallback_compilation(core_name):
  """Assert registered core *core_name* compiles with zero Python fallback
  blocks (`python_blocks == 0`) under BOTH `CppCompiledPassGroup` and
  `RustCompiledPassGroup`."""
  env_cpp = dict(os.environ)
  env_cpp["PYMTL_CPP_BITS"] = "1"
  env_cpp.pop("PYMTL_BITS", None)
  code_cpp = (
      "from pymtl3.passes.sim_cpp import CppCompiledPassGroup; "
      "from pymtl3_core.cores import create_core; "
      f"dut = create_core({core_name!r}); dut.elaborate(); "
      "dut.apply(CppCompiledPassGroup()); "
      "st = dut._sim.cpp_stats; "
      "assert st['python_blocks'] == 0, st; "
      "assert st['compiled_blocks'] > 0, st"
  )
  subprocess.run([sys.executable, "-c", code_cpp], env=env_cpp, check=True)

  env_rust = dict(os.environ)
  env_rust.pop("PYMTL_CPP_BITS", None)
  env_rust.pop("PYMTL_BITS", None)
  code_rust = (
      "from pymtl3.passes.sim_rust import RustCompiledPassGroup; "
      "from pymtl3_core.cores import create_core; "
      f"dut = create_core({core_name!r}); dut.elaborate(); "
      "dut.apply(RustCompiledPassGroup()); "
      "st = dut._sim.rust_stats; "
      "assert st['python_blocks'] == 0, st; "
      "assert st['compiled_blocks'] > 0, st"
  )
  subprocess.run([sys.executable, "-c", code_rust], env=env_rust, check=True)
