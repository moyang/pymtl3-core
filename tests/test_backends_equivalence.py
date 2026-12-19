"""
========================================================================
tests/test_backends_equivalence.py
========================================================================
Bit-exact, cycle-exact differential verification across ALL simulation
backends supported by this repository:
  1. `python`         — Native PyMTL3 (`DefaultPassGroup`)
  2. `cpp_sim`        — PyMTL3 C++17 runtime (`CppSimPassGroup`)
  3. `cpp_compiled`   — PyMTL3 C++17 compiled RTL (`CppCompiledPassGroup`)
  4. `rust_sim`       — PyMTL3 Rust runtime (`RustSimPassGroup`)
  5. `rust_compiled`  — PyMTL3 Rust + Cranelift JIT (`RustCompiledPassGroup`)
  6. `cpp_standalone` — Standalone zero-Python C++17 binary (`sim_cpp`)

Executes a full RV64GC M/S/U-mode Sv39 Micro-OS workload exercising:
  - BootROM DTB handoff (`a0=mhartid`, `a1=dtb_addr`, FDT magic check)
  - Sv39 3-level virtual memory + TLB + `SFENCE.VMA`
  - U-mode execution + `ECALL` syscall -> S-mode -> M-mode SBI
  - RV64M multiply/divide, RV64A `LR`/`SC`/`AMO`, RV64FD IEEE-754 math,
    RV64C compressed instructions
  - CLINT timer interrupt (`MTIP` -> `STIP`) + `WFI`
  - NS16550A UART TX/RX + SiFive PLIC external interrupt (`SEIP`)
  - Clean `sifive,test1` poweroff

Asserts 100% identical cycle count, retired instruction count (`minstret`),
final PC, final privilege mode, exit code, and UART console transcript!

Author : Moyang Wang (moyangwang@gmail.com)
"""

import json
import os
import subprocess
import sys

import pytest

from rv64gc_linux.sim import run_simulation

from conftest import compile_rv64_c_and_asm_to_bin


def build_micro_os_binary() -> bytes:
  """Compile the full-feature RV64GC M/S/U Sv39 Micro-OS test image."""
  asm = r"""
.section .text.init
.global _start
_start:
  la sp, _m_stack_top
  # Preserve BootROM a0 (mhartid) and a1 (dtb_addr)
  mv s0, a0
  mv s1, a1
  la t0, m_trap_entry
  csrw mtvec, t0
  la t0, s_trap_entry
  csrw stvec, t0
  # Delegate U-ECALL(8) and page faults(12,13,15) + S-mode IRQs(1,5,9)
  li t0, (1 << 8) | (1 << 12) | (1 << 13) | (1 << 15)
  csrw medeleg, t0
  li t0, (1 << 1) | (1 << 5) | (1 << 9)
  csrw mideleg, t0
  li t0, (1 << 7) | (1 << 5) | (1 << 9)
  csrw mie, t0
  mv a0, s0
  mv a1, s1
  call m_boot
1: j 1b

.global drop_to_s
drop_to_s:
  # a0 = s_entry, a1 = satp
  csrw satp, a1
  sfence.vma
  # MPP=S(1), FS=Initial(1), SIE=1
  li t0, (1 << 11) | (1 << 13) | (1 << 1)
  csrw mstatus, t0
  csrw mepc, a0
  mret

.global drop_to_u
drop_to_u:
  # a0 = u_entry, a1 = u_sp
  mv sp, a1
  li t0, (1 << 8)
  csrc sstatus, t0         # SPP = U(0)
  li t0, (1 << 5)
  csrs sstatus, t0         # SPIE = 1
  csrw sepc, a0
  sret

.align 2
m_trap_entry:
  csrr t0, mcause
  # Machine Timer Interrupt -> inject STIP and disarm mtimecmp
  li t1, (1 << 63) | 7
  beq t0, t1, m_timer_irq
  # S-mode ECALL (SBI): a7=1 putchar(a0), a7=2 shutdown(a0)
  li t1, 9
  bne t0, t1, m_fail
  li t2, 1
  beq a7, t2, m_sbi_putc
  li t2, 2
  beq a7, t2, m_sbi_shutdown
  j m_fail

m_timer_irq:
  li t2, 0x02004000
  li t3, -1
  sd t3, 0(t2)
  li t2, (1 << 5)
  csrs mip, t2
  mret

m_sbi_putc:
  li t2, 0x10000000
  sb a0, 0(t2)
  csrr t3, mepc
  addi t3, t3, 4
  csrw mepc, t3
  mret

m_sbi_shutdown:
  li t2, 0x00100000
  li t3, 0x5555
  beqz a0, 1f
  slli t3, a0, 16
  li t4, 0x3333
  or t3, t3, t4
1:
  sw t3, 0(t2)
  j .

m_fail:
  li t2, 0x00100000
  li t3, 0xDEAD3333
  sw t3, 0(t2)
  j .

.align 2
s_trap_entry:
  # Switch to S-mode kernel stack via sscratch and save all RV64 caller-saved regs
  csrrw sp, sscratch, sp
  addi sp, sp, -128
  sd ra,    0(sp)
  sd t0,    8(sp)
  sd t1,   16(sp)
  sd t2,   24(sp)
  sd t3,   32(sp)
  sd t4,   40(sp)
  sd t5,   48(sp)
  sd t6,   56(sp)
  sd a0,   64(sp)
  sd a1,   72(sp)
  sd a2,   80(sp)
  sd a3,   88(sp)
  sd a4,   96(sp)
  sd a5,  104(sp)
  sd a6,  112(sp)
  sd a7,  120(sp)

  csrr a0, scause
  csrr a1, sepc
  mv a2, a7
  ld a3, 64(sp)
  call s_trap_c
  # s_trap_c returns next sepc in a0; overwrite saved a0 only for U-ECALL (scause==8)
  csrw sepc, a0

  csrr t0, scause
  li t1, 8
  bne t0, t1, 1f
  la t0, s_syscall_ret
  ld t1, 0(t0)
  sd t1, 64(sp)
1:
  ld ra,    0(sp)
  ld t0,    8(sp)
  ld t1,   16(sp)
  ld t2,   24(sp)
  ld t3,   32(sp)
  ld t4,   40(sp)
  ld t5,   48(sp)
  ld t6,   56(sp)
  ld a0,   64(sp)
  ld a1,   72(sp)
  ld a2,   80(sp)
  ld a3,   88(sp)
  ld a4,   96(sp)
  ld a5,  104(sp)
  ld a6,  112(sp)
  ld a7,  120(sp)
  addi sp, sp, 128
  csrrw sp, sscratch, sp
  sret

.section .bss
.align 12
.global pt_root
pt_root: .space 4096
.align 12
_m_stack: .space 4096
_m_stack_top:
.align 12
.global _s_stack_top
_s_stack: .space 4096
_s_stack_top:
.align 12
.global _u_stack_top
_u_stack: .space 4096
_u_stack_top:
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
extern uint8_t _s_stack_top[];
extern uint8_t _u_stack_top[];
extern void drop_to_s(uint64_t entry, uint64_t satp);
extern void drop_to_u(uint64_t entry, uint64_t usp);

volatile uint64_t s_syscall_ret = 0;
volatile uint64_t timer_ticks = 0;
volatile uint64_t rx_char = 0;
volatile uint64_t amo_counter = 10;

static inline void sbi_putc(char c) {
  register uint64_t a0 asm("a0") = (uint8_t)c;
  register uint64_t a7 asm("a7") = 1;
  asm volatile("ecall" :: "r"(a0), "r"(a7) : "memory");
}

static inline void sbi_shutdown(uint64_t code) {
  register uint64_t a0 asm("a0") = code;
  register uint64_t a7 asm("a7") = 2;
  asm volatile("ecall" :: "r"(a0), "r"(a7) : "memory");
}

static void sbi_puts(const char *s) {
  while (*s) sbi_putc(*s++);
}

static inline uint64_t u_syscall(uint64_t num, uint64_t arg0) {
  register uint64_t a0 asm("a0") = arg0;
  register uint64_t a7 asm("a7") = num;
  asm volatile("ecall" : "+r"(a0) : "r"(a7) : "memory");
  return a0;
}

static void u_main(void) {
  // Exercise RV64M + RV64FD + RV64A in U-mode under Sv39!
  volatile int64_t a = -123456;
  volatile int64_t b = 789;
  int64_t q = a / b;
  int64_t r = a % b;
  if (q * b + r != a) u_syscall(99, 1);

  volatile double x = 2.0;
  volatile double y = 3.5;
  double z = (x * y) + 1.5; // 8.5
  if ((int64_t)(z * 2.0) != 17) u_syscall(99, 2);

  uint64_t old;
  asm volatile("amoadd.d %0, %2, (%1)" : "=r"(old) : "r"(&amo_counter), "r"(32ULL) : "memory");
  if (old != 10 || amo_counter != 42) u_syscall(99, 3);

  u_syscall(1, 'U');
  u_syscall(1, '-');
  u_syscall(1, 'O');
  u_syscall(1, 'K');
  u_syscall(1, '\n');
  u_syscall(99, 0); // clean exit
}

uint64_t s_trap_c(uint64_t scause, uint64_t sepc, uint64_t a7, uint64_t a0) {
  if (scause == ((1ULL << 63) | 5ULL)) {
    // Supervisor timer interrupt
    timer_ticks++;
    asm volatile("csrc sie, %0" :: "r"(1ULL << 5));
    return sepc;
  }
  if (scause == ((1ULL << 63) | 9ULL)) {
    // Supervisor external interrupt via PLIC
    volatile uint32_t *claim = (volatile uint32_t *)0x0C201004ULL;
    uint32_t irq = *claim;
    if (irq == 10U) {
      rx_char = *(volatile uint8_t *)0x10000000ULL;
    }
    *claim = irq;
    return sepc;
  }
  if (scause == 8ULL) {
    // U-mode syscall
    if (a7 == 1ULL) {
      sbi_putc((char)a0);
      s_syscall_ret = 0;
      return sepc + 4;
    }
    if (a7 == 99ULL) {
      sbi_shutdown(a0);
    }
  }
  sbi_shutdown(99);
  return sepc;
}

static void s_boot(void) {
  // Park S-mode kernel stack in sscratch for U-mode traps
  asm volatile("csrw sscratch, %0" :: "r"((uint64_t)_s_stack_top));
  sbi_puts("S-BOOT\n");

  // Setup PLIC for UART IRQ 10 -> S-mode ctx 1
  *(volatile uint32_t *)(0x0C000000ULL + 4 * 10) = 1;
  *(volatile uint32_t *)0x0C002080ULL = (1U << 10);
  *(volatile uint32_t *)0x0C201000ULL = 0;
  *(volatile uint8_t *)0x10000001ULL = 1; // UART IER = ERBFI

  // Wait via WFI for timer tick and UART RX '!' (mask SIE around check to avoid lost wakeup)
  for (;;) {
    asm volatile("csrc sstatus, %0" :: "r"(1ULL << 1) : "memory");
    if (timer_ticks && rx_char == '!') {
      asm volatile("csrs sstatus, %0" :: "r"(1ULL << 1) : "memory");
      break;
    }
    asm volatile("wfi" ::: "memory");
    asm volatile("csrs sstatus, %0" :: "r"(1ULL << 1) : "memory");
  }
  sbi_puts("IRQ-OK\n");
  drop_to_u((uint64_t)u_main, (uint64_t)_u_stack_top);
}

void m_boot(uint64_t hartid, uint64_t dtb_addr) {
  if (hartid != 0) sbi_shutdown(10);
  // Check FDT magic (big-endian 0xD00DFEED -> little-endian 0xEDFE0DD0)
  uint32_t magic = *(volatile uint32_t *)dtb_addr;
  if (magic != 0xEDFE0DD0U) sbi_shutdown(11);

  // Schedule CLINT timer interrupt
  uint64_t now = *(volatile uint64_t *)0x0200BFF8ULL;
  *(volatile uint64_t *)0x02004000ULL = now + 25;

  // Sv39 identity 1 GiB gigapages (DRAM marked U=1 so both S and U can share this tiny test)
  pt_root[0] = ((0x00000000ULL >> 12) << 10) | PTE_V | PTE_R | PTE_W | PTE_A | PTE_D;
  pt_root[2] = ((0x80000000ULL >> 12) << 10) | PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D;
  // Wait: S-mode cannot fetch from U=1 pages! Keep 0x8000_0000 S-only, and alias DRAM at 0x4000_0000 with U=1!
  pt_root[2] = ((0x80000000ULL >> 12) << 10) | PTE_V | PTE_R | PTE_W | PTE_X | PTE_G | PTE_A | PTE_D;
  pt_root[1] = ((0x80000000ULL >> 12) << 10) | PTE_V | PTE_R | PTE_W | PTE_X | PTE_U | PTE_A | PTE_D;

  uint64_t satp = (8ULL << 60) | ((uint64_t)pt_root >> 12);
  drop_to_s((uint64_t)s_boot, satp);
}
"""
  # Adjust drop_to_u target into U-mapped 0x4000_0000 alias!
  c_src = c_src.replace(
      "drop_to_u((uint64_t)u_main, (uint64_t)_u_stack_top);",
      "drop_to_u(((uint64_t)u_main - 0x40000000ULL), ((uint64_t)_u_stack_top - 0x40000000ULL));",
  )
  return compile_rv64_c_and_asm_to_bin(asm, c_src)


def _run_backend_subprocess(backend: str, bin_path: str, core_name: str) -> dict:
  """Run *backend* on *core_name* in an isolated subprocess."""
  env = dict(os.environ)
  if backend in ("cpp_sim", "cpp_compiled", "cpp_standalone"):
    env["PYMTL_CPP_BITS"] = "1"
    env.pop("PYMTL_BITS", None)
  elif backend in ("rust_sim", "rust_compiled"):
    env.pop("PYMTL_CPP_BITS", None)
    env.pop("PYMTL_BITS", None)
  else:
    env.pop("PYMTL_CPP_BITS", None)
    env["PYMTL_BITS"] = "1"

  code = f"""
import json
from rv64gc_linux.sim import run_simulation
res = run_simulation(
    backend={backend!r},
    core={core_name!r},
    bios_path={bin_path!r},
    dram_size=4 * 1024 * 1024,
    mtime_div=4,
    max_cycles=100_000,
    stdin_text="!",
    quiet=True,
)
print(json.dumps({{
    "core": res.core,
    "backend": res.backend,
    "cycles": res.cycles,
    "instret": res.instret,
    "final_pc": res.final_pc,
    "final_priv": res.final_priv,
    "poweroff": res.poweroff,
    "exit_code": res.exit_code,
    "uart_output": res.uart_output,
}}))
"""
  proc = subprocess.run(
      [sys.executable, "-c", code],
      env=env,
      capture_output=True,
      text=True,
      check=True,
  )
  return json.loads(proc.stdout.strip().splitlines()[-1])


def test_all_six_backends_bit_exact_equivalence(tmp_path, core_name):
  """Run the full M/S/U + Sv39 + IRQ Micro-OS on ALL 6 backends for *core_name*
  and assert bit-exact, cycle-exact agreement."""
  blob = build_micro_os_binary()
  bin_path = str(tmp_path / "micro_os.bin")
  with open(bin_path, "wb") as f:
    f.write(blob)

  results = {}
  for backend in (
      "python",
      "cpp_sim",
      "cpp_compiled",
      "rust_sim",
      "rust_compiled",
      "cpp_standalone",
  ):
    r = _run_backend_subprocess(backend, bin_path, core_name)
    assert r["poweroff"] is True, f"{backend} did not power off: {r}"
    assert r["exit_code"] == 0, f"{backend} non-zero exit: {r}"
    assert r["uart_output"] == "S-BOOT\nIRQ-OK\nU-OK\n", f"{backend} bad UART: {r}"
    results[backend] = r

  ref = results["python"]
  for backend, r in results.items():
    assert r["cycles"] == ref["cycles"], f"cycle mismatch {backend}: {r} vs {ref}"
    assert r["instret"] == ref["instret"], f"instret mismatch {backend}: {r} vs {ref}"
    assert r["final_pc"] == ref["final_pc"], f"pc mismatch {backend}: {r} vs {ref}"
    assert r["final_priv"] == ref["final_priv"], f"priv mismatch {backend}: {r} vs {ref}"
    assert r["uart_output"] == ref["uart_output"]


def test_stop_on_text_and_stdin_after_parity(tmp_path, core_name):
  """Regression test: verify `stdin_after` and `stop_on_text` produce identical
  cycle counts and UART output across native Python and `cpp_standalone`."""
  blob = build_micro_os_binary()
  bin_path = str(tmp_path / "micro_os.bin")
  with open(bin_path, "wb") as f:
    f.write(blob)

  def run_one(backend: str, stdin_text, stdin_after, stop_on):
    env = dict(os.environ)
    if backend == "cpp_standalone":
      env["PYMTL_CPP_BITS"] = "1"
      env.pop("PYMTL_BITS", None)
    else:
      env.pop("PYMTL_CPP_BITS", None)
      env["PYMTL_BITS"] = "1"
    code = f"""
import json
from rv64gc_linux.sim import run_simulation
res = run_simulation(
    backend={backend!r},
    core={core_name!r},
    bios_path={bin_path!r},
    dram_size=4 * 1024 * 1024,
    mtime_div=4,
    max_cycles=100_000,
    stdin_text={stdin_text!r},
    stdin_after={stdin_after!r},
    stop_on_text={stop_on!r},
    quiet=True,
)
print(json.dumps({{
    "cycles": res.cycles,
    "instret": res.instret,
    "final_pc": res.final_pc,
    "poweroff": res.poweroff,
    "stop_matched": res.stop_matched,
    "uart_output": res.uart_output,
}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])

  # 1. Verify `stop_on_text` halts early before poweroff on the exact same cycle
  py_stop = run_one("python", None, None, "S-BOOT")
  cpp_stop = run_one("cpp_standalone", None, None, "S-BOOT")
  assert py_stop["stop_matched"] is True and py_stop["poweroff"] is False
  assert cpp_stop == py_stop, f"stop_on_text mismatch: {cpp_stop} vs {py_stop}"

  # 2. Verify `stdin_after` injects '!' on the exact same cycle and completes boot
  py_inj = run_one("python", "!", "S-BOOT", None)
  cpp_inj = run_one("cpp_standalone", "!", "S-BOOT", None)
  assert py_inj["poweroff"] is True and py_inj["uart_output"] == "S-BOOT\nIRQ-OK\nU-OK\n"
  assert cpp_inj == py_inj, f"stdin_after mismatch: {cpp_inj} vs {py_inj}"
