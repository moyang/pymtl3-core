/*
 * ========================================================================
 * benchmarks/start.S
 * ========================================================================
 * Minimal bare-metal RV64GC M-mode startup for the pymtl3-core benchmark
 * suite (enables FPU, installs a trap-fail handler, sets stack, runs
 * bench_main, and signals clean exit via SiFive Test Finisher).
 *
 * Author : Moyang Wang (moyangwang@gmail.com)
 */

.section .text.init
.global _start

_start:
  la   sp, _bench_stack_top
  la   t0, _trap_fail
  csrw mtvec, t0
  /* Enable FPU (mstatus.FS = Initial = 1 << 13) */
  li   t0, (1 << 13)
  csrs mstatus, t0
  /* Clear BSS */
  la   t0, _bss_start
  la   t1, _bss_end
1:
  bgeu t0, t1, 2f
  sd   zero, 0(t0)
  addi t0, t0, 8
  j    1b
2:
  call bench_main
  /* Clean pass exit via SiFive Test Finisher */
  li   t0, 0x00100000
  li   t1, 0x5555
  beqz a0, 3f
  slli t1, a0, 16
  li   t3, 0x3333
  or   t1, t1, t3
3:
  sw   t1, 0(t0)
4:
  j    4b

.align 2
_trap_fail:
  csrr t2, mcause
  slli t2, t2, 16
  li   t3, 0x3333
  or   t2, t2, t3
  li   t0, 0x00100000
  sw   t2, 0(t0)
5:
  j    5b

.section .bss
.align 12
_bench_stack:
  .space 32768
_bench_stack_top:
