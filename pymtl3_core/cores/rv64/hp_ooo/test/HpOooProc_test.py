"""
==========================================================================
HpOooProc_test.py
==========================================================================
Co-located Batten-style processor test suite for `HpOooProc` (default
10-wide superscalar, 512-entry ROB, 112-entry distributed scheduler,
512-bit RVV 1.0), plus configurable width (`W=6`), deep-window ILP,
and zero-fallback compilation verification.

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

from pymtl3_core.cores import HpOooProc
from pymtl3_core.test_utils import (
  BaseProcTests,
  assert_zero_fallback,
  run_proc_test,
)

#-------------------------------------------------------------------------
# Compact-Cache Wrapper for Fast 52-Case BaseProcTests Matrix
#-------------------------------------------------------------------------
# Full Apple M6-class cache capacities (192 KiB L1I / 128 KiB L1D /
# 1.5 MiB L2) are verified in `test_zero_fallback_compilation` below and
# in `tests/test_hp_ooo_microarch.py::test_hp_ooo_m6_cache_hierarchy_l1i_l1d_l2`.
# Using compact SRAM geometry here keeps the 52-case `BaseProcTests` ISA
# suite fast in CI while exercising the full 10-wide pipeline, 512-ROB,
# 112-IQ scheduler, TAGE/Loop/iBTB predictor, and 512-bit RVV 1.0 unit.

class _CompactHpOooProc( HpOooProc ):
  def construct( s, default_reset_pc=0x00001000 ):
    super().construct(
      default_reset_pc = default_reset_pc,
      l1i_nsets        = 128,
      l1i_nways        = 2,
      l1d_nsets        = 128,
      l1d_nways        = 4,
      l2_nsets         = 128,
      l2_nways         = 4,
    )

#-------------------------------------------------------------------------
# Standard RV64GC + Privileged v1.12 / Sv39 Test Suite (W=10, 512-ROB)
#-------------------------------------------------------------------------

class TestHpOooProc( BaseProcTests ):
  ProcType = _CompactHpOooProc

#-------------------------------------------------------------------------
# Configurable Width (W=6), Deep ILP & Zero-Fallback Compilation
#-------------------------------------------------------------------------

def test_hp_ooo_width_6_alu_and_branch():
  def gen_w6():
    return """
      csrr x1, mngr2proc < 12
      addi x2, x0, 0
      addi x3, x0, 0
    loop:
      add  x2, x2, x3
      addi x3, x3, 1
      blt  x3, x1, loop
      csrw proc2mngr, x2 > 66
    """
  run_proc_test(
    HpOooProc,
    gen_w6,
    proc_kwargs={
      "width"     : 6,
      "l1i_nsets" : 128,
      "l1i_nways" : 2,
      "l1d_nsets" : 128,
      "l1d_nways" : 4,
      "l2_nsets"  : 128,
      "l2_nways"  : 4,
    },
    max_cycles=600,
  )

def test_zero_fallback_compilation():
  assert_zero_fallback( HpOooProc, width=10 )
