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
# Standard RV64GC + Privileged v1.12 / Sv39 Test Suite (W=10, 512-ROB)
#-------------------------------------------------------------------------

class TestHpOooProc( BaseProcTests ):
  ProcType = HpOooProc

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
    proc_kwargs={ "width": 6 },
    max_cycles=600,
  )

def test_zero_fallback_compilation():
  assert_zero_fallback( HpOooProc, width=10 )
