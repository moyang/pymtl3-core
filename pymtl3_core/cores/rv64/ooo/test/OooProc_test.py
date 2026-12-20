"""
==========================================================================
OooProc_test.py
==========================================================================
Co-located Batten-style processor test suite for `OooProc` (default W=5,
plus configurable W=2 superscalar test and zero-fallback compilation
verification).

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3_core.cores import OooProc
from pymtl3_core.test_utils import (
  BaseProcTests,
  assert_zero_fallback,
  run_proc_test,
)

#-------------------------------------------------------------------------
# Standard RV64GC + Privileged v1.12 / Sv39 Test Suite (W=5)
#-------------------------------------------------------------------------

class TestOooProc( BaseProcTests ):
  ProcType = OooProc

#-------------------------------------------------------------------------
# Configurable Superscalar Width (W=2) & Zero-Fallback Compilation
#-------------------------------------------------------------------------

def test_ooo_width_2_alu_and_branch():
  def gen_w2():
    return """
      csrr x1, mngr2proc < 10
      addi x2, x0, 0
      addi x3, x0, 0
    loop:
      add  x2, x2, x3
      addi x3, x3, 1
      blt  x3, x1, loop
      csrw proc2mngr, x2 > 45
    """
  run_proc_test(
    OooProc,
    gen_w2,
    proc_kwargs={ "width": 2 },
    max_cycles=500,
  )

def test_zero_fallback_compilation():
  assert_zero_fallback( OooProc, width=5 )
