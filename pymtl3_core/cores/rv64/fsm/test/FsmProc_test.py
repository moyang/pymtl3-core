"""
==========================================================================
FsmProc_test.py
==========================================================================
Co-located Batten-style processor test suite for `FsmProc`.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3_core.cores import FsmProc
from pymtl3_core.test_utils import BaseProcTests, assert_zero_fallback


class TestFsmProc( BaseProcTests ):
  ProcType = FsmProc


def test_zero_fallback_compilation():
  assert_zero_fallback( FsmProc )
