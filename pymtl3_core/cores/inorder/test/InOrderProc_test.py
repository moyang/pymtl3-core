"""
==========================================================================
InOrderProc_test.py
==========================================================================
Co-located Batten-style processor test suite for `InOrderProc`.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3_core.cores import InOrderProc
from pymtl3_core.test_utils import BaseProcTests, assert_zero_fallback


class TestInOrderProc( BaseProcTests ):
  ProcType = InOrderProc


def test_zero_fallback_compilation():
  assert_zero_fallback( InOrderProc )
