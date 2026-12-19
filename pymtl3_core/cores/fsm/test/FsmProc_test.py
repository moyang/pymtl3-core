"""
==========================================================================
FsmProc_test.py
==========================================================================
Co-located Batten-style processor test suite for `FsmProc`.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3_core.cores import FsmProc
from pymtl3_core.test_utils import BaseProcTests


class TestFsmProc( BaseProcTests ):
  ProcType = FsmProc
