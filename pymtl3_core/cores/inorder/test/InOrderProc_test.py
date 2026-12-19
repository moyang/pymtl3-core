"""
==========================================================================
InOrderProc_test.py
==========================================================================
Co-located Batten-style processor test suite for `InOrderProc`.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3_core.cores import InOrderProc
from pymtl3_core.test_utils import BaseProcTests


class TestInOrderProc( BaseProcTests ):
  ProcType = InOrderProc
