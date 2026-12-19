"""
==========================================================================
core.py
==========================================================================
Backward-compatible shim for legacy imports of `InOrderRV64GCCoreRTL`.
Canonical implementation lives in `InOrderProc.py`, `InOrderProcCtrl.py`,
and `InOrderProcDpath.py`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from .InOrderProc import InOrderProc

InOrderRV64GCCoreRTL = InOrderProc

__all__ = [
  "InOrderProc",
  "InOrderRV64GCCoreRTL",
]
