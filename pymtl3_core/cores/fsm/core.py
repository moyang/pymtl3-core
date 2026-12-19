"""
==========================================================================
core.py
==========================================================================
Backward-compatible shim for legacy imports of `FsmRV64GCCoreRTL` and
`RV64GCLinuxCoreRTL`. Canonical implementation lives in `FsmProc.py`,
`FsmProcCtrl.py`, and `FsmProcDpath.py`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from .FsmProc import FsmProc

FsmRV64GCCoreRTL   = FsmProc
RV64GCLinuxCoreRTL = FsmProc

__all__ = [
  "FsmProc",
  "FsmRV64GCCoreRTL",
  "RV64GCLinuxCoreRTL",
]
