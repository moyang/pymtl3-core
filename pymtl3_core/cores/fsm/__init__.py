"""
==========================================================================
__init__.py
==========================================================================
Reference non-pipelined, single-issue, in-order multi-cycle FSM RV64GC
processor (`fsm`).

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from .core import FsmRV64GCCoreRTL, RV64GCLinuxCoreRTL

FsmProc = FsmRV64GCCoreRTL

__all__ = [
  "FsmProc",
  "FsmRV64GCCoreRTL",
  "RV64GCLinuxCoreRTL",
]
