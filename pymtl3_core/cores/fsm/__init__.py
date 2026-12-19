"""
==========================================================================
__init__.py
==========================================================================
Reference non-pipelined, single-issue, multi-cycle FSM RV64GC processor
(`fsm`), structurally decomposed into `FsmProc`, `FsmProcCtrl`, and
`FsmProcDpath`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from .FsmProc import FsmProc
from .FsmProcCtrl import FsmProcCtrl
from .FsmProcDpath import FsmProcDpath

# Legacy aliases retained for backward compatibility
FsmRV64GCCoreRTL   = FsmProc
RV64GCLinuxCoreRTL = FsmProc

__all__ = [
  "FsmProc",
  "FsmProcCtrl",
  "FsmProcDpath",
  "FsmRV64GCCoreRTL",
  "RV64GCLinuxCoreRTL",
]
