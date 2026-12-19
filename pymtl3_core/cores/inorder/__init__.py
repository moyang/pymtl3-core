"""
==========================================================================
__init__.py
==========================================================================
5-stage pipelined single-issue in-order RV64GC processor (`in-order`),
structurally decomposed into `InOrderProc`, `InOrderProcCtrl`, and
`InOrderProcDpath`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from .InOrderProc import InOrderProc
from .InOrderProcCtrl import InOrderProcCtrl
from .InOrderProcDpath import InOrderProcDpath

# Legacy alias retained for backward compatibility
InOrderRV64GCCoreRTL = InOrderProc

__all__ = [
  "InOrderProc",
  "InOrderProcCtrl",
  "InOrderProcDpath",
  "InOrderRV64GCCoreRTL",
]
