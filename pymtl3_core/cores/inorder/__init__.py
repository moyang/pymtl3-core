"""
==========================================================================
__init__.py
==========================================================================
5-stage pipelined in-order RV64GC processor (`in-order`).

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from .core import InOrderRV64GCCoreRTL

InOrderProc = InOrderRV64GCCoreRTL

__all__ = [
  "InOrderProc",
  "InOrderRV64GCCoreRTL",
]
