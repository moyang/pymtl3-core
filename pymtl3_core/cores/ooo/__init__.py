"""
==========================================================================
__init__.py
==========================================================================
Configurable superscalar out-of-order RV64GC processor (`ooo`, default
width = 5).

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from .CommitUnit import CommitUnit
from .DecodeRenameUnit import DecodeRenameUnit
from .ExecCluster import ExecCluster
from .FetchFrontend import FetchFrontend
from .OooLsuUnit import OooLsuUnit
from .OooProc import OooProc

OooRV64GCCoreRTL = OooProc

__all__ = [
  "CommitUnit",
  "DecodeRenameUnit",
  "ExecCluster",
  "FetchFrontend",
  "OooLsuUnit",
  "OooProc",
  "OooRV64GCCoreRTL",
]
