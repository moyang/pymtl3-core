"""
==========================================================================
__init__.py
==========================================================================
Pluggable RV64GC CPU core implementations, interface contract, and core
registry.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from .fsm import FsmProc, FsmRV64GCCoreRTL, RV64GCLinuxCoreRTL
from .inorder import InOrderProc, InOrderRV64GCCoreRTL
from .interface import (
  EXPORTED_SCALAR_SIGNALS,
  REQUIRED_MEM_INTERFACES,
  REQUIRED_SCALAR_PORTS,
  REQUIRED_STREAM_INTERFACES,
  validate_core_interface,
)
from .ooo import OooProc, OooRV64GCCoreRTL
from .registry import (
  CORE_ENTRY_POINT_GROUP,
  DEFAULT_CORE,
  CoreSpec,
  create_core,
  get_core_spec,
  list_cores,
  load_entry_point_cores,
  register_core,
)

__all__ = [
  "CORE_ENTRY_POINT_GROUP",
  "CoreSpec",
  "DEFAULT_CORE",
  "EXPORTED_SCALAR_SIGNALS",
  "FsmProc",
  "FsmRV64GCCoreRTL",
  "InOrderProc",
  "InOrderRV64GCCoreRTL",
  "OooProc",
  "OooRV64GCCoreRTL",
  "REQUIRED_MEM_INTERFACES",
  "REQUIRED_SCALAR_PORTS",
  "REQUIRED_STREAM_INTERFACES",
  "RV64GCLinuxCoreRTL",
  "create_core",
  "get_core_spec",
  "list_cores",
  "load_entry_point_cores",
  "register_core",
  "validate_core_interface",
]
