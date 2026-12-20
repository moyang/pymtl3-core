"""
==========================================================================
__init__.py
==========================================================================
Pluggable RV64GC CPU core implementations, interface contract, and core
registry.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from .fsm import FsmProc
from .inorder import InOrderProc
from .interface import (
  EXPORTED_SCALAR_SIGNALS,
  REQUIRED_MEM_INTERFACES,
  REQUIRED_SCALAR_PORTS,
  REQUIRED_STREAM_INTERFACES,
  validate_core_interface,
)
from .ooo import OooProc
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
  "InOrderProc",
  "OooProc",
  "REQUIRED_MEM_INTERFACES",
  "REQUIRED_SCALAR_PORTS",
  "REQUIRED_STREAM_INTERFACES",
  "create_core",
  "get_core_spec",
  "list_cores",
  "load_entry_point_cores",
  "register_core",
  "validate_core_interface",
]
