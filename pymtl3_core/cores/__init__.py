"""
==========================================================================
__init__.py
==========================================================================
Pluggable RISC-V CPU core implementations (grouped by XLEN under
`cores/rv64/`, etc.), hardware interface contract, and core registry.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 20, 2026
"""

from . import rv64
from .interface import (
  EXPORTED_SCALAR_SIGNALS,
  REQUIRED_MEM_INTERFACES,
  REQUIRED_SCALAR_PORTS,
  REQUIRED_STREAM_INTERFACES,
  validate_core_interface,
)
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
from .rv64 import FsmProc, HpOooProc, InOrderProc, OooProc

__all__ = [
  "CORE_ENTRY_POINT_GROUP",
  "CoreSpec",
  "DEFAULT_CORE",
  "EXPORTED_SCALAR_SIGNALS",
  "FsmProc",
  "HpOooProc",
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
  "rv64",
  "validate_core_interface",
]
