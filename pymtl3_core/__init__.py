"""
==========================================================================
__init__.py
==========================================================================
PyMTL3 CPU IP library: pluggable RISC-V RV64GC processor cores, reusable
hardware units/structures, QEMU virt-compatible SoC peripherals, and
multi-backend simulation/translation infrastructure.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from .cores import (
  CORE_ENTRY_POINT_GROUP,
  DEFAULT_CORE,
  CoreSpec,
  FsmProc,
  HpOooProc,
  InOrderProc,
  OooProc,
  create_core,
  get_core_spec,
  list_cores,
  load_entry_point_cores,
  register_core,
  validate_core_interface,
)

__version__ = "0.1.0"

__all__ = [
  "CORE_ENTRY_POINT_GROUP",
  "CoreSpec",
  "DEFAULT_CORE",
  "FsmProc",
  "HpOooProc",
  "InOrderProc",
  "OooProc",
  "__version__",
  "create_core",
  "get_core_spec",
  "list_cores",
  "load_entry_point_cores",
  "register_core",
  "validate_core_interface",
]
