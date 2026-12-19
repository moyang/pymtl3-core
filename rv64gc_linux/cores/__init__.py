"""
========================================================================
rv64gc_linux/cores/__init__.py
========================================================================
Pluggable RV64GC CPU core implementations, interface contract, and
core registry.

Author : Moyang Wang (moyangwang@gmail.com)
"""

from .fsm import FsmRV64GCCoreRTL, RV64GCLinuxCoreRTL
from .inorder import InOrderRV64GCCoreRTL
from .ooo import OooRV64GCCoreRTL
from .interface import (
    EXPORTED_SCALAR_SIGNALS,
    REQUIRED_MEM_INTERFACES,
    REQUIRED_SCALAR_PORTS,
    validate_core_interface,
)
from .registry import (
    DEFAULT_CORE,
    CoreSpec,
    create_core,
    get_core_spec,
    list_cores,
    register_core,
)

__all__ = [
    "CoreSpec",
    "DEFAULT_CORE",
    "EXPORTED_SCALAR_SIGNALS",
    "FsmRV64GCCoreRTL",
    "InOrderRV64GCCoreRTL",
    "OooRV64GCCoreRTL",
    "REQUIRED_MEM_INTERFACES",
    "REQUIRED_SCALAR_PORTS",
    "RV64GCLinuxCoreRTL",
    "create_core",
    "get_core_spec",
    "list_cores",
    "register_core",
    "validate_core_interface",
]
