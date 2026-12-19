"""
========================================================================
rv64gc_linux/sim/__init__.py
========================================================================
Multi-backend simulation and translation runners for PyMTL3 native
(`DefaultPassGroup`), C++17 (`sim_cpp` & standalone binary), and Rust
(`sim_rust`).

Author : Moyang Wang (moyangwang@gmail.com)
"""

from .cpp_exporter import ExportedCoreResult, build_standalone_cpp_binary, export_core_to_cpp
from .runner import VALID_BACKENDS, SimulationResult, run_simulation

__all__ = [
    "ExportedCoreResult",
    "SimulationResult",
    "VALID_BACKENDS",
    "build_standalone_cpp_binary",
    "export_core_to_cpp",
    "run_simulation",
]
