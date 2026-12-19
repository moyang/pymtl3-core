"""
========================================================================
rv64gc_linux/cores/registry.py
========================================================================
Pluggable registry of RV64GC CPU core implementations.

To add a new CPU core (for example, a 5-stage in-order pipeline or an
out-of-order superscalar processor):
  1. Implement the core in `rv64gc_linux/cores/<name>/` conforming to
     `rv64gc_linux.cores.interface`.
  2. Register a `CoreSpec` entry below via `register_core(...)`.
  3. Run `pytest -v --core <name>` and
     `python scripts/boot_linux.py --core <name> ...`.

Author : Moyang Wang (moyangwang@gmail.com)
"""

import inspect
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Type

from pymtl3 import Component

from .fsm import FsmRV64GCCoreRTL
from .inorder import InOrderRV64GCCoreRTL
from .ooo import OooRV64GCCoreRTL


@dataclass(frozen=True)
class CoreSpec:
  """Descriptor for a registered RV64GC CPU core implementation."""

  name: str
  core_cls: Type[Component]
  microarch: str
  description: str
  extra_source_files: Tuple[str, ...] = ()

  def source_files(self) -> List[str]:
    """Return sorted absolute paths of all Python files in this core's
    implementation package (used for standalone C++17 build caching)."""
    cls_file = os.path.abspath(inspect.getfile(self.core_cls))
    pkg_dir = os.path.dirname(cls_file)
    found: List[str] = []
    for root, _dirs, files in os.walk(pkg_dir):
      for fname in sorted(files):
        if fname.endswith(".py"):
          found.append(os.path.join(root, fname))
    for extra in self.extra_source_files:
      ap = os.path.abspath(extra)
      if ap not in found:
        found.append(ap)
    return sorted(set(found))


DEFAULT_CORE = "fsm"

_REGISTRY: Dict[str, CoreSpec] = {}


def register_core(spec: CoreSpec, *, replace: bool = False) -> CoreSpec:
  """Register a RV64GC CPU core implementation in the global registry."""
  if not spec.name or not spec.name.replace("_", "").replace("-", "").isalnum():
    raise ValueError(
        f"Invalid core name {spec.name!r}: use lowercase letters, digits, '_' or '-'"
    )
  if spec.name in _REGISTRY and not replace:
    raise ValueError(f"Core {spec.name!r} is already registered")
  _REGISTRY[spec.name] = spec
  return spec


def list_cores() -> Tuple[str, ...]:
  """Return all registered CPU core names in registration order."""
  return tuple(_REGISTRY.keys())


def get_core_spec(name: Optional[str] = None) -> CoreSpec:
  """Look up a registered `CoreSpec` by *name* (defaults to `DEFAULT_CORE`)."""
  key = DEFAULT_CORE if name is None else name
  if key not in _REGISTRY:
    avail = ", ".join(list_cores())
    raise ValueError(f"Unknown core {key!r}; registered cores: {avail}")
  return _REGISTRY[key]


def create_core(
    name: Optional[str] = None,
    *,
    default_reset_pc: int = 0x00001000,
    **kwargs,
) -> Component:
  """Instantiate a registered RV64GC CPU core by *name*."""
  spec = get_core_spec(name)
  return spec.core_cls(default_reset_pc=default_reset_pc, **kwargs)


# ------------------------------------------------------------------------
# Built-in Core Registrations
# ------------------------------------------------------------------------
register_core(
    CoreSpec(
        name="fsm",
        core_cls=FsmRV64GCCoreRTL,
        microarch="non-pipelined multi-cycle in-order FSM",
        description=(
            "Reference single-issue, non-pipelined 16-state in-order FSM "
            "RV64GC + Privileged v1.12 + Sv39 core (14 native RTL blocks)."
        ),
    )
)

register_core(
    CoreSpec(
        name="in-order",
        core_cls=InOrderRV64GCCoreRTL,
        microarch="5-stage single-issue in-order pipeline",
        description=(
            "5-stage pipelined single-issue in-order RV64GC + Privileged v1.12 "
            "+ Sv39 core with full EX/MEM/WB bypass, 64-entry BTB/GShare BHT + "
            "8-entry RAS, 512 B L1 I-cache, and split ITLB/DTLB (inspired by "
            "UC Berkeley Rocket)."
        ),
    )
)

register_core(
    CoreSpec(
        name="ooo",
        core_cls=OooRV64GCCoreRTL,
        microarch="5-wide configurable superscalar out-of-order",
        description=(
            "Configurable W-wide (default W=5) superscalar out-of-order RV64GC "
            "+ Privileged v1.12 + Sv39 core with 32-entry ROB, Int/FP register "
            "renaming, 16-entry age-ordered IQ, W parallel ALU pipes, 8-entry "
            "SQ with store-to-load forwarding, 1 KiB multi-line I-cache, BTB/"
            "GShare/RAS, and split ITLB/DTLB (inspired by UC Berkeley BOOM)."
        ),
    )
)
