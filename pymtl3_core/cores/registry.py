"""
==========================================================================
registry.py
==========================================================================
Pluggable registry of RV64GC CPU core implementations with optional
`importlib.metadata` entry-point plugin discovery.

To add a new CPU core:
  1. Implement the core conforming to `pymtl3_core.cores.interface`.
  2. Register a `CoreSpec` via `register_core(...)`, OR expose a
     `CoreSpec` (or callable returning one) under the Python package
     entry-point group `pymtl3_core.cores` in your `pyproject.toml`.
  3. Run `pytest -v --core <name>` or `pymtl3-core-boot --core <name>`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from dataclasses import dataclass
from importlib import metadata
import inspect
import os
from typing import Dict, List, Optional, Tuple, Type

from pymtl3 import Component

from .rv64 import FsmProc, HpOooProc, InOrderProc, OooProc

CORE_ENTRY_POINT_GROUP = "pymtl3_core.cores"
DEFAULT_CORE           = "fsm"

RV64GC_EXTENSIONS: Tuple[ str, ... ] = (
  "I", "M", "A", "F", "D", "C", "Zicsr", "Zifencei",
)
RV64GCV_EXTENSIONS: Tuple[ str, ... ] = (
  "I", "M", "A", "F", "D", "C", "V", "Zicsr", "Zifencei",
)

_REGISTRY: Dict[ str, "CoreSpec" ] = {}
_ENTRY_POINTS_LOADED               = False

#-------------------------------------------------------------------------
# CoreSpec
#-------------------------------------------------------------------------
# Descriptor for a registered RISC-V CPU core implementation.

@dataclass( frozen=True )
class CoreSpec:

  name               : str
  core_cls           : Type[ Component ]
  microarch          : str
  description        : str
  xlen               : int               = 64
  isa                : str               = "rv64gc"
  extensions         : Tuple[ str, ... ] = RV64GC_EXTENSIONS
  has_mmu            : bool              = True
  extra_source_files : Tuple[ str, ... ] = ()

  #-----------------------------------------------------------------------
  # source_files
  #-----------------------------------------------------------------------
  # Return sorted absolute paths of all Python files in this core's
  # implementation package (used for standalone C++17 build caching).

  def source_files( s ) -> List[ str ]:
    cls_file = os.path.abspath( inspect.getfile( s.core_cls ) )
    pkg_dir  = os.path.dirname( cls_file )
    found: List[ str ] = []
    for root, _dirs, files in os.walk( pkg_dir ):
      for fname in sorted( files ):
        if fname.endswith( ".py" ):
          found.append( os.path.join( root, fname ) )
    for extra in s.extra_source_files:
      ap = os.path.abspath( extra )
      if ap not in found:
        found.append( ap )
    return sorted( set( found ) )

#-------------------------------------------------------------------------
# register_core
#-------------------------------------------------------------------------
# Register an RV64GC CPU core implementation in the global registry.

def register_core( spec: CoreSpec, *, replace: bool = False ) -> CoreSpec:
  cleaned = spec.name.replace( "_", "" ).replace( "-", "" )
  if not spec.name or not cleaned.isalnum():
    raise ValueError(
      f"Invalid core name {spec.name!r}: "
      "use lowercase letters, digits, '_' or '-'"
    )
  if spec.name in _REGISTRY and not replace:
    raise ValueError( f"Core {spec.name!r} is already registered" )
  _REGISTRY[ spec.name ] = spec
  return spec

#-------------------------------------------------------------------------
# load_entry_point_cores
#-------------------------------------------------------------------------
# Discover and register external CPU IP packages advertising entry points
# under `CORE_ENTRY_POINT_GROUP`.

def load_entry_point_cores( *, force: bool = False ) -> Tuple[ str, ... ]:
  global _ENTRY_POINTS_LOADED
  if _ENTRY_POINTS_LOADED and not force:
    return ()

  eps = metadata.entry_points()
  if hasattr( eps, "select" ):
    group_eps = eps.select( group=CORE_ENTRY_POINT_GROUP )
  else:
    group_eps = eps.get( CORE_ENTRY_POINT_GROUP, () )

  loaded: List[ str ] = []
  for ep in group_eps:
    obj  = ep.load()
    spec = obj() if callable( obj ) else obj
    if not isinstance( spec, CoreSpec ):
      raise TypeError(
        f"Entry point {ep.name!r} in group {CORE_ENTRY_POINT_GROUP!r} "
        f"must resolve to a CoreSpec, got {type( spec ).__name__}"
      )
    if spec.name not in _REGISTRY:
      register_core( spec )
      loaded.append( spec.name )

  _ENTRY_POINTS_LOADED = True
  return tuple( loaded )

#-------------------------------------------------------------------------
# list_cores
#-------------------------------------------------------------------------
# Return registered CPU core names in registration order, optionally
# filtered by XLEN (e.g., 32 or 64) and/or ISA string (e.g., "rv64gc").

def list_cores(
  *,
  xlen : Optional[ int ] = None,
  isa  : Optional[ str ] = None,
) -> Tuple[ str, ... ]:
  load_entry_point_cores()
  out: List[ str ] = []
  for name, spec in _REGISTRY.items():
    if xlen is not None and spec.xlen != xlen:
      continue
    if isa is not None and spec.isa != isa:
      continue
    out.append( name )
  return tuple( out )

#-------------------------------------------------------------------------
# get_core_spec
#-------------------------------------------------------------------------
# Look up a registered `CoreSpec` by name (defaults to `DEFAULT_CORE`).

def get_core_spec( name: Optional[ str ] = None ) -> CoreSpec:
  load_entry_point_cores()
  key = DEFAULT_CORE if name is None else name
  if key not in _REGISTRY:
    avail = ", ".join( list_cores() )
    raise ValueError( f"Unknown core {key!r}; registered cores: {avail}" )
  return _REGISTRY[ key ]

#-------------------------------------------------------------------------
# create_core
#-------------------------------------------------------------------------
# Instantiate a registered RV64GC CPU core by name.

def create_core(
  name             : Optional[ str ] = None,
  *,
  default_reset_pc : int             = 0x00001000,
  **kwargs,
) -> Component:
  spec = get_core_spec( name )
  return spec.core_cls( default_reset_pc=default_reset_pc, **kwargs )

#-------------------------------------------------------------------------
# Built-in Core Registrations
#-------------------------------------------------------------------------

register_core(
  CoreSpec(
    name        = "fsm",
    core_cls    = FsmProc,
    microarch   = "non-pipelined multi-cycle in-order FSM",
    description = (
      "Reference single-issue, non-pipelined multi-cycle FSM RV64GC + "
      "Privileged v1.12 + Sv39 core (Batten-style FsmProcCtrl / "
      "FsmProcDpath composed from shared pymtl3_core.units)."
    ),
  )
)

register_core(
  CoreSpec(
    name        = "in-order",
    core_cls    = InOrderProc,
    microarch   = "5-stage single-issue in-order pipeline",
    description = (
      "5-stage pipelined single-issue in-order RV64GC + Privileged v1.12 "
      "+ Sv39 core with full EX/MEM/WB bypass, 64-entry BTB/GShare BHT + "
      "8-entry RAS, 512 B L1 I-cache, and split ITLB/DTLB (inspired by "
      "UC Berkeley Rocket)."
    ),
  )
)

register_core(
  CoreSpec(
    name        = "ooo",
    core_cls    = OooProc,
    microarch   = "5-wide configurable superscalar out-of-order",
    description = (
      "Configurable W-wide (default W=5) superscalar out-of-order RV64GC "
      "+ Privileged v1.12 + Sv39 core with 32-entry ROB, Int/FP register "
      "renaming, 16-entry age-ordered IQ, W parallel ALU pipes, 8-entry "
      "SQ with store-to-load forwarding, 1 KiB multi-line I-cache, BTB/"
      "GShare/RAS, and split ITLB/DTLB (inspired by UC Berkeley BOOM)."
    ),
  )
)

register_core(
  CoreSpec(
    name        = "hp_ooo",
    core_cls    = HpOooProc,
    microarch   = "10-wide supercore out-of-order RV64GCV (512-ROB, 512b RVV)",
    description = (
      "Apple M6 / ARM Neoverse V4-class 10-wide superscalar out-of-order "
      "RV64GCV + Privileged v1.12 + Sv39 supercore with 512-entry ROB, "
      "16-slot hardware branch checkpoint RAT, 112-entry distributed "
      "scheduler (4x16 IntIQ + 32 MemIQ + 16 FpIQ, 12-wide scalar issue), "
      "8 ALU + 2 FPU + 192 KiB 6-way L1I (64 B/cycle) + 128 KiB 8-way 2R "
      "L1D + 1.5 MiB 12-way Private Unified L2 + 32-entry 2-port SQ, "
      "4-table geometric TAGE (24b GHR) + Loop Predictor + 128-entry "
      "2-way BTB + 32-entry iBTB + 16-entry RAS, and 512-bit RVV 1.0 "
      "(Zve64d, VLEN=512, 8x FPU SIMD lanes)."
    ),
    isa         = "rv64gcv",
    extensions  = RV64GCV_EXTENSIONS,
  )
)
