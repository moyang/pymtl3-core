"""
==========================================================================
interface.py
==========================================================================
Standard Batten-style + Linux-capable hardware interface contract for all
pluggable RV64GC CPU core implementations in `pymtl3-core`.

Every core uses modern PyMTL3 `val`/`rdy` streaming interfaces
(`pymtl3.stdlib.stream.ifcs`) for memory (`imem`, `dmem`) and manager
testing (`mngr2proc`, `proc2mngr`), plus `stats_en`, interrupts, and
commit observability ports so a single core plugs seamlessly into:
  - `ProcTestHarness` & `BaseProcTests` (classic ECE 4750 testing)
  - `LinuxSoCSystem` (shared QEMU `virt`-compatible SoC)
  - All 6 simulation backends (`python`, `cpp_sim`, `cpp_compiled`,
    `rust_sim`, `rust_compiled`, `cpp_standalone`)
  - `pymtl3-core-boot --core <name>` and `pytest -v --core <name>`

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from typing import Tuple

from pymtl3 import Component, InPort, OutPort
from pymtl3.stdlib.stream.ifcs import MasterIfcRTL, RecvIfcRTL, SendIfcRTL

#-------------------------------------------------------------------------
# Required Top-Level Ports & Interfaces
#-------------------------------------------------------------------------

# Required scalar top-level ports: (name, direction_cls, bitwidth)
REQUIRED_SCALAR_PORTS: Tuple[ Tuple[ str, type, int ], ... ] = (
  ( "core_id",          InPort,  64 ),
  ( "reset_pc",         InPort,  64 ),
  ( "mtime",            InPort,  64 ),
  ( "meip",             InPort,   1 ),
  ( "seip",             InPort,   1 ),
  ( "mtip",             InPort,   1 ),
  ( "msip",             InPort,   1 ),
  ( "commit_inst",      OutPort,  1 ),
  ( "commit_pc",        OutPort, 64 ),
  ( "commit_inst_bits", OutPort, 32 ),
  ( "pc_out",           OutPort, 64 ),
  ( "priv_out",         OutPort,  2 ),
  ( "minstret_out",     OutPort, 64 ),
  ( "mcycle_out",       OutPort, 64 ),
  ( "stats_en",         OutPort,  1 ),
  ( "halted",           OutPort,  1 ),
)

# Required val/rdy memory master interfaces (8b opaque, 64b addr/data)
REQUIRED_MEM_INTERFACES: Tuple[ str, ... ] = ( "imem", "dmem" )

# Required val/rdy manager stream interfaces: (name, ifc_cls, bitwidth)
REQUIRED_STREAM_INTERFACES: Tuple[ Tuple[ str, type, int ], ... ] = (
  ( "mngr2proc", RecvIfcRTL, 64 ),
  ( "proc2mngr", SendIfcRTL, 64 ),
)

# Canonical scalar port names interned by `cpp_exporter.py`
EXPORTED_SCALAR_SIGNALS: Tuple[ str, ... ] = (
  "clk",
  "reset",
  "core_id",
  "reset_pc",
  "mtime",
  "meip",
  "seip",
  "mtip",
  "msip",
  "commit_inst",
  "commit_pc",
  "commit_inst_bits",
  "pc_out",
  "priv_out",
  "minstret_out",
  "mcycle_out",
  "stats_en",
  "halted",
)

#-------------------------------------------------------------------------
# validate_core_interface
#-------------------------------------------------------------------------
# Validate that an elaborated PyMTL3 *core* conforms to the standard
# val/rdy Batten + Linux-capable top-level port contract for *xlen*
# (32 or 64).

def validate_core_interface(
  core : Component,
  *,
  xlen : int = 64,
) -> None:
  if xlen not in ( 32, 64 ):
    raise ValueError( f"Unsupported xlen {xlen!r}; expected 32 or 64" )

  errors = []

  for bus_name in REQUIRED_MEM_INTERFACES:
    if not hasattr( core, bus_name ):
      errors.append( f"Missing required memory interface '{bus_name}'" )
      continue
    ifc = getattr( core, bus_name )
    if not isinstance( ifc, MasterIfcRTL ):
      errors.append(
        f"Interface '{bus_name}' must be stream MasterIfcRTL (val/rdy), "
        f"got {type( ifc ).__name__}"
      )
      continue
    req_fields  = getattr( ifc.req.msg._dsl.Type,  "__bitstruct_fields__", {} )
    resp_fields = getattr( ifc.resp.msg._dsl.Type, "__bitstruct_fields__", {} )
    if ( "opaque" not in req_fields ) or (
      getattr( req_fields[ "opaque" ], "nbits", None ) != 8
    ):
      errors.append( f"Interface '{bus_name}.req.msg.opaque' must be 8 bits" )
    if ( "addr" not in req_fields ) or (
      getattr( req_fields[ "addr" ], "nbits", None ) != xlen
    ):
      errors.append(
        f"Interface '{bus_name}.req.msg.addr' must be {xlen} bits"
      )
    if ( "data" not in req_fields ) or (
      getattr( req_fields[ "data" ], "nbits", None ) != xlen
    ):
      errors.append(
        f"Interface '{bus_name}.req.msg.data' must be {xlen} bits"
      )
    if ( "data" not in resp_fields ) or (
      getattr( resp_fields[ "data" ], "nbits", None ) != xlen
    ):
      errors.append(
        f"Interface '{bus_name}.resp.msg.data' must be {xlen} bits"
      )

  for stream_name, ifc_cls, base_w in REQUIRED_STREAM_INTERFACES:
    width = xlen if base_w == 64 else base_w
    if not hasattr( core, stream_name ):
      errors.append(
        f"Missing required stream interface '{stream_name}' "
        f"({ifc_cls.__name__}(Bits{width}))"
      )
      continue
    ifc = getattr( core, stream_name )
    if not isinstance( ifc, ifc_cls ):
      errors.append(
        f"Interface '{stream_name}' must be {ifc_cls.__name__}, "
        f"got {type( ifc ).__name__}"
      )
      continue
    actual_w = getattr( ifc.msg._dsl.Type, "nbits", None )
    if actual_w != width:
      errors.append(
        f"Interface '{stream_name}.msg' must have width {width}, "
        f"got {actual_w}"
      )

  for name, dir_cls, base_w in REQUIRED_SCALAR_PORTS:
    width = xlen if base_w == 64 else base_w
    if not hasattr( core, name ):
      errors.append(
        f"Missing required port '{name}' ({dir_cls.__name__}(Bits{width}))"
      )
      continue
    port = getattr( core, name )
    if not isinstance( port, dir_cls ):
      errors.append(
        f"Port '{name}' must be {dir_cls.__name__}, "
        f"got {type( port ).__name__}"
      )
      continue
    dtype    = port._dsl.Type
    actual_w = getattr( dtype, "nbits", None )
    if actual_w != width:
      errors.append( f"Port '{name}' must have width {width}, got {actual_w}" )

  if errors:
    joined = "\n  - ".join( errors )
    raise TypeError(
      f"Core '{type( core ).__name__}' violates RV{xlen} core interface "
      f"contract:\n  - {joined}"
    )
