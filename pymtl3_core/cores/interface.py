"""
========================================================================
rv64gc_linux/cores/interface.py
========================================================================
Standard hardware interface contract for all pluggable RV64GC CPU core
implementations in `pymtl3-core`.

Any new CPU core (e.g., 5-stage in-order pipeline, superscalar
out-of-order core) that exposes these top-level ports automatically
plugs into:
  - `LinuxSoCSystem` (shared QEMU `virt`-compatible SoC)
  - All 6 simulation backends (`python`, `cpp_sim`, `cpp_compiled`,
    `rust_sim`, `rust_compiled`, `cpp_standalone`)
  - `scripts/boot_linux.py --core <name>`
  - The full privileged/Sv39/atomics/interrupts/multi-backend/Linux
    verification test suite (`pytest --core <name>`)

Author : Moyang Wang (moyangwang@gmail.com)
"""

from typing import Tuple

from pymtl3 import Bits1, Bits2, Bits32, Bits64, Component, InPort, OutPort
from pymtl3.stdlib.mem import MemMasterIfcRTL

# Required scalar top-level ports: (name, direction_cls, bitwidth)
REQUIRED_SCALAR_PORTS: Tuple[Tuple[str, type, int], ...] = (
    ("core_id",          InPort,  64),
    ("reset_pc",         InPort,  64),
    ("mtime",            InPort,  64),
    ("meip",             InPort,  1),
    ("seip",             InPort,  1),
    ("mtip",             InPort,  1),
    ("msip",             InPort,  1),
    ("commit_inst",      OutPort, 1),
    ("commit_pc",        OutPort, 64),
    ("commit_inst_bits", OutPort, 32),
    ("pc_out",           OutPort, 64),
    ("priv_out",         OutPort, 2),
    ("minstret_out",     OutPort, 64),
    ("mcycle_out",       OutPort, 64),
    ("halted",           OutPort, 1),
)

# Required memory master interfaces: 8-bit opaque, 64-bit address, 64-bit data
REQUIRED_MEM_INTERFACES: Tuple[str, ...] = ("imem", "dmem")

# Canonical port names interned by `cpp_exporter.py` for standalone C++17 SoC
EXPORTED_SCALAR_SIGNALS: Tuple[str, ...] = (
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
    "halted",
)


def validate_core_interface(core: Component) -> None:
  """Validate that an elaborated PyMTL3 *core* conforms to the RV64GC
  top-level hardware interface contract.

  Raises `TypeError` with a descriptive diagnostic if any required port
  or memory interface is missing or has an unexpected direction/width.
  """
  errors = []

  for bus_name in REQUIRED_MEM_INTERFACES:
    if not hasattr(core, bus_name):
      errors.append(f"Missing required memory interface '{bus_name}'")
      continue
    ifc = getattr(core, bus_name)
    if not isinstance(ifc, MemMasterIfcRTL):
      errors.append(
          f"Interface '{bus_name}' must be MemMasterIfcRTL, got {type(ifc).__name__}"
      )
      continue
    # Verify 8-bit opaque, 64-bit address, and 64-bit data message widths
    req_fields = getattr(ifc.req.msg._dsl.Type, "__bitstruct_fields__", {})
    resp_fields = getattr(ifc.resp.msg._dsl.Type, "__bitstruct_fields__", {})
    if "opaque" not in req_fields or getattr(req_fields["opaque"], "nbits", None) != 8:
      errors.append(f"Interface '{bus_name}.req.msg.opaque' must be 8 bits")
    if "addr" not in req_fields or getattr(req_fields["addr"], "nbits", None) != 64:
      errors.append(f"Interface '{bus_name}.req.msg.addr' must be 64 bits")
    if "data" not in req_fields or getattr(req_fields["data"], "nbits", None) != 64:
      errors.append(f"Interface '{bus_name}.req.msg.data' must be 64 bits")
    if "data" not in resp_fields or getattr(resp_fields["data"], "nbits", None) != 64:
      errors.append(f"Interface '{bus_name}.resp.msg.data' must be 64 bits")

  for name, dir_cls, width in REQUIRED_SCALAR_PORTS:
    if not hasattr(core, name):
      errors.append(f"Missing required port '{name}' ({dir_cls.__name__}(Bits{width}))")
      continue
    port = getattr(core, name)
    if not isinstance(port, dir_cls):
      errors.append(
          f"Port '{name}' must be {dir_cls.__name__}, got {type(port).__name__}"
      )
      continue
    dtype = port._dsl.Type
    actual_w = getattr(dtype, "nbits", None)
    if actual_w != width:
      errors.append(f"Port '{name}' must have width {width}, got {actual_w}")

  if errors:
    joined = "\n  - ".join(errors)
    raise TypeError(
        f"Core '{type(core).__name__}' violates RV64GC core interface contract:\n"
        f"  - {joined}"
    )
