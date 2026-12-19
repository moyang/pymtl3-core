"""
========================================================================
tests/test_core_registry.py
========================================================================
Tests for the pluggable RV64GC CPU core registry and hardware interface
contract validator (`rv64gc_linux.cores`).

Author : Moyang Wang (moyangwang@gmail.com)
"""

import pytest
from pymtl3 import Bits64, Component, InPort

from rv64gc_linux.cores import (
    DEFAULT_CORE,
    CoreSpec,
    create_core,
    get_core_spec,
    list_cores,
    register_core,
    validate_core_interface,
)


def test_registered_cores_conform_to_interface(core_name):
  """Every registered CPU core must elaborate cleanly, pass the interface
  contract validator, and expose its Python source files for caching."""
  spec = get_core_spec(core_name)
  assert spec.name == core_name
  assert spec.microarch
  assert spec.description
  srcs = spec.source_files()
  assert len(srcs) >= 1 and all(p.endswith(".py") for p in srcs)

  dut = create_core(core_name)
  dut.elaborate()
  validate_core_interface(dut)


def test_interface_validator_rejects_incomplete_core():
  """`validate_core_interface` must reject components missing required ports."""
  class IncompleteCore(Component):
    def construct(s):
      s.core_id = InPort(Bits64)

  bad = IncompleteCore()
  bad.elaborate()
  with pytest.raises(TypeError, match="violates RV64GC core interface contract") as exc:
    validate_core_interface(bad)
  msg = str(exc.value)
  assert "mngr2proc" in msg
  assert "proc2mngr" in msg
  assert "stats_en" in msg
  assert "imem" in msg
  assert "dmem" in msg


def test_interface_validator_rejects_legacy_en_rdy_ports():
  """`validate_core_interface` must reject legacy `.en`/`.rdy` ports."""
  from pymtl3 import Bits1, Bits2, Bits32, OutPort
  from pymtl3.stdlib.mem import MemMasterIfcRTL, mk_mem_msg
  from pymtl3.stdlib.stream.ifcs import RecvIfcRTL, SendIfcRTL

  class LegacyEnRdyCore(Component):
    def construct(s):
      req_cls, resp_cls = mk_mem_msg(8, 64, 64)
      s.imem         = MemMasterIfcRTL(req_cls, resp_cls)
      s.dmem         = MemMasterIfcRTL(req_cls, resp_cls)
      s.mngr2proc    = RecvIfcRTL(Bits64)
      s.proc2mngr    = SendIfcRTL(Bits64)
      s.core_id      = InPort(Bits64)
      s.reset_pc     = InPort(Bits64)
      s.mtime        = InPort(Bits64)
      s.meip         = InPort(Bits1)
      s.seip         = InPort(Bits1)
      s.mtip         = InPort(Bits1)
      s.msip         = InPort(Bits1)
      s.commit_inst      = OutPort(Bits1)
      s.commit_pc        = OutPort(Bits64)
      s.commit_inst_bits = OutPort(Bits32)
      s.pc_out           = OutPort(Bits64)
      s.priv_out         = OutPort(Bits2)
      s.mcycle_out       = OutPort(Bits64)
      s.minstret_out     = OutPort(Bits64)
      s.halted           = OutPort(Bits1)
      s.stats_en         = OutPort(Bits1)

  legacy = LegacyEnRdyCore()
  legacy.elaborate()
  with pytest.raises(TypeError, match="must be stream MasterIfcRTL"):
    validate_core_interface(legacy)


def test_registry_lookup_and_duplicate_guard():
  """Verify default core lookup, unknown core error, and duplicate guard."""
  assert DEFAULT_CORE in list_cores()
  assert get_core_spec() == get_core_spec(DEFAULT_CORE)

  with pytest.raises(ValueError, match="Unknown core"):
    get_core_spec("nonexistent_core_xyz")

  existing = get_core_spec(DEFAULT_CORE)
  with pytest.raises(ValueError, match="already registered"):
    register_core(
        CoreSpec(
            name=existing.name,
            core_cls=existing.core_cls,
            microarch="dup",
            description="dup",
        )
    )
