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
  with pytest.raises(TypeError, match="violates RV64GC core interface contract"):
    validate_core_interface(bad)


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
