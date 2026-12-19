"""
==========================================================================
test_packaging_and_compat.py
==========================================================================
Tests verifying the Phase 0 `pymtl3_core` package layout, no-RTL-suffix
canonical exports, `rv64gc_linux` compatibility shim, entry-point plugin
discovery, packaged C++ SoC data, `cmdline_opts` integration, and a
self-contained `rust_compiled` smoke test across all three cores.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

import os
import struct
import subprocess
import sys

import pytest
from pymtl3 import Bits1, Component

import pymtl3_core
import pymtl3_core.cores as pkg_cores
import pymtl3_core.isa as pkg_isa
import pymtl3_core.sim as pkg_sim
import pymtl3_core.soc as pkg_soc
import pymtl3_core.structures as pkg_structures
import pymtl3_core.test_utils as pkg_test_utils
import pymtl3_core.units as pkg_units
import rv64gc_linux
import rv64gc_linux.cores as legacy_cores
import rv64gc_linux.rtl.defs as legacy_defs
import rv64gc_linux.sim as legacy_sim
import rv64gc_linux.soc as legacy_soc

#-------------------------------------------------------------------------
# Helper: Self-contained RV64I loop binary (no external linker needed)
#-------------------------------------------------------------------------

def _encode_rv64i_smoke_blob( num_iters: int = 200 ) -> bytes:
  def addi( rd, rs1, imm ):
    return (
      ( ( imm & 0xfff ) << 20 ) | ( rs1 << 15 ) | ( rd << 7 ) | 0x13
    )

  def add( rd, rs1, rs2 ):
    return ( rs2 << 20 ) | ( rs1 << 15 ) | ( rd << 7 ) | 0x33

  def bne( rs1, rs2, off ):
    b12   = ( off >> 12 ) & 1
    b11   = ( off >> 11 ) & 1
    b10_5 = ( off >>  5 ) & 0x3f
    b4_1  = ( off >>  1 ) & 0xf
    return (
      ( b12 << 31 ) | ( b10_5 << 25 ) | ( rs2 << 20 ) |
      ( rs1 << 15 ) | ( 1 << 12 ) | ( b4_1 << 8 ) | ( b11 << 7 ) | 0x63
    )

  def lui( rd, imm20 ):
    return ( ( imm20 & 0xfffff ) << 12 ) | ( rd << 7 ) | 0x37

  def sb( rs1, rs2, off ):
    return (
      ( ( ( off >> 5 ) & 0x7f ) << 25 ) | ( rs2 << 20 ) |
      ( rs1 << 15 ) | ( ( off & 0x1f ) << 7 ) | 0x23
    )

  def sw( rs1, rs2, off ):
    return (
      ( ( ( off >> 5 ) & 0x7f ) << 25 ) | ( rs2 << 20 ) |
      ( rs1 << 15 ) | ( 2 << 12 ) | ( ( off & 0x1f ) << 7 ) | 0x23
    )

  def jal( rd, off ):
    b20    = ( off >> 20 ) & 1
    b19_12 = ( off >> 12 ) & 0xff
    b11    = ( off >> 11 ) & 1
    b10_1  = ( off >>  1 ) & 0x3ff
    return (
      ( b20 << 31 ) | ( b10_1 << 21 ) | ( b11 << 20 ) |
      ( b19_12 << 12 ) | ( rd << 7 ) | 0x6f
    )

  insns = [
    addi( 5, 0, 0 ),               # t0 (i)   = 0
    addi( 6, 0, num_iters ),       # t1 (n)   = num_iters
    addi( 7, 0, 0 ),               # t2 (sum) = 0
    add ( 7, 7, 5 ),               # sum += i
    addi( 5, 5, 1 ),               # i += 1
    bne ( 5, 6, -8 ),              # loop while i != n
    lui ( 28, 0x10000 ),           # UART base 0x1000_0000
    addi( 29, 0, ord( "O" ) ),
    sb  ( 28, 29, 0 ),
    addi( 29, 0, ord( "K" ) ),
    sb  ( 28, 29, 0 ),
    addi( 29, 0, ord( "\n" ) ),
    sb  ( 28, 29, 0 ),
    lui ( 30, 0x100 ),             # SYSCON base 0x0010_0000
    lui ( 31, 0x5 ),               # 0x5000
    addi( 31, 31, 0x555 ),         # 0x5555 (SYSCON_PASS)
    sw  ( 30, 31, 0 ),
    jal ( 0, 0 ),
  ]
  return b"".join( struct.pack( "<I", w ) for w in insns )

#-------------------------------------------------------------------------
# test_canonical_package_exports
#-------------------------------------------------------------------------

def test_canonical_package_exports():
  assert pymtl3_core.__version__ == "0.1.0"
  assert pymtl3_core.FsmProc     is pkg_cores.FsmProc
  assert pymtl3_core.InOrderProc is pkg_cores.InOrderProc
  assert pymtl3_core.OooProc     is pkg_cores.OooProc

  assert hasattr( pkg_units, "IntAluMulDiv" )
  assert hasattr( pkg_units, "Fpu" )
  assert hasattr( pkg_units, "RvcDecomp" )
  assert hasattr( pkg_units, "Sv39Tlb" )
  assert hasattr( pkg_isa,   "OP_OP" )
  assert hasattr( pkg_structures, "__all__" )
  assert hasattr( pkg_test_utils, "__all__" )

#-------------------------------------------------------------------------
# test_rv64gc_linux_compat_shim
#-------------------------------------------------------------------------

def test_rv64gc_linux_compat_shim():
  assert rv64gc_linux.__version__            == pymtl3_core.__version__
  assert legacy_cores.FsmRV64GCCoreRTL       is pkg_cores.FsmProc
  assert legacy_cores.InOrderRV64GCCoreRTL   is pkg_cores.InOrderProc
  assert legacy_cores.OooRV64GCCoreRTL       is pkg_cores.OooProc
  assert legacy_cores.list_cores()           == pkg_cores.list_cores()
  assert legacy_defs.MISA_RV64GC_SU          == pkg_isa.MISA_RV64GC_SU
  assert legacy_soc.LinuxSoCSystem           is pkg_soc.LinuxSoCSystem
  assert legacy_sim.run_simulation           is pkg_sim.run_simulation

#-------------------------------------------------------------------------
# test_packaged_cpp_soc_asset
#-------------------------------------------------------------------------

def test_packaged_cpp_soc_asset():
  sim_dir  = os.path.dirname( os.path.abspath( pkg_sim.__file__ ) )
  soc_main = os.path.join( sim_dir, "cpp_soc", "soc_main.cc" )
  assert os.path.isfile( soc_main )

#-------------------------------------------------------------------------
# test_entry_point_plugin_discovery
#-------------------------------------------------------------------------

def test_entry_point_plugin_discovery( monkeypatch ):
  from pymtl3_core.cores import registry as reg

  class DummyPluginCore( Component ):
    def construct( s, default_reset_pc=0x1000 ):
      s.dummy = Bits1(0)

  plugin_spec = reg.CoreSpec(
    name        = "dummy-ep-plugin",
    core_cls    = DummyPluginCore,
    microarch   = "dummy test plugin",
    description = "Synthetic plugin core for entry_points discovery test",
  )

  class FakeEntryPoint:
    name = "dummy-ep-plugin"
    def load( s ):
      return lambda: plugin_spec

  class FakeEntryPoints:
    def select( s, *, group ):
      if group == reg.CORE_ENTRY_POINT_GROUP:
        return [ FakeEntryPoint() ]
      return []

  monkeypatch.setattr(
    reg.metadata, "entry_points", lambda: FakeEntryPoints()
  )
  monkeypatch.setattr( reg, "_ENTRY_POINTS_LOADED", False )

  try:
    loaded = reg.load_entry_point_cores( force=True )
    assert loaded == ( "dummy-ep-plugin", )
    assert "dummy-ep-plugin" in reg.list_cores()
    assert reg.get_core_spec( "dummy-ep-plugin" ) is plugin_spec
  finally:
    reg._REGISTRY.pop( "dummy-ep-plugin", None )
    reg._ENTRY_POINTS_LOADED = True

#-------------------------------------------------------------------------
# test_cmdline_opts_fixture_with_core_param
#-------------------------------------------------------------------------

def test_cmdline_opts_fixture_with_core_param( core_name, cmdline_opts ):
  assert isinstance( cmdline_opts, dict )
  assert core_name in pkg_cores.list_cores()

#-------------------------------------------------------------------------
# test_cli_list_cores
#-------------------------------------------------------------------------

def test_cli_list_cores():
  proc = subprocess.run(
    [ sys.executable, "-m", "pymtl3_core.cli.boot_linux", "--list-cores" ],
    capture_output=True,
    text=True,
    check=True,
  )
  assert "fsm" in proc.stdout
  assert "in-order" in proc.stdout
  assert "ooo" in proc.stdout

#-------------------------------------------------------------------------
# test_rust_compiled_smoke_all_cores
#-------------------------------------------------------------------------

def test_rust_compiled_smoke_all_cores( core_name ):
  blob = _encode_rv64i_smoke_blob( num_iters=200 )
  res  = pkg_sim.run_simulation(
    backend    = "rust_compiled",
    core       = core_name,
    bios_bytes = blob,
    dram_size  = 1024 * 1024,
    max_cycles = 20_000,
    quiet      = True,
  )
  assert res.poweroff
  assert res.exit_code == 0
  assert res.uart_output == "OK\n"
  # 3 BootROM insts + 3 init + 200*3 loop + 11 UART/SYSCON + 1 trailing
  assert res.instret == 618
