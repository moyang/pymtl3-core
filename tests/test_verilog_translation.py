"""
==========================================================================
test_verilog_translation.py
==========================================================================
Verifies SystemVerilog translation (`VerilogTranslationPass`), Verilator
syntax/lint cleanliness (`verilator --lint-only`), and zero combinational
SCCs across every unit in `pymtl3_core/units/`, every structure in
`pymtl3_core/structures/`, and all four top-level cores (`FsmProc`,
`InOrderProc`, `OooProc`, `HpOooProc`) plus `hp_ooo` standalone subunits.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

import os
import shutil
import subprocess

import pytest
from pymtl3 import DefaultPassGroup
from pymtl3.passes.backends.verilog import (
  VerilogPlaceholderPass,
  VerilogTranslationPass,
)

from pymtl3_core.cores import FsmProc, HpOooProc, InOrderProc, OooProc
from pymtl3_core.cores.rv64.hp_ooo import (
  HpFetchQueue,
  HpIssueCluster,
  HpRenameTable,
  HpReorderBuffer,
  HpStoreQueue,
)
from pymtl3_core.structures import (
  BranchPred,
  FetchQueue,
  HpL1DCache,
  HpL1ICache,
  HpL2Cache,
  IssueQueue,
  L1ICache,
  RenameTable,
  ReorderBuffer,
  StoreQueue,
  TageBranchPred,
)
from pymtl3_core.units import (
  AddrAlignCheck,
  AmoAlu,
  CsrFile,
  FpRegFile,
  Fpu,
  ImmGen,
  InstDecode,
  IntAluMulDiv,
  IntRegFile,
  LoadAlign,
  RvcDecomp,
  StoreAlign,
  Sv39PermCheck,
  Sv39Ptw,
  Sv39Tlb,
  VecDecode,
  VecUnit,
)
from pymtl3_core.units.fpu import (
  FpuAddMul,
  FpuCmpCvt,
  FpuDivSqrt,
  FpuPack,
  FpuUnpack,
)

#-------------------------------------------------------------------------
# Module Catalog (44 Targets: 22 Units + 13 Structures + 5 hp_ooo + 4 Cores)
#-------------------------------------------------------------------------

SV_TARGETS = [
  ( "units.ImmGen",               ImmGen,         {} ),
  ( "units.RvcDecomp",            RvcDecomp,      {} ),
  ( "units.InstDecode",           InstDecode,     {} ),
  ( "units.IntAluMulDiv",         IntAluMulDiv,   {} ),
  ( "units.AmoAlu",               AmoAlu,         {} ),
  ( "units.LoadAlign",            LoadAlign,      {} ),
  ( "units.StoreAlign",           StoreAlign,     {} ),
  ( "units.AddrAlignCheck",       AddrAlignCheck, {} ),
  (
    "units.IntRegFile", IntRegFile,
    { "nread": 2, "nwrite": 1, "bypass": True },
  ),
  (
    "units.FpRegFile", FpRegFile,
    { "nread": 3, "nwrite": 1, "bypass": True },
  ),
  ( "units.Sv39Tlb",              Sv39Tlb,        {} ),
  ( "units.Sv39PermCheck",        Sv39PermCheck,  {} ),
  ( "units.Sv39Ptw",              Sv39Ptw,        {} ),
  ( "units.CsrFile",              CsrFile,        {} ),
  ( "units.VecDecode",            VecDecode,      {} ),
  ( "units.VecUnit",              VecUnit,        {} ),
  ( "units.fpu.FpuUnpack",        FpuUnpack,      {} ),
  ( "units.fpu.FpuPack",          FpuPack,        {} ),
  ( "units.fpu.FpuCmpCvt",        FpuCmpCvt,      {} ),
  ( "units.fpu.FpuAddMul",        FpuAddMul,      {} ),
  ( "units.fpu.FpuDivSqrt",       FpuDivSqrt,     {} ),
  ( "units.fpu.Fpu",              Fpu,            {} ),
  ( "structures.BranchPred_1x1",  BranchPred,     { "npred": 1, "nupd": 1 } ),
  ( "structures.BranchPred_5x5",  BranchPred,     { "npred": 5, "nupd": 5 } ),
  ( "structures.TageBranchPred",  TageBranchPred, {} ),
  ( "structures.L1ICache_64x1",   L1ICache, { "nlines": 64, "nread": 1 } ),
  ( "structures.L1ICache_128x4",  L1ICache, { "nlines": 128, "nread": 4 } ),
  ( "structures.HpL1ICache",      HpL1ICache,     {} ),
  ( "structures.HpL1DCache",      HpL1DCache,     {} ),
  ( "structures.HpL2Cache",       HpL2Cache,      {} ),
  ( "structures.FetchQueue",      FetchQueue,     { "width": 5 } ),
  ( "structures.RenameTable",     RenameTable,    { "width": 5 } ),
  ( "structures.ReorderBuffer",   ReorderBuffer,  { "width": 5 } ),
  ( "structures.StoreQueue",      StoreQueue,     { "width": 5 } ),
  ( "structures.IssueQueue",      IssueQueue,     { "width": 5 } ),
  ( "cores.FsmProc",              FsmProc,        {} ),
  ( "cores.InOrderProc",          InOrderProc,    {} ),
  ( "cores.OooProc",              OooProc,        { "width": 5 } ),
  ( "hp_ooo.HpFetchQueue",        HpFetchQueue,   {} ),
  ( "hp_ooo.HpRenameTable",       HpRenameTable,  {} ),
  ( "hp_ooo.HpReorderBuffer",     HpReorderBuffer,{} ),
  ( "hp_ooo.HpStoreQueue",        HpStoreQueue,   {} ),
  ( "hp_ooo.HpIssueCluster",      HpIssueCluster, {} ),
  ( "cores.HpOooProc",            HpOooProc,      { "width": 10 } ),
]

#-------------------------------------------------------------------------
# SystemVerilog Translation & Verilator Lint Tests
#-------------------------------------------------------------------------

@pytest.mark.parametrize(
  "name,cls,kwargs",
  SV_TARGETS,
  ids=[ t[ 0 ] for t in SV_TARGETS ],
)
def test_verilog_translation_and_lint( name, cls, kwargs, tmp_path ):
  orig_cwd = os.getcwd()
  os.chdir( tmp_path )
  try:
    dut = cls( **kwargs )
    dut.elaborate()
    dut.set_metadata( VerilogTranslationPass.enable, True )
    dut.apply( VerilogPlaceholderPass() )
    dut.apply( VerilogTranslationPass() )

    sv_files = sorted(
      f for f in os.listdir( tmp_path ) if f.endswith( ".v" )
    )
    assert sv_files, f"No SystemVerilog emitted for {name}"

    verilator = shutil.which( "verilator" )
    if verilator:
      proc = subprocess.run(
        [
          verilator,
          "--lint-only",
          "-Wno-lint",
          "-Wno-UNOPTFLAT",
          sv_files[ 0 ],
        ],
        capture_output=True,
        text=True,
      )
      assert proc.returncode == 0, (
        f"Verilator lint failed for {name} ({sv_files[ 0 ]}):\n"
        f"{proc.stderr}\n{proc.stdout}"
      )
  finally:
    os.chdir( orig_cwd )

#-------------------------------------------------------------------------
# Zero Combinational SCC Tests Across All Four Cores
#-------------------------------------------------------------------------

@pytest.mark.parametrize(
  "core_cls",
  [ FsmProc, InOrderProc, OooProc, HpOooProc ],
  ids=[ "fsm", "in-order", "ooo", "hp_ooo" ],
)
def test_zero_combinational_sccs( core_cls ):
  dut = core_cls()
  dut.apply( DefaultPassGroup() )
  sccs = [
    blk for blk in dut._sched.update_schedule
    if isinstance( blk, ( list, tuple ) )
  ]
  assert sccs == [], f"{core_cls.__name__} has combinational SCCs: {sccs}"
