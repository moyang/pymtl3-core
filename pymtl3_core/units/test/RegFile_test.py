"""
==========================================================================
RegFile_test.py
==========================================================================
Co-located unit tests for `IntRegFile` (`x0 == 0`, multi-port bypass,
WAW priority) and `FpRegFile` (`f0` writable, 3-read FMA ports) plus
zero-fallback compilation across scalar and superscalar configs.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import DefaultPassGroup

from pymtl3_core.test_utils import assert_zero_fallback
from pymtl3_core.units.RegFile import FpRegFile, IntRegFile

def test_int_regfile_x0_bypass_and_waw():
  dut = IntRegFile( nregs=32, nread=2, nwrite=2, bypass=True )
  dut.elaborate()
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()

  # Attempt write to x0 -> must remain 0 even with bypass
  dut.wen[ 0 ]   @= 1
  dut.waddr[ 0 ] @= 0
  dut.wdata[ 0 ] @= 0xDEADBEEF
  dut.raddr[ 0 ] @= 0
  dut.sim_eval_combinational()
  assert int( dut.rdata[ 0 ] ) == 0
  dut.sim_tick()

  # Simultaneous WAW to x5 on write ports 0 & 1 -> later port (1) wins
  dut.wen[ 0 ]   @= 1
  dut.waddr[ 0 ] @= 5
  dut.wdata[ 0 ] @= 0x1111
  dut.wen[ 1 ]   @= 1
  dut.waddr[ 1 ] @= 5
  dut.wdata[ 1 ] @= 0x2222
  dut.raddr[ 0 ] @= 5
  dut.sim_eval_combinational()
  assert int( dut.rdata[ 0 ] ) == 0x2222
  dut.sim_tick()

  dut.wen[ 0 ]   @= 0
  dut.wen[ 1 ]   @= 0
  dut.raddr[ 1 ] @= 5
  dut.sim_eval_combinational()
  assert int( dut.rdata[ 1 ] ) == 0x2222

def test_fp_regfile_f0_writable_and_3read():
  dut = FpRegFile( nregs=32, nread=3, nwrite=1, bypass=True )
  dut.elaborate()
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()

  dut.wen[ 0 ]   @= 1
  dut.waddr[ 0 ] @= 0
  dut.wdata[ 0 ] @= 0x3FF0000000000000
  dut.raddr[ 0 ] @= 0
  dut.sim_eval_combinational()
  assert int( dut.rdata[ 0 ] ) == 0x3FF0000000000000
  dut.sim_tick()

  dut.wen[ 0 ]   @= 0
  dut.raddr[ 2 ] @= 0
  dut.sim_eval_combinational()
  assert int( dut.rdata[ 2 ] ) == 0x3FF0000000000000

def test_zero_fallback_compilation():
  assert_zero_fallback(
    IntRegFile, nregs=32, nread=2, nwrite=1, bypass=True,
  )
  assert_zero_fallback(
    IntRegFile, nregs=32, nread=10, nwrite=5, bypass=False,
  )
  assert_zero_fallback(
    FpRegFile, nregs=32, nread=3, nwrite=1, bypass=True,
  )
