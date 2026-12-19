"""
==========================================================================
MemAlign_test.py
==========================================================================
Co-located unit tests for `LoadAlign`, `StoreAlign`, and `AddrAlignCheck`
covering signed/unsigned subword loads, NaN-boxed `FLW`, store masking,
alignment checks, and zero-fallback compilation.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import DefaultPassGroup

from pymtl3_core.test_utils import assert_zero_fallback
from pymtl3_core.units.MemAlign import AddrAlignCheck, LoadAlign, StoreAlign

def test_load_align():
  dut = LoadAlign()
  dut.elaborate()
  dut.apply( DefaultPassGroup() )

  def ev( raw, sz, uns, fp=0 ):
    dut.raw_data @= raw
    dut.size     @= sz
    dut.is_uns   @= uns
    dut.is_fp    @= fp
    dut.sim_eval_combinational()
    return int( dut.out )

  assert ev( 0x80,       1, 0 )    == 0xFFFFFFFFFFFFFF80
  assert ev( 0x80,       1, 1 )    == 0x0000000000000080
  assert ev( 0x8001,     2, 0 )    == 0xFFFFFFFFFFFF8001
  assert ev( 0x8001,     2, 1 )    == 0x0000000000008001
  assert ev( 0x80000005, 4, 0 )    == 0xFFFFFFFF80000005
  assert ev( 0x80000005, 4, 1 )    == 0x0000000080000005
  assert ev( 0x12345678, 4, 0, 1 ) == 0xFFFFFFFF12345678
  assert ev( 0x0123456789ABCDEF, 8, 0, 1 ) == 0x0123456789ABCDEF

def test_store_and_addr_align():
  st = StoreAlign()
  st.elaborate()
  st.apply( DefaultPassGroup() )

  st.wdata @= 0xDEADBEEFCAFEBABE
  st.size  @= 2
  st.sim_eval_combinational()
  assert int( st.out ) == 0xBABE and int( st.mem_len ) == 2

  st.size @= 8
  st.sim_eval_combinational()
  assert int( st.out ) == 0xDEADBEEFCAFEBABE and int( st.mem_len ) == 0

  chk = AddrAlignCheck()
  chk.elaborate()
  chk.apply( DefaultPassGroup() )

  for addr, sz, mis, mlen in [
    ( 0x1001, 1, 0, 1 ),
    ( 0x1001, 2, 1, 2 ),
    ( 0x1002, 2, 0, 2 ),
    ( 0x1002, 4, 1, 4 ),
    ( 0x1004, 4, 0, 4 ),
    ( 0x1004, 8, 1, 0 ),
    ( 0x1008, 8, 0, 0 ),
  ]:
    chk.addr @= addr
    chk.size @= sz
    chk.sim_eval_combinational()
    assert int( chk.misaligned ) == mis
    assert int( chk.mem_len )    == mlen

def test_zero_fallback_compilation():
  assert_zero_fallback( LoadAlign )
  assert_zero_fallback( StoreAlign )
  assert_zero_fallback( AddrAlignCheck )
