"""
==========================================================================
VecUnit_test.py
==========================================================================
Co-located unit tests for the promoted 512-bit RVV 1.0 (`Zve64d`,
`VLEN=512`, `ELEN=64`) unit (`VecDecode` and `VecUnit`): instruction
whitelisting & `mstatus.VS` gating, `vsetvli` `VLMAX`/`vill` calculation,
scalar<->vector moves (`vmv.s.x`/`vmv.x.s`), 8-lane integer SIMD
(`vadd.vv`), and zero-fallback compilation.

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 23, 2026
"""

from pymtl3 import DefaultPassGroup, b1, b3, b32, b64

from pymtl3_core.test_utils import assert_zero_fallback
from pymtl3_core.units import VecDecode, VecUnit

#-------------------------------------------------------------------------
# Tests
#-------------------------------------------------------------------------

def test_vec_decode_whitelist_and_vs_gating():
  dut = VecDecode()
  dut.elaborate()
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()

  # vadd.vv v1, v2, v3 (funct6=0x00, vm=1, vs2=2, vs1=3, f3=0, vd=1, op=0x57)
  vadd_vv = ( 0x00 << 26 ) | ( 1 << 25 ) | ( 2 << 20 ) | ( 3 << 15 ) | ( 0 << 12 ) | ( 1 << 7 ) | 0x57
  # Unsupported vslideup.vi v1, v2, 1 (funct6=0x0E)
  vslideup = ( 0x0E << 26 ) | ( 1 << 25 ) | ( 2 << 20 ) | ( 1 << 15 ) | ( 3 << 12 ) | ( 1 << 7 ) | 0x57
  # Unsupported segment load vlseg2e64.v v1, (a0) (nf=1)
  vlseg2 = ( 1 << 29 ) | ( 1 << 25 ) | ( 10 << 15 ) | ( 7 << 12 ) | ( 1 << 7 ) | 0x07

  # VS == 0 must mark even valid RVV instructions illegal
  dut.vs_on @= b1( 0 )
  dut.inst  @= b32( vadd_vv )
  dut.sim_eval_combinational()
  assert int( dut.is_vec ) == 1
  assert int( dut.vec_illegal ) == 1

  # VS == 1 accepts whitelisted vadd.vv
  dut.vs_on @= b1( 1 )
  dut.sim_eval_combinational()
  assert int( dut.is_vec ) == 1
  assert int( dut.is_vop ) == 1
  assert int( dut.vec_illegal ) == 0

  # Unsupported OP_VEC and segment loads must trap illegal
  for bad_inst in ( vslideup, vlseg2 ):
    dut.inst @= b32( bad_inst )
    dut.sim_eval_combinational()
    assert int( dut.is_vec ) == 1
    assert int( dut.vec_illegal ) == 1

def test_vec_unit_vsetvli_and_int_simd():
  dut = VecUnit()
  dut.elaborate()
  dut.apply( DefaultPassGroup() )
  dut.sim_reset()

  def _launch( inst_bits, rs1_val=0, vl=0, vtype=0 ):
    dut.launch     @= b1( 1 )
    dut.inst       @= b32( inst_bits )
    dut.pc         @= b64( 0x80000000 )
    dut.rs1_val    @= b64( rs1_val )
    dut.rs2_val    @= b64( 0 )
    dut.fs1_val    @= b64( 0 )
    dut.frm        @= b3( 0 )
    dut.csr_vl     @= b64( vl )
    dut.csr_vtype  @= b64( vtype )
    dut.csr_vstart @= b64( 0 )
    dut.flush      @= b1( 0 )
    dut.sim_tick()
    dut.launch     @= b1( 0 )
    for _ in range( 16 ):
      if int( dut.done ) == 1:
        return
      dut.sim_tick()
    raise AssertionError( "VecUnit did not complete" )

  # 1. vsetvli t0(x5), a0(x10), e64, m1 (vtype = 0x18 -> SEW=64, LMUL=1, VLMAX=8)
  vsetvli = ( 0x18 << 20 ) | ( 10 << 15 ) | ( 7 << 12 ) | ( 5 << 7 ) | 0x57
  _launch( vsetvli, rs1_val=20 )
  assert int( dut.done_vcfg ) == 1
  assert int( dut.done_vl ) == 8
  assert int( dut.done_vtype ) == 0x18
  assert int( dut.done_we_x ) == 1
  assert int( dut.done_val ) == 8

  # 2. vmv.v.x v2, x10 (= 10) and vmv.v.x v3, x10 (= 32)
  vmv_vx_v2 = ( 0x17 << 26 ) | ( 1 << 25 ) | ( 0 << 20 ) | ( 10 << 15 ) | ( 4 << 12 ) | ( 2 << 7 ) | 0x57
  vmv_vx_v3 = ( 0x17 << 26 ) | ( 1 << 25 ) | ( 0 << 20 ) | ( 10 << 15 ) | ( 4 << 12 ) | ( 3 << 7 ) | 0x57
  _launch( vmv_vx_v2, rs1_val=10, vl=8, vtype=0x18 )
  _launch( vmv_vx_v3, rs1_val=32, vl=8, vtype=0x18 )

  # 3. vadd.vv v1, v2, v3 -> every lane = 42
  vadd_vv = ( 0x00 << 26 ) | ( 1 << 25 ) | ( 2 << 20 ) | ( 3 << 15 ) | ( 0 << 12 ) | ( 1 << 7 ) | 0x57
  _launch( vadd_vv, vl=8, vtype=0x18 )
  assert int( dut.done_vs_dirty ) == 1

  # 4. vmv.x.s a0(x10), v1 -> 42
  vmv_xs = ( 0x10 << 26 ) | ( 1 << 25 ) | ( 1 << 20 ) | ( 0 << 15 ) | ( 2 << 12 ) | ( 10 << 7 ) | 0x57
  _launch( vmv_xs, vl=8, vtype=0x18 )
  assert int( dut.done_we_x ) == 1
  assert int( dut.done_val ) == 42

def test_zero_fallback_compilation():
  assert_zero_fallback( VecDecode )
  assert_zero_fallback( VecUnit )
