"""
==========================================================================
MemAlign.py
==========================================================================
Combinational RV64GC memory alignment and subword formatting helpers:
  - `LoadAlign`: sign/zero extension for `LB/LH/LW/LD/LBU/LHU/LWU` and
    RISC-V NaN-boxing for `FLW`.
  - `StoreAlign`: width masking and `MemReqMsg.len` encoding (`0` = 8B).
  - `AddrAlignCheck`: natural alignment check (`size` = 1/2/4/8B) and
    `MemReqMsg.len` conversion.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from ..rtl.defs import NAN_BOX_PREFIX

#-------------------------------------------------------------------------
# LoadAlign
#-------------------------------------------------------------------------

class LoadAlign( Component ):

  def construct( s ):
    s.raw_data = InPort ( Bits64 )
    s.size     = InPort ( Bits4  )
    s.is_uns   = InPort ( Bits1  )
    s.is_fp    = InPort ( Bits1  )

    s.out      = OutPort( Bits64 )

    @update
    def up_load_align():
      d = s.raw_data
      if s.is_fp == b1( 1 ):
        if s.size == b4( 4 ):
          s.out @= b64( NAN_BOX_PREFIX ) | zext( trunc( d, 32 ), 64 )
        else:
          s.out @= d
      else:
        if s.size == b4( 1 ):
          s.out @= (
            concat( b56( 0 ), d[ 0:8 ] ) if s.is_uns
            else sext( d[ 0:8 ], 64 )
          )
        elif s.size == b4( 2 ):
          s.out @= (
            concat( b48( 0 ), d[ 0:16 ] ) if s.is_uns
            else sext( d[ 0:16 ], 64 )
          )
        elif s.size == b4( 4 ):
          s.out @= (
            concat( b32( 0 ), d[ 0:32 ] ) if s.is_uns
            else sext( d[ 0:32 ], 64 )
          )
        else:
          s.out @= d

#-------------------------------------------------------------------------
# StoreAlign
#-------------------------------------------------------------------------

class StoreAlign( Component ):

  def construct( s ):
    s.wdata   = InPort ( Bits64 )
    s.size    = InPort ( Bits4  )

    s.out     = OutPort( Bits64 )
    s.mem_len = OutPort( Bits3  )

    @update
    def up_store_align():
      if s.size == b4( 1 ):
        s.out     @= s.wdata & b64( 0xFF )
        s.mem_len @= b3( 1 )
      elif s.size == b4( 2 ):
        s.out     @= s.wdata & b64( 0xFFFF )
        s.mem_len @= b3( 2 )
      elif s.size == b4( 4 ):
        s.out     @= s.wdata & b64( 0xFFFFFFFF )
        s.mem_len @= b3( 4 )
      else:
        s.out     @= s.wdata
        s.mem_len @= b3( 0 )

#-------------------------------------------------------------------------
# AddrAlignCheck
#-------------------------------------------------------------------------

class AddrAlignCheck( Component ):

  def construct( s ):
    s.addr       = InPort ( Bits64 )
    s.size       = InPort ( Bits4  )

    s.misaligned = OutPort( Bits1  )
    s.mem_len    = OutPort( Bits3  )

    @update
    def up_align_chk():
      if s.size == b4( 1 ):
        s.misaligned @= b1( 0 )
        s.mem_len    @= b3( 1 )
      elif s.size == b4( 2 ):
        s.misaligned @= b1( 1 ) if s.addr[ 0:1 ] != b1( 0 ) else b1( 0 )
        s.mem_len    @= b3( 2 )
      elif s.size == b4( 4 ):
        s.misaligned @= b1( 1 ) if s.addr[ 0:2 ] != b2( 0 ) else b1( 0 )
        s.mem_len    @= b3( 4 )
      else:
        s.misaligned @= b1( 1 ) if s.addr[ 0:3 ] != b3( 0 ) else b1( 0 )
        s.mem_len    @= b3( 0 )
