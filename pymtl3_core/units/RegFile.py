"""
==========================================================================
RegFile.py
==========================================================================
Parameterized multi-read / multi-write RV64 register files:
  - `IntRegFile`: 32 x 64-bit integer register file (`x0` hardwired to 0)
    with optional same-cycle write-to-read bypass (latest write port wins
    on WAW for superscalar multi-commit).
  - `FpRegFile`: 32 x 64-bit floating-point register file (`f0` writable)
    with optional same-cycle write-to-read bypass.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

#-------------------------------------------------------------------------
# IntRegFile
#-------------------------------------------------------------------------

class IntRegFile( Component ):

  def construct(
    s,
    nregs  : int  = 32,
    nread  : int  = 2,
    nwrite : int  = 1,
    bypass : bool = True,
  ):
    assert nregs == 32
    assert nread  >= 1
    assert nwrite >= 1

    s.raddr = [ InPort ( Bits5  ) for _ in range( nread  ) ]
    s.rdata = [ OutPort( Bits64 ) for _ in range( nread  ) ]

    s.wen   = [ InPort ( Bits1  ) for _ in range( nwrite ) ]
    s.waddr = [ InPort ( Bits5  ) for _ in range( nwrite ) ]
    s.wdata = [ InPort ( Bits64 ) for _ in range( nwrite ) ]

    s.regs  = [ Wire( Bits64 ) for _ in range( nregs ) ]

    @update
    def up_read():
      for r in range( nread ):
        ra = s.raddr[ r ]
        if ra == b5( 0 ):
          s.rdata[ r ] @= b64( 0 )
        else:
          val = s.regs[ ra ]
          if bypass:
            for w in range( nwrite ):
              if s.wen[ w ] & ( s.waddr[ w ] == ra ):
                val = s.wdata[ w ]
          s.rdata[ r ] @= val

    @update_ff
    def up_write():
      if s.reset:
        for i in range( nregs ):
          s.regs[ i ] <<= b64( 0 )
      else:
        for w in range( nwrite ):
          if s.wen[ w ] & ( s.waddr[ w ] != b5( 0 ) ):
            s.regs[ s.waddr[ w ] ] <<= s.wdata[ w ]

#-------------------------------------------------------------------------
# FpRegFile
#-------------------------------------------------------------------------

class FpRegFile( Component ):

  def construct(
    s,
    nregs  : int  = 32,
    nread  : int  = 3,
    nwrite : int  = 1,
    bypass : bool = True,
  ):
    assert nregs == 32
    assert nread  >= 1
    assert nwrite >= 1

    s.raddr = [ InPort ( Bits5  ) for _ in range( nread  ) ]
    s.rdata = [ OutPort( Bits64 ) for _ in range( nread  ) ]

    s.wen   = [ InPort ( Bits1  ) for _ in range( nwrite ) ]
    s.waddr = [ InPort ( Bits5  ) for _ in range( nwrite ) ]
    s.wdata = [ InPort ( Bits64 ) for _ in range( nwrite ) ]

    s.regs  = [ Wire( Bits64 ) for _ in range( nregs ) ]

    @update
    def up_read():
      for r in range( nread ):
        ra  = s.raddr[ r ]
        val = s.regs[ ra ]
        if bypass:
          for w in range( nwrite ):
            if s.wen[ w ] & ( s.waddr[ w ] == ra ):
              val = s.wdata[ w ]
        s.rdata[ r ] @= val

    @update_ff
    def up_write():
      if s.reset:
        for i in range( nregs ):
          s.regs[ i ] <<= b64( 0 )
      else:
        for w in range( nwrite ):
          if s.wen[ w ]:
            s.regs[ s.waddr[ w ] ] <<= s.wdata[ w ]
