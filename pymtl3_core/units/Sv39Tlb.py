"""
==========================================================================
Sv39Tlb.py
==========================================================================
Pure PyMTL3 Sv39 Translation Lookaside Buffer (TLB).

Architecture:
  - 64-entry direct-mapped 4 KiB page TLB (O(1) lookup by `vpn[5:0]`).
  - 4-entry fully-associative superpage TLB supporting 2 MiB megapages
    (`level=1`) and 1 GiB gigapages (`level=2`).
  - Valid bitmasks in `Bits64`/`Bits4` registers for 1-cycle `SFENCE.VMA`
    flushes; respects ASID matching and Global (`PTE.G`) semantics.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

#-------------------------------------------------------------------------
# Sv39Tlb
#-------------------------------------------------------------------------
# Pure-RTL Sv39 TLB (64-entry 4 KiB direct-mapped + 4-entry superpage).

class Sv39Tlb( Component ):

  def construct( s ):

    # Lookup interface (combinational)

    s.lookup_vpn   = InPort ( Bits27 )
    s.lookup_asid  = InPort ( Bits16 )

    s.hit          = OutPort( Bits1  )
    s.hit_ppn      = OutPort( Bits44 )
    s.hit_flags    = OutPort( Bits8  )
    s.hit_level    = OutPort( Bits2  )

    # Refill & flush interfaces (sequential)

    s.refill_en    = InPort ( Bits1  )
    s.refill_vpn   = InPort ( Bits27 )
    s.refill_asid  = InPort ( Bits16 )
    s.refill_ppn   = InPort ( Bits44 )
    s.refill_flags = InPort ( Bits8  )
    s.refill_level = InPort ( Bits2  )

    s.flush_all    = InPort ( Bits1  )

    # 64-entry direct-mapped 4 KiB TLB storage

    s.valid_4k = Wire( Bits64 )
    s.vpn_4k   = [ Wire( Bits27 ) for _ in range( 64 ) ]
    s.asid_4k  = [ Wire( Bits16 ) for _ in range( 64 ) ]
    s.ppn_4k   = [ Wire( Bits44 ) for _ in range( 64 ) ]
    s.flags_4k = [ Wire( Bits8  ) for _ in range( 64 ) ]

    # 4-entry fully-associative superpage TLB storage (2 MiB & 1 GiB)

    s.valid_sp = Wire( Bits4 )
    s.sp_rr    = Wire( Bits2 )
    s.vpn_sp   = [ Wire( Bits27 ) for _ in range( 4 ) ]
    s.asid_sp  = [ Wire( Bits16 ) for _ in range( 4 ) ]
    s.ppn_sp   = [ Wire( Bits44 ) for _ in range( 4 ) ]
    s.flags_sp = [ Wire( Bits8  ) for _ in range( 4 ) ]
    s.level_sp = [ Wire( Bits2  ) for _ in range( 4 ) ]

    #---------------------------------------------------------------------
    # Combinational Lookup
    #---------------------------------------------------------------------

    @update
    def up_lookup():
      vpn   = s.lookup_vpn
      asid  = s.lookup_asid
      idx   = vpn[ 0:6 ]

      hit   = b1( 0 )
      ppn   = b44( 0 )
      flags = b8( 0 )
      lvl   = b2( 0 )

      # 1. Direct-mapped 4 KiB lookup
      v4k = trunc( s.valid_4k >> zext( idx, 64 ), 1 )
      if v4k == b1( 1 ):
        e_flags = s.flags_4k[ idx ]
        asid_ok = ( e_flags[ 5:6 ] == b1( 1 ) ) | ( s.asid_4k[ idx ] == asid )
        if asid_ok & ( s.vpn_4k[ idx ] == vpn ):
          hit   = b1( 1 )
          ppn   = s.ppn_4k[ idx ]
          flags = e_flags
          lvl   = b2( 0 )

      # 2. Superpage lookup (2 MiB level=1, 1 GiB level=2)
      if hit == b1( 0 ):
        for i in range( 4 ):
          vsp = trunc( s.valid_sp >> b4( i ), 1 )
          if ( hit == b1( 0 ) ) & ( vsp == b1( 1 ) ):
            ef  = s.flags_sp[ i ]
            el  = s.level_sp[ i ]
            ev  = s.vpn_sp[ i ]
            aok = ( ef[ 5:6 ] == b1( 1 ) ) | ( s.asid_sp[ i ] == asid )
            if el == b2( 1 ):
              vmatch = ev[ 9:27 ] == vpn[ 9:27 ]
            else:
              vmatch = ev[ 18:27 ] == vpn[ 18:27 ]
            if aok & vmatch:
              hit   = b1( 1 )
              ppn   = s.ppn_sp[ i ]
              flags = ef
              lvl   = el

      s.hit       @= hit
      s.hit_ppn   @= ppn
      s.hit_flags @= flags
      s.hit_level @= lvl

    #---------------------------------------------------------------------
    # Sequential Refill & Single-Cycle Flush
    #---------------------------------------------------------------------

    @update_ff
    def up_update():
      if s.reset:
        s.valid_4k <<= b64( 0 )
        s.valid_sp <<= b4( 0 )
        s.sp_rr    <<= b2( 0 )
        for i in range( 64 ):
          s.vpn_4k[ i ]   <<= b27( 0 )
          s.asid_4k[ i ]  <<= b16( 0 )
          s.ppn_4k[ i ]   <<= b44( 0 )
          s.flags_4k[ i ] <<= b8( 0 )
        for i in range( 4 ):
          s.vpn_sp[ i ]   <<= b27( 0 )
          s.asid_sp[ i ]  <<= b16( 0 )
          s.ppn_sp[ i ]   <<= b44( 0 )
          s.flags_sp[ i ] <<= b8( 0 )
          s.level_sp[ i ] <<= b2( 0 )
      elif s.flush_all == b1( 1 ):
        s.valid_4k <<= b64( 0 )
        s.valid_sp <<= b4( 0 )
      elif s.refill_en == b1( 1 ):
        if s.refill_level == b2( 0 ):
          ridx = s.refill_vpn[ 0:6 ]
          s.valid_4k         <<= s.valid_4k | ( b64( 1 ) << zext( ridx, 64 ) )
          s.vpn_4k[ ridx ]   <<= s.refill_vpn
          s.asid_4k[ ridx ]  <<= s.refill_asid
          s.ppn_4k[ ridx ]   <<= s.refill_ppn
          s.flags_4k[ ridx ] <<= s.refill_flags
        else:
          slot    = s.sp_rr
          matched = b1( 0 )
          for i in range( 4 ):
            vsp = trunc( s.valid_sp >> b4( i ), 1 )
            if (
              ( matched == b1( 0 ) ) & ( vsp == b1( 1 ) ) &
              ( s.level_sp[ i ] == s.refill_level )
            ):
              if s.refill_level == b2( 1 ):
                sm = s.vpn_sp[ i ][ 9:27 ] == s.refill_vpn[ 9:27 ]
              else:
                sm = s.vpn_sp[ i ][ 18:27 ] == s.refill_vpn[ 18:27 ]
              aok_r = (
                ( s.flags_sp[ i ][ 5:6 ] == b1( 1 ) ) |
                ( s.refill_flags[ 5:6 ] == b1( 1 ) ) |
                ( s.asid_sp[ i ] == s.refill_asid )
              )
              if sm & aok_r:
                slot    = b2( i )
                matched = b1( 1 )
          s.valid_sp         <<= s.valid_sp | ( b4( 1 ) << zext( slot, 4 ) )
          s.vpn_sp[ slot ]   <<= s.refill_vpn
          s.asid_sp[ slot ]  <<= s.refill_asid
          s.ppn_sp[ slot ]   <<= s.refill_ppn
          s.flags_sp[ slot ] <<= s.refill_flags
          s.level_sp[ slot ] <<= s.refill_level
          if matched == b1( 0 ):
            s.sp_rr <<= s.sp_rr + b2( 1 )

  #-----------------------------------------------------------------------
  # line_trace
  #-----------------------------------------------------------------------

  def line_trace( s ):
    if int( s.flush_all ):
      return "~"
    if int( s.hit ):
      return f"H{int( s.hit_level )}:{int( s.hit_ppn ):011x}"
    return "M              "
