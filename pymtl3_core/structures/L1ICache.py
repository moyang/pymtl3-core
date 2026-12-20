"""
==========================================================================
L1ICache.py
==========================================================================
Parameterized direct-mapped L1 Instruction Cache with store-snoop
coherence, 1-cycle full flush (`FENCE.I` / `SATP` / `SFENCE.VMA`), and
split acyclic lookup (`hit`/`data`) vs. same-cycle fill bypass
(`byp_hit`/`byp_data`).

Supported configurations:
  - `nlines=64,  nread=1`: 512 B scalar cache (`InOrderProc`).
  - `nlines=128, nread=4`: 1 KiB 4-word (32 B) multi-line fetch cache
    respecting 4 KiB page boundaries (`OooProc`).

All valid bitmasks stay <= 64 bits (`valid_lo` / `valid_hi`) for zero
Python fallback compilation under `RustCompiledPassGroup` and
`CppCompiledPassGroup`.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

#-------------------------------------------------------------------------
# L1ICache
#-------------------------------------------------------------------------

class L1ICache( Component ):

  def construct( s, nlines: int = 64, nread: int = 1 ):
    assert nlines in ( 64, 128 )
    assert 1 <= nread <= 4

    tag_bits = 47 if nlines == 64 else 46
    TagT     = mk_bits( tag_bits )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    s.lookup_paddr = InPort ( Bits64 )
    s.hit          = [ OutPort( Bits1  ) for _ in range( nread ) ]
    s.data         = [ OutPort( Bits64 ) for _ in range( nread ) ]
    s.byp_hit      = [ OutPort( Bits1  ) for _ in range( nread ) ]
    s.byp_data     = [ OutPort( Bits64 ) for _ in range( nread ) ]

    s.fill_en      = InPort ( Bits1  )
    s.fill_paddr   = InPort ( Bits64 )
    s.fill_data    = InPort ( Bits64 )

    s.snoop_en     = InPort ( Bits1  )
    s.snoop_paddr  = InPort ( Bits64 )

    s.flush_all    = InPort ( Bits1  )

    #---------------------------------------------------------------------
    # Cache Storage
    #---------------------------------------------------------------------

    s.valid_lo = Wire( Bits64 )
    s.valid_hi = Wire( Bits64 )
    s.tag      = [ Wire( TagT   ) for _ in range( nlines ) ]
    s.cdata    = [ Wire( Bits64 ) for _ in range( nlines ) ]

    #---------------------------------------------------------------------
    # 1. Pure Registered Lookup (Acyclic — never reads fill_* inputs)
    #---------------------------------------------------------------------

    if nlines == 64:

      @update
      def up_lookup_64():
        pa0    = s.lookup_paddr & b64( 0xFFFFFFFFFFFFFFF8 )
        pg_off = pa0[ 3:12 ]

        for k in range( nread ):
          pa_k    = pa0 + b64( 8 * k )
          in_page = b1( 1 ) if k == 0 else ( pg_off < b9( 512 - k ) )
          idx     = pa_k[ 3:9 ]
          tg      = pa_k[ 9:56 ]
          v       = trunc( s.valid_lo >> zext( idx, 64 ), 1 )
          s.hit[ k ]  @= in_page & ( v == b1( 1 ) ) & ( s.tag[ idx ] == tg )
          s.data[ k ] @= s.cdata[ idx ]

    else:

      @update
      def up_lookup_128():
        pa0    = s.lookup_paddr & b64( 0xFFFFFFFFFFFFFFF8 )
        pg_off = pa0[ 3:12 ]

        for k in range( nread ):
          pa_k    = pa0 + b64( 8 * k )
          in_page = b1( 1 ) if k == 0 else ( pg_off < b9( 512 - k ) )
          idx     = pa_k[ 3:10 ]
          tg      = pa_k[ 10:56 ]
          v       = (
            trunc( s.valid_lo >> zext( idx[ 0:6 ], 64 ), 1 )
            if idx[ 6:7 ] == b1( 0 )
            else trunc( s.valid_hi >> zext( idx[ 0:6 ], 64 ), 1 )
          )
          s.hit[ k ]  @= in_page & ( v == b1( 1 ) ) & ( s.tag[ idx ] == tg )
          s.data[ k ] @= s.cdata[ idx ]

    #---------------------------------------------------------------------
    # 2. Same-Cycle Fill Bypass Lookup
    #---------------------------------------------------------------------

    @update
    def up_lookup_byp():
      pa0    = s.lookup_paddr & b64( 0xFFFFFFFFFFFFFFF8 )
      pg_off = pa0[ 3:12 ]
      f_al   = s.fill_paddr & b64( 0xFFFFFFFFFFFFFFF8 )
      s_al   = s.snoop_paddr & b64( 0xFFFFFFFFFFFFFFF8 )

      for k in range( nread ):
        pa_k    = pa0 + b64( 8 * k )
        in_page = b1( 1 ) if k == 0 else ( pg_off < b9( 512 - k ) )
        sn_hit  = s.snoop_en & ( s_al == pa_k )
        f_hit   = in_page & s.fill_en & ( f_al == pa_k ) & ( ~sn_hit )
        s.byp_hit[ k ]  @= f_hit | ( s.hit[ k ] & ( ~sn_hit ) )
        s.byp_data[ k ] @= s.fill_data if f_hit else s.data[ k ]

    #---------------------------------------------------------------------
    # 3. Sequential Flush, Store-Snoop Invalidation & Fill
    #---------------------------------------------------------------------

    if nlines == 64:

      @update_ff
      def up_ic_ff_64():
        if s.reset:
          s.valid_lo <<= b64( 0 )
          s.valid_hi <<= b64( 0 )
          for i in range( 64 ):
            s.tag[ i ]   <<= TagT( 0 )
            s.cdata[ i ] <<= b64( 0 )
        elif s.flush_all == b1( 1 ):
          s.valid_lo <<= b64( 0 )
        else:
          vlo   = s.valid_lo
          dirty = b1( 0 )

          if s.snoop_en == b1( 1 ):
            sidx = s.snoop_paddr[ 3:9 ]
            stag = s.snoop_paddr[ 9:56 ]
            sv   = trunc( vlo >> zext( sidx, 64 ), 1 )
            if ( sv == b1( 1 ) ) & ( s.tag[ sidx ] == stag ):
              vlo   = vlo & ( ~( b64( 1 ) << zext( sidx, 64 ) ) )
              dirty = b1( 1 )

          same_snoop = (
            s.snoop_en &
            ( s.snoop_paddr[ 3:56 ] == s.fill_paddr[ 3:56 ] )
          )
          if s.fill_en & ( ~same_snoop ):
            fidx             = s.fill_paddr[ 3:9 ]
            vlo              = vlo | ( b64( 1 ) << zext( fidx, 64 ) )
            s.tag[ fidx ]   <<= s.fill_paddr[ 9:56 ]
            s.cdata[ fidx ] <<= s.fill_data
            dirty            = b1( 1 )

          if dirty == b1( 1 ):
            s.valid_lo <<= vlo

    else:

      @update_ff
      def up_ic_ff_128():
        if s.reset:
          s.valid_lo <<= b64( 0 )
          s.valid_hi <<= b64( 0 )
          for i in range( 64 ):
            s.tag[ i ]        <<= TagT( 0 )
            s.cdata[ i ]      <<= b64( 0 )
            s.tag[ i + 64 ]   <<= TagT( 0 )
            s.cdata[ i + 64 ] <<= b64( 0 )
        elif s.flush_all == b1( 1 ):
          s.valid_lo <<= b64( 0 )
          s.valid_hi <<= b64( 0 )
        else:
          vlo   = s.valid_lo
          vhi   = s.valid_hi
          dirty = b1( 0 )

          if s.snoop_en == b1( 1 ):
            sidx = s.snoop_paddr[ 3:10 ]
            stag = s.snoop_paddr[ 10:56 ]
            if sidx[ 6:7 ] == b1( 0 ):
              sv = trunc( vlo >> zext( sidx[ 0:6 ], 64 ), 1 )
              if ( sv == b1( 1 ) ) & ( s.tag[ sidx ] == stag ):
                vlo   = vlo & ( ~( b64( 1 ) << zext( sidx[ 0:6 ], 64 ) ) )
                dirty = b1( 1 )
            else:
              sv = trunc( vhi >> zext( sidx[ 0:6 ], 64 ), 1 )
              if ( sv == b1( 1 ) ) & ( s.tag[ sidx ] == stag ):
                vhi   = vhi & ( ~( b64( 1 ) << zext( sidx[ 0:6 ], 64 ) ) )
                dirty = b1( 1 )

          same_snoop = (
            s.snoop_en &
            ( s.snoop_paddr[ 3:56 ] == s.fill_paddr[ 3:56 ] )
          )
          if s.fill_en & ( ~same_snoop ):
            fidx = s.fill_paddr[ 3:10 ]
            if fidx[ 6:7 ] == b1( 0 ):
              vlo = vlo | ( b64( 1 ) << zext( fidx[ 0:6 ], 64 ) )
            else:
              vhi = vhi | ( b64( 1 ) << zext( fidx[ 0:6 ], 64 ) )
            s.tag[ fidx ]   <<= s.fill_paddr[ 10:56 ]
            s.cdata[ fidx ] <<= s.fill_data
            dirty            = b1( 1 )

          if dirty == b1( 1 ):
            s.valid_lo <<= vlo
            s.valid_hi <<= vhi

  #-----------------------------------------------------------------------
  # Line Trace
  #-----------------------------------------------------------------------

  def line_trace( s ):
    if int( s.flush_all ):
      return "FLS"
    if int( s.fill_en ):
      return "FIL"
    if int( s.hit[ 0 ] ):
      return "HIT"
    return "MIS"
