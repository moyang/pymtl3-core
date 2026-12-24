"""
==========================================================================
HpL1ICache.py
==========================================================================
192 KiB 6-Way Set-Associative, 64-Byte Line L1 Instruction Cache
(Apple M6 Super Core sizing: 512 sets x 6 ways x 64 B = 192 KiB) for the
`hp_ooo` super-core, delivering up to 8 consecutive 8-byte words
(64 bytes / cycle) within a 4 KiB virtual/physical page boundary.

Why 192 KiB & 64 bytes / cycle?
  - A 10-wide superscalar front-end fetching 32-bit RV64I/M/F/D/V
    instructions consumes up to 40 bytes per cycle at arbitrary 2-byte
    alignment. Reading 8 consecutive 8-byte words (64 bytes) across up to
    two adjacent 64-byte cache lines guarantees a full 10-wide bundle fits
    in a single L1 I-cache hit cycle.
  - 192 KiB across 6 associative ways matches flagship super-core L1I
    capacity (Apple M4/M5/M6) so large OS kernel and compiler hot code
    footprints stay resident in L1I with minimal conflict misses.

Design details (100% pure PyMTL3 <= 64-bit RTL, zero fallback, Verilator):
  - Sub-blocked 64-byte lines (`8 x 8 B` doublewords + `Bits8` per-line
    word-valid mask `wmask`) interoperate seamlessly with 64-bit (8 B/beat)
    refills from `HpL2Cache` / `imem` without over-fetching or evicting
    sibling words in the same 64-byte line.
  - Valid bits are packed into `nways * (nsets // 64)` `Bits64` banks
    (48 words at 192 KiB) for O(48) 1-cycle reset, `FENCE.I`, and
    `SFENCE.VMA` invalidation.
  - Pure registered lookup (`up_lookup`) is separated from same-cycle fill
    bypass and store-snoop masking (`up_lookup_byp`) to guarantee an
    acyclic combinational DAG (`imem.req.val` never depends on `imem.resp`).
  - Hardware store-snoop port checks all `nways` ways in the snooped set
    and invalidates any matching line in 1 cycle for self-modifying code
    coherence.

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

from pymtl3 import *

#-------------------------------------------------------------------------
# HpL1ICache
#-------------------------------------------------------------------------

class HpL1ICache( Component ):

  def construct(
    s,
    nsets : int = 512,
    nways : int = 6,
    nread : int = 8,
  ):
    assert nsets >= 128 and ( nsets & ( nsets - 1 ) ) == 0
    assert 1 <= nways <= 8
    assert 1 <= nread <= 8

    idx_bits  = ( nsets - 1 ).bit_length()       # 9 bits for 512 sets
    nbanks    = nsets // 64                      # 8 banks/way for 512 sets
    bk_bits   = max( 1, ( nbanks - 1 ).bit_length() )
    nslots    = nsets * nways                    # 3,072 lines (192 KiB)
    slot_bits = ( nslots - 1 ).bit_length()      # 12 bits
    nvwords   = nways * nbanks                   # 48 valid words
    vw_bits   = ( nvwords - 1 ).bit_length()     # 6 bits
    ndata     = nslots * 8                       # 24,576 x 8B = 192 KiB
    data_bits = ( ndata - 1 ).bit_length()       # 15 bits
    tag_lo    = 6 + idx_bits                     # bit 15 for 512 sets
    tag_hi    = tag_lo + 32                      # 32-bit tag (covers 47b PA)

    SlotT     = mk_bits( slot_bits )
    VwT       = mk_bits( vw_bits )
    DataT     = mk_bits( data_bits )
    SetT      = mk_bits( idx_bits )
    BkT       = mk_bits( bk_bits )

    #---------------------------------------------------------------------
    # Interface (Backward-Compatible Drop-In for HpFetchFrontend)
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
    # 192 KiB 6-Way 64-Byte Line Storage Arrays
    #---------------------------------------------------------------------

    s.valid_b = [ Wire( Bits64 ) for _ in range( nvwords ) ]
    s.tag     = [ Wire( Bits32 ) for _ in range( nslots  ) ]
    s.wmask   = [ Wire( Bits8  ) for _ in range( nslots  ) ]
    s.cdata   = [ Wire( Bits64 ) for _ in range( ndata   ) ]
    s.rr_ctr  = Wire( Bits3 )

    #---------------------------------------------------------------------
    # 1. Pure Registered 2-Line 6-Way Lookup (64 B/cycle, Layer 1 Acyclic)
    #---------------------------------------------------------------------

    @update
    def up_lookup():
      pa0    = s.lookup_paddr & b64( 0xFFFFFFFFFFFFFFF8 )
      pg_off = pa0[ 3:12 ]
      w0     = pa0[ 3:6 ]

      # Line 0: 64-byte line containing pa0
      l0_set = pa0[ 6:tag_lo ]
      l0_tg  = pa0[ tag_lo:tag_hi ]
      l0_bo  = zext( l0_set[ 0:6 ], 64 )
      l0_bk  = l0_set[ 6:idx_bits ]

      hit0   = b1( 0 )
      wm0    = b8( 0 )
      db0    = DataT( 0 )
      for w in range( nways ):
        sl0 = zext( l0_set, slot_bits ) + SlotT( w * nsets )
        vw0 = zext( l0_bk, vw_bits ) + VwT( w * nbanks )
        v0  = trunc( s.valid_b[ vw0 ] >> l0_bo, 1 )
        if ( v0 == b1( 1 ) ) & ( s.tag[ sl0 ] == l0_tg ):
          hit0 = b1( 1 )
          wm0  = s.wmask[ sl0 ]
          db0  = DataT( w * nsets * 8 )

      # Line 1: adjacent 64-byte line (pa0 + 64, used when w0 != 0 within 4K page)
      l1_pa  = ( pa0 & b64( 0xFFFFFFFFFFFFFFC0 ) ) + b64( 64 )
      l1_set = l1_pa[ 6:tag_lo ]
      l1_tg  = l1_pa[ tag_lo:tag_hi ]
      l1_bo  = zext( l1_set[ 0:6 ], 64 )
      l1_bk  = l1_set[ 6:idx_bits ]

      hit1   = b1( 0 )
      wm1    = b8( 0 )
      db1    = DataT( 0 )
      for w in range( nways ):
        sl1 = zext( l1_set, slot_bits ) + SlotT( w * nsets )
        vw1 = zext( l1_bk, vw_bits ) + VwT( w * nbanks )
        v1  = trunc( s.valid_b[ vw1 ] >> l1_bo, 1 )
        if ( v1 == b1( 1 ) ) & ( s.tag[ sl1 ] == l1_tg ):
          hit1 = b1( 1 )
          wm1  = s.wmask[ sl1 ]
          db1  = DataT( w * nsets * 8 )

      # Extract 8 consecutive 8-byte words across Line 0 and Line 1
      for k in range( nread ):
        in_page = b1( 1 ) if k == 0 else ( pg_off < b9( 512 - k ) )
        sw      = zext( w0, 4 ) + b4( k )
        wb      = sw[ 0:3 ]
        if sw < b4( 8 ):
          wv   = trunc( wm0 >> zext( wb, 8 ), 1 )
          didx = db0 + zext( concat( l0_set, wb ), data_bits )
          s.hit[ k ]  @= in_page & hit0 & ( wv == b1( 1 ) )
          s.data[ k ] @= s.cdata[ didx ]
        else:
          wv   = trunc( wm1 >> zext( wb, 8 ), 1 )
          didx = db1 + zext( concat( l1_set, wb ), data_bits )
          s.hit[ k ]  @= in_page & hit1 & ( wv == b1( 1 ) )
          s.data[ k ] @= s.cdata[ didx ]

    #---------------------------------------------------------------------
    # 2. Same-Cycle Fill Bypass & Store-Snoop Masking (Layer 2)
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
        if sn_hit == b1( 1 ):
          s.byp_hit[ k ]  @= b1( 0 )
          s.byp_data[ k ] @= s.data[ k ]
        elif s.hit[ k ] == b1( 1 ):
          s.byp_hit[ k ]  @= b1( 1 )
          s.byp_data[ k ] @= s.data[ k ]
        elif in_page & s.fill_en & ( f_al == pa_k ):
          s.byp_hit[ k ]  @= b1( 1 )
          s.byp_data[ k ] @= s.fill_data
        else:
          s.byp_hit[ k ]  @= b1( 0 )
          s.byp_data[ k ] @= b64( 0 )

    #---------------------------------------------------------------------
    # 3. Sequential 6-Way Fill, Store-Snoop Invalidation & 1-Cycle Flush
    #---------------------------------------------------------------------

    @update_ff
    def up_icache_ff():
      if s.reset | s.flush_all:
        for b in range( nvwords ):
          s.valid_b[ b ] <<= b64( 0 )
        if s.reset:
          s.rr_ctr <<= b3( 0 )
      else:
        f_set  = s.fill_paddr[ 6:tag_lo ]
        f_w    = s.fill_paddr[ 3:6 ]
        f_tg   = s.fill_paddr[ tag_lo:tag_hi ]
        f_bk   = f_set[ 6:idx_bits ]
        f_bo   = zext( f_set[ 0:6 ], 64 )
        f_bit  = b64( 1 ) << f_bo
        f_wb   = b8( 1 ) << zext( f_w, 8 )

        s_set  = s.snoop_paddr[ 6:tag_lo ]
        s_tg   = s.snoop_paddr[ tag_lo:tag_hi ]
        s_bk   = s_set[ 6:idx_bits ]
        s_bo   = zext( s_set[ 0:6 ], 64 )
        s_bit  = b64( 1 ) << s_bo

        same_line = (
          s.snoop_en & ( f_set == s_set ) & ( f_tg == s_tg )
        )
        do_fill = s.fill_en & ( ~same_line )

        # Probe fill set across all 6 ways for existing tag or invalid slot
        f_hit    = b1( 0 )
        f_hway   = b3( 0 )
        f_has_iv = b1( 0 )
        f_ivway  = b3( 0 )
        for w in range( nways ):
          sl = zext( f_set, slot_bits ) + SlotT( w * nsets )
          vw = zext( f_bk, vw_bits ) + VwT( w * nbanks )
          v  = trunc( s.valid_b[ vw ] >> f_bo, 1 )
          if ( v == b1( 1 ) ) & ( s.tag[ sl ] == f_tg ):
            f_hit  = b1( 1 )
            f_hway = b3( w )
          elif ( v == b1( 0 ) ) & ( f_has_iv == b1( 0 ) ):
            f_has_iv = b1( 1 )
            f_ivway  = b3( w )

        # Probe snoop set across all 6 ways
        sn_hit  = b1( 0 )
        sn_way  = b3( 0 )
        if s.snoop_en == b1( 1 ):
          for w in range( nways ):
            sl = zext( s_set, slot_bits ) + SlotT( w * nsets )
            vw = zext( s_bk, vw_bits ) + VwT( w * nbanks )
            v  = trunc( s.valid_b[ vw ] >> s_bo, 1 )
            if ( v == b1( 1 ) ) & ( s.tag[ sl ] == s_tg ):
              sn_hit = b1( 1 )
              sn_way = b3( w )

        # Choose target fill way: hit > invalid > round-robin victim
        if f_hit == b1( 1 ):
          t_way = f_hway
        elif f_has_iv == b1( 1 ):
          t_way = f_ivway
        else:
          t_way = s.rr_ctr

        # Compute slot & data index via constant way base selection
        f_sl   = zext( f_set, slot_bits )
        f_didx = zext( concat( f_set, f_w ), data_bits )
        f_vw   = zext( f_bk, vw_bits )
        for w in range( nways ):
          if t_way == b3( w ):
            f_sl   = zext( f_set, slot_bits ) + SlotT( w * nsets )
            f_didx = zext( concat( f_set, f_w ), data_bits ) + DataT( w * nsets * 8 )
            f_vw   = zext( f_bk, vw_bits ) + VwT( w * nbanks )

        s_vw = zext( s_bk, vw_bits )
        for w in range( nways ):
          if sn_way == b3( w ):
            s_vw = zext( s_bk, vw_bits ) + VwT( w * nbanks )

        if do_fill == b1( 1 ):
          s.tag[ f_sl ]     <<= f_tg
          s.cdata[ f_didx ] <<= s.fill_data
          if f_hit == b1( 1 ):
            s.wmask[ f_sl ] <<= s.wmask[ f_sl ] | f_wb
          else:
            s.wmask[ f_sl ] <<= f_wb
            if f_has_iv == b1( 0 ):
              nxt_rr = b3( 0 ) if s.rr_ctr == b3( nways - 1 ) else ( s.rr_ctr + b3( 1 ) )
              s.rr_ctr <<= nxt_rr

        # Update valid bitmask words (handling same-word fill + snoop atomically)
        if ( do_fill == b1( 1 ) ) & ( sn_hit == b1( 1 ) ) & ( f_vw == s_vw ):
          s.valid_b[ f_vw ] <<= ( s.valid_b[ f_vw ] | f_bit ) & ( ~s_bit )
        else:
          if do_fill == b1( 1 ):
            s.valid_b[ f_vw ] <<= s.valid_b[ f_vw ] | f_bit
          if sn_hit == b1( 1 ):
            s.valid_b[ s_vw ] <<= s.valid_b[ s_vw ] & ( ~s_bit )
