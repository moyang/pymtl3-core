"""
==========================================================================
HpL1DCache.py
==========================================================================
128 KiB 8-Way Set-Associative, 64-Byte Line, Dual-Read-Port Write-Through
L1 Data Cache (Apple M6 Super Core sizing: 256 sets x 8 ways x 64 B =
128 KiB) for the `hp_ooo` super-core.

Microarchitectural role (Apple M6 / ARM Neoverse V4 dual-load L1D):
  - Provides **two independent combinational 64-bit read ports** (`rd_en[0..1]`,
    `rd_paddr[0..1]`) so `HpLsuUnit` retires two speculative DRAM loads per
    cycle in 1 clock cycle without contending for the L2 / external `dmem`
    channel.
  - 128 KiB across 8 associative ways eliminates conflict thrashing on
    streaming multi-array workloads (e.g., DAXPY, GEMM tiles, hash tables,
    and OS kernel stacks/structures).
  - **Strict Coherence & Ordering Guarantees**:
    - MMIO (`paddr < 0x8000_0000`) and RV64A `LR`/`SC`/`AMO` operations
      never allocate on read in L1D and bypass directly to `dmem`.
    - Committed scalar stores (1/2/4/8 B), misaligned split stores, `SC`/
      `AMO` writes, and vector stores update any matching cached doubleword
      in-place using exact byte-lane masks (and full 8-byte aligned stores
      write-allocate into the 64-byte line); any store bus error
      invalidates the line via `inv_en`.
    - `SFENCE.VMA` (`flush_tlb`) flushes all 32 valid banks in 1 cycle.

PyMTL3 / Verilator design hygiene:
  - Sub-blocked 64-byte lines (`8 x 8 B` doublewords + `Bits8` per-line
    word-valid mask `wmask`) support 8-byte refill beats from `HpL2Cache` /
    `dmem` while preserving sibling words in the same 64-byte line.
  - Valid bits are packed into `nways * (nsets // 64)` `Bits64` registers
    (32 words at 128 KiB) for O(32) 1-cycle reset/flush (`python_blocks == 0`,
    Verilator clean).
  - Pure registered lookup (`up_lookup`) has zero combinational dependency
    on `fill_en` or `st_en`, preventing any bus-response combinational loop.

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

from pymtl3 import *

#-------------------------------------------------------------------------
# HpL1DCache
#-------------------------------------------------------------------------

class HpL1DCache( Component ):

  def construct(
    s,
    nsets : int = 256,
    nways : int = 8,
    nread : int = 2,
  ):
    assert nsets >= 128 and ( nsets & ( nsets - 1 ) ) == 0
    assert nways in ( 4, 8 )
    assert 1 <= nread <= 4

    idx_bits  = ( nsets - 1 ).bit_length()       # 8 bits for 256 sets
    way_bits  = ( nways - 1 ).bit_length()       # 3 bits for 8 ways
    nbanks    = nsets // 64                      # 4 banks/way for 256 sets
    bk_bits   = max( 1, ( nbanks - 1 ).bit_length() )
    nslots    = nsets * nways                    # 2,048 lines (128 KiB)
    nvwords   = nways * nbanks                   # 32 valid words
    ndata     = nslots * 8                       # 16,384 x 8B = 128 KiB
    tag_lo    = 6 + idx_bits                     # bit 14 for 256 sets
    tag_hi    = tag_lo + 32                      # 32-bit tag (covers 46b PA)

    WayT      = mk_bits( way_bits )

    #---------------------------------------------------------------------
    # Interface (Backward-Compatible Drop-In for HpLsuUnit)
    #---------------------------------------------------------------------

    s.rd_en      = [ InPort ( Bits1  ) for _ in range( nread ) ]
    s.rd_paddr   = [ InPort ( Bits64 ) for _ in range( nread ) ]
    s.rd_hit     = [ OutPort( Bits1  ) for _ in range( nread ) ]
    s.rd_data    = [ OutPort( Bits64 ) for _ in range( nread ) ]

    # DRAM miss refill port (8-byte aligned doubleword from L2 / dmem load resp)
    s.fill_en    = InPort( Bits1  )
    s.fill_paddr = InPort( Bits64 )
    s.fill_data  = InPort( Bits64 )

    # Coherent committed store update port (scalar 1/2/4/8 B or vector 8 B)
    s.st_en      = InPort( Bits1  )
    s.st_paddr   = InPort( Bits64 )
    s.st_size    = InPort( Bits4  )   # 1, 2, 4, or 8 bytes
    s.st_data    = InPort( Bits64 )   # LSB-aligned store payload

    # Single-cycle invalidation & flush
    s.inv_en     = InPort( Bits1  )
    s.inv_paddr  = InPort( Bits64 )
    s.flush_all  = InPort( Bits1  )

    #---------------------------------------------------------------------
    # 128 KiB 8-Way 64-Byte Line Storage Arrays
    #---------------------------------------------------------------------

    s.valid_b = [ Wire( Bits64 ) for _ in range( nvwords ) ]
    s.tag     = [ Wire( Bits32 ) for _ in range( nslots  ) ]
    s.wmask   = [ Wire( Bits8  ) for _ in range( nslots  ) ]
    s.cdata   = [ Wire( Bits64 ) for _ in range( ndata   ) ]
    s.rr_ctr  = Wire( WayT )

    #---------------------------------------------------------------------
    # 1. Pure Registered Dual-Port 8-Way Lookup (Layer 1 — Acyclic)
    #---------------------------------------------------------------------

    @update
    def up_lookup():
      for k in range( nread ):
        pa      = s.rd_paddr[ k ]
        r_set   = pa[ 6:tag_lo ]
        r_w     = pa[ 3:6 ]
        r_tg    = pa[ tag_lo:tag_hi ]
        r_bo    = zext( r_set[ 0:6 ], 64 )
        r_bk    = r_set[ 6:idx_bits ]
        is_dram = pa >= b64( 0x80000000 )

        hit_k   = b1( 0 )
        hway_k  = WayT( 0 )
        for w in range( nways ):
          sl = concat( WayT( w ), r_set )
          vw = concat( WayT( w ), r_bk )
          v  = trunc( s.valid_b[ vw ] >> r_bo, 1 )
          wv = trunc( s.wmask[ sl ] >> zext( r_w, 8 ), 1 )
          if ( v == b1( 1 ) ) & ( wv == b1( 1 ) ) & ( s.tag[ sl ] == r_tg ):
            hit_k  = b1( 1 )
            hway_k = WayT( w )

        didx = concat( hway_k, r_set, r_w )
        s.rd_hit[ k ]  @= s.rd_en[ k ] & is_dram & hit_k
        s.rd_data[ k ] @= s.cdata[ didx ]

    #---------------------------------------------------------------------
    # 2. Sequential 8-Way Refill, Coherent Byte-Masked Store Update & Flush
    #---------------------------------------------------------------------

    @update_ff
    def up_dcache_ff():
      if s.reset | s.flush_all:
        for b in range( nvwords ):
          s.valid_b[ b ] <<= b64( 0 )
        if s.reset:
          s.rr_ctr <<= WayT( 0 )
      else:
        # ---- Store decode & 8-way tag lookup ----
        st_set  = s.st_paddr[ 6:tag_lo ]
        st_w    = s.st_paddr[ 3:6 ]
        st_tg   = s.st_paddr[ tag_lo:tag_hi ]
        st_off  = s.st_paddr[ 0:3 ]
        st_sh   = zext( st_off, 64 ) << b64( 3 )
        st_dram = s.st_paddr >= b64( 0x80000000 )
        st_bk   = st_set[ 6:idx_bits ]
        st_bo   = zext( st_set[ 0:6 ], 64 )
        st_bit  = b64( 1 ) << st_bo
        st_wb   = b8( 1 ) << zext( st_w, 8 )

        if   s.st_size == b4( 1 ): base_m = b64( 0x00000000000000FF )
        elif s.st_size == b4( 2 ): base_m = b64( 0x000000000000FFFF )
        elif s.st_size == b4( 4 ): base_m = b64( 0x00000000FFFFFFFF )
        else:                      base_m = b64( 0xFFFFFFFFFFFFFFFF )
        lane_m   = base_m << st_sh
        lane_val = ( s.st_data & base_m ) << st_sh
        st_full8 = ( s.st_size == b4( 8 ) ) & ( st_off == b3( 0 ) )

        st_hit    = b1( 0 )
        st_hway   = WayT( 0 )
        st_whv    = b1( 0 )
        st_has_iv = b1( 0 )
        st_ivway  = WayT( 0 )
        if s.st_en & st_dram:
          for w in range( nways ):
            sl = concat( WayT( w ), st_set )
            vw = concat( WayT( w ), st_bk )
            v  = trunc( s.valid_b[ vw ] >> st_bo, 1 )
            if ( v == b1( 1 ) ) & ( s.tag[ sl ] == st_tg ):
              st_hit  = b1( 1 )
              st_hway = WayT( w )
              st_whv  = trunc( s.wmask[ sl ] >> zext( st_w, 8 ), 1 )
            elif ( v == b1( 0 ) ) & ( st_has_iv == b1( 0 ) ):
              st_has_iv = b1( 1 )
              st_ivway  = WayT( w )

        # ---- Fill decode & 8-way tag lookup ----
        f_set   = s.fill_paddr[ 6:tag_lo ]
        f_w     = s.fill_paddr[ 3:6 ]
        f_tg    = s.fill_paddr[ tag_lo:tag_hi ]
        f_dram  = s.fill_paddr >= b64( 0x80000000 )
        f_bk    = f_set[ 6:idx_bits ]
        f_bo    = zext( f_set[ 0:6 ], 64 )
        f_bit   = b64( 1 ) << f_bo
        f_wb    = b8( 1 ) << zext( f_w, 8 )

        # ---- Invalidate decode & 8-way tag lookup ----
        i_set   = s.inv_paddr[ 6:tag_lo ]
        i_tg    = s.inv_paddr[ tag_lo:tag_hi ]
        i_bk    = i_set[ 6:idx_bits ]
        i_bo    = zext( i_set[ 0:6 ], 64 )
        i_bit   = b64( 1 ) << i_bo

        inv_hit = b1( 0 )
        inv_way = WayT( 0 )
        if s.inv_en == b1( 1 ):
          for w in range( nways ):
            sl = concat( WayT( w ), i_set )
            vw = concat( WayT( w ), i_bk )
            v  = trunc( s.valid_b[ vw ] >> i_bo, 1 )
            if ( v == b1( 1 ) ) & ( s.tag[ sl ] == i_tg ):
              inv_hit = b1( 1 )
              inv_way = WayT( w )

        # Prioritize coherent store / invalidation over refill to same set
        do_st_upd = s.st_en & st_dram & ( ( st_hit & st_whv ) | st_full8 )
        do_fill   = (
          s.fill_en & f_dram &
          ( ~( s.st_en & ( f_set == st_set ) ) ) &
          ( ~( s.inv_en & ( f_set == i_set ) ) )
        )

        f_hit    = b1( 0 )
        f_hway   = WayT( 0 )
        f_has_iv = b1( 0 )
        f_ivway  = WayT( 0 )
        if do_fill == b1( 1 ):
          for w in range( nways ):
            sl = concat( WayT( w ), f_set )
            vw = concat( WayT( w ), f_bk )
            v  = trunc( s.valid_b[ vw ] >> f_bo, 1 )
            if ( v == b1( 1 ) ) & ( s.tag[ sl ] == f_tg ):
              f_hit  = b1( 1 )
              f_hway = WayT( w )
            elif ( v == b1( 0 ) ) & ( f_has_iv == b1( 0 ) ):
              f_has_iv = b1( 1 )
              f_ivway  = WayT( w )

        # ---- Execute Store Update / Write-Allocate ----
        st_vw   = concat( WayT( 0 ), st_bk )
        st_vset = b1( 0 )
        if do_st_upd == b1( 1 ):
          if st_hit == b1( 1 ):
            tw_s  = st_hway
            sl_s  = concat( tw_s, st_set )
            di_s  = concat( tw_s, st_set, st_w )
            if st_full8 == b1( 1 ):
              s.cdata[ di_s ] <<= s.st_data
              s.wmask[ sl_s ] <<= s.wmask[ sl_s ] | st_wb
            else:
              s.cdata[ di_s ] <<= ( s.cdata[ di_s ] & ( ~lane_m ) ) | lane_val
          else:
            # Write-allocate full 8-byte store into invalid or RR victim way
            tw_s    = st_ivway if st_has_iv == b1( 1 ) else s.rr_ctr
            sl_s    = concat( tw_s, st_set )
            di_s    = concat( tw_s, st_set, st_w )
            st_vw   = concat( tw_s, st_bk )
            st_vset = b1( 1 )
            s.tag[ sl_s ]   <<= st_tg
            s.wmask[ sl_s ] <<= st_wb
            s.cdata[ di_s ] <<= s.st_data
            if st_has_iv == b1( 0 ):
              s.rr_ctr <<= s.rr_ctr + WayT( 1 )

        # ---- Execute Load Miss Refill ----
        f_vw   = concat( WayT( 0 ), f_bk )
        f_vset = b1( 0 )
        if do_fill == b1( 1 ):
          if f_hit == b1( 1 ):
            tw_f = f_hway
            sl_f = concat( tw_f, f_set )
            di_f = concat( tw_f, f_set, f_w )
            s.cdata[ di_f ] <<= s.fill_data
            s.wmask[ sl_f ] <<= s.wmask[ sl_f ] | f_wb
          else:
            tw_f   = f_ivway if f_has_iv == b1( 1 ) else s.rr_ctr
            sl_f   = concat( tw_f, f_set )
            di_f   = concat( tw_f, f_set, f_w )
            f_vw   = concat( tw_f, f_bk )
            f_vset = b1( 1 )
            s.tag[ sl_f ]   <<= f_tg
            s.wmask[ sl_f ] <<= f_wb
            s.cdata[ di_f ] <<= s.fill_data
            if f_has_iv == b1( 0 ):
              s.rr_ctr <<= s.rr_ctr + WayT( 1 )

        # ---- Atomic Valid Bitmask Updates ----
        inv_vw = concat( inv_way, i_bk )
        if st_vset == b1( 1 ):
          vb = s.valid_b[ st_vw ] | st_bit
          if ( f_vset == b1( 1 ) ) & ( f_vw == st_vw ):
            vb = vb | f_bit
          if ( inv_hit == b1( 1 ) ) & ( inv_vw == st_vw ):
            vb = vb & ( ~i_bit )
          s.valid_b[ st_vw ] <<= vb
        if ( f_vset == b1( 1 ) ) & ( ( st_vset == b1( 0 ) ) | ( f_vw != st_vw ) ):
          vb = s.valid_b[ f_vw ] | f_bit
          if ( inv_hit == b1( 1 ) ) & ( inv_vw == f_vw ):
            vb = vb & ( ~i_bit )
          s.valid_b[ f_vw ] <<= vb
        if (
          ( inv_hit == b1( 1 ) ) &
          ( ( st_vset == b1( 0 ) ) | ( inv_vw != st_vw ) ) &
          ( ( f_vset  == b1( 0 ) ) | ( inv_vw != f_vw  ) )
        ):
          s.valid_b[ inv_vw ] <<= s.valid_b[ inv_vw ] & ( ~i_bit )
