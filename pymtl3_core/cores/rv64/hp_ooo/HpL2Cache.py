"""
==========================================================================
HpL2Cache.py
==========================================================================
1.5 MiB 12-Way Set-Associative, 64-Byte Line Private Unified L2 Cache
(Apple M6 Super Core sizing: 2,048 sets x 12 ways x 64 B = 1,536 KiB =
1.5 MiB) for the `hp_ooo` super-core.

Architectural role:
  - Sits transparently inside `HpOooProc` between the 192 KiB L1I /
    128 KiB L1D miss channels and the external 20-port `imem` / `dmem`
    System-on-Chip (SoC) interface — requiring zero changes to the
    pluggable core contract or SoC memory bus.
  - **Dual-Channel Unified Lookup (Instruction + Data)**:
    - *I-Channel (`fe_imem_*` <-> `ext_imem_*`)*: Serves cacheable DRAM
      (`paddr >= 0x8000_0000`) L1I misses directly from the 1.5 MiB L2 in
      1 cycle on L2 hit without touching external `imem`; on L2 miss,
      forwards to `ext_imem` and refills L2 on response.
    - *D-Channel (`lsu_dmem_*` <-> `ext_dmem_*`)*: Serves cacheable DRAM
      L1D load misses (`lsu_dmem_cacheable == 1`) directly from L2 in 1
      cycle on L2 hit; non-cacheable accesses (MMIO, BootROM, Sv39 PTW,
      `LR`/`SC`/`AMO`) bypass cleanly to external `ext_dmem`.
  - **Strict Write-Through Coherence**:
    - Every committed DRAM write on `lsu_dmem` (`WRITE` to `>= 0x8000_0000`)
      writes through to `ext_dmem` AND coherently updates/write-allocates
      the matching 64-byte line in L2 with exact byte-lane masks (so
      subsequent I-channel or D-channel L2 hits never observe stale data).
    - Any DRAM write returning a bus error (`ext_dmem_resp_err == 1`)
      invalidates the corresponding L2 line.
    - `SFENCE.VMA` (`flush_all`) invalidates all 384 valid bitmask words
      in 1 clock cycle (`O(384)`).

PyMTL3 / Verilator design hygiene:
  - Strictly acyclic `val`/`rdy` handshake on both channels (`ext_*_req_val`
    never depends on `ext_*_req_rdy` or `ext_*_resp_val`; L2 hits return
    registered 1-cycle responses via `i_hit_pend` / `d_hit_pend`).
  - All arrays use flat 1D indexing and `<= 64`-bit words (`python_blocks == 0`
    under both `CppCompiledPassGroup` and `RustCompiledPassGroup`, clean
    SystemVerilog + Verilator lint).

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

from pymtl3 import *
from pymtl3.stdlib.mem import MemMsgType

#-------------------------------------------------------------------------
# HpL2Cache
#-------------------------------------------------------------------------

class HpL2Cache( Component ):

  def construct(
    s,
    nsets : int = 2048,
    nways : int = 12,
  ):
    assert nsets >= 128 and ( nsets & ( nsets - 1 ) ) == 0
    assert 1 <= nways <= 16

    idx_bits  = ( nsets - 1 ).bit_length()       # 11 bits for 2048 sets
    nbanks    = nsets // 64                      # 32 banks/way
    nslots    = nsets * nways                    # 24,576 lines (1.5 MiB)
    slot_bits = ( nslots - 1 ).bit_length()      # 15 bits
    nvwords   = nways * nbanks                   # 384 valid words
    assert nvwords >= 8 and ( nvwords % 8 ) == 0
    nv8       = nvwords // 8                     # 48 octs (<= 64 Verilator 5.020 unroll cap)
    nv8_2     = nv8 * 2
    nv8_3     = nv8 * 3
    nv8_4     = nv8 * 4
    nv8_5     = nv8 * 5
    nv8_6     = nv8 * 6
    nv8_7     = nv8 * 7
    vw_bits   = ( nvwords - 1 ).bit_length()     # 9 bits
    ndata     = nslots * 8                       # 196,608 x 8B = 1.5 MiB
    data_bits = ( ndata - 1 ).bit_length()       # 18 bits
    tag_lo    = 6 + idx_bits                     # bit 17 for 2048 sets
    tag_hi    = tag_lo + 32                      # 32-bit tag (covers 49b PA)

    SlotT     = mk_bits( slot_bits )
    VwT       = mk_bits( vw_bits )
    DataT     = mk_bits( data_bits )

    #---------------------------------------------------------------------
    # Interface: Core-Side I/D Channels <-> External SoC I/D Channels
    #---------------------------------------------------------------------

    s.flush_all          = InPort ( Bits1  )

    # Core-side Instruction Channel (from HpFetchFrontend)
    s.fe_imem_req_val    = InPort ( Bits1  )
    s.fe_imem_req_rdy    = OutPort( Bits1  )
    s.fe_imem_req_addr   = InPort ( Bits64 )
    s.fe_imem_req_opaque = InPort ( Bits8  )
    s.fe_imem_resp_val   = OutPort( Bits1  )
    s.fe_imem_resp_opaque= OutPort( Bits8  )
    s.fe_imem_resp_data  = OutPort( Bits64 )
    s.fe_imem_resp_err   = OutPort( Bits1  )

    # External SoC Instruction Channel (to top-level imem)
    s.ext_imem_req_val    = OutPort( Bits1  )
    s.ext_imem_req_rdy    = InPort ( Bits1  )
    s.ext_imem_req_addr   = OutPort( Bits64 )
    s.ext_imem_req_opaque = OutPort( Bits8  )
    s.ext_imem_resp_val   = InPort ( Bits1  )
    s.ext_imem_resp_opaque= InPort ( Bits8  )
    s.ext_imem_resp_data  = InPort ( Bits64 )
    s.ext_imem_resp_err   = InPort ( Bits1  )

    # Core-side Data Channel (from HpLsuUnit)
    s.lsu_dmem_req_val    = InPort ( Bits1  )
    s.lsu_dmem_req_rdy    = OutPort( Bits1  )
    s.lsu_dmem_req_type   = InPort ( Bits4  )
    s.lsu_dmem_req_addr   = InPort ( Bits64 )
    s.lsu_dmem_req_len    = InPort ( Bits3  )
    s.lsu_dmem_req_data   = InPort ( Bits64 )
    s.lsu_dmem_cacheable  = InPort ( Bits1  )
    s.lsu_dmem_resp_val   = OutPort( Bits1  )
    s.lsu_dmem_resp_data  = OutPort( Bits64 )
    s.lsu_dmem_resp_err   = OutPort( Bits1  )

    # External SoC Data Channel (to top-level dmem)
    s.ext_dmem_req_val    = OutPort( Bits1  )
    s.ext_dmem_req_rdy    = InPort ( Bits1  )
    s.ext_dmem_req_type   = OutPort( Bits4  )
    s.ext_dmem_req_addr   = OutPort( Bits64 )
    s.ext_dmem_req_len    = OutPort( Bits3  )
    s.ext_dmem_req_data   = OutPort( Bits64 )
    s.ext_dmem_resp_val   = InPort ( Bits1  )
    s.ext_dmem_resp_data  = InPort ( Bits64 )
    s.ext_dmem_resp_err   = InPort ( Bits1  )

    #---------------------------------------------------------------------
    # 1.5 MiB 12-Way 64-Byte Line Unified Storage Arrays
    #---------------------------------------------------------------------

    s.valid_b = [ Wire( Bits64 ) for _ in range( nvwords ) ]
    s.tag     = [ Wire( Bits32 ) for _ in range( nslots  ) ]
    s.wmask   = [ Wire( Bits8  ) for _ in range( nslots  ) ]
    s.cdata   = [ Wire( Bits64 ) for _ in range( ndata   ) ]
    s.rr_ctr  = Wire( Bits4 )

    # Registered 1-cycle hit response & miss refill tracking state
    s.i_hit_pend   = Wire( Bits1  )
    s.i_hit_data   = Wire( Bits64 )
    s.i_hit_opq    = Wire( Bits8  )
    s.i_miss_pend  = Wire( Bits1  )
    s.i_miss_addr  = Wire( Bits64 )
    s.i_miss_cache = Wire( Bits1  )

    s.d_hit_pend   = Wire( Bits1  )
    s.d_hit_data   = Wire( Bits64 )
    s.d_miss_pend  = Wire( Bits1  )
    s.d_miss_addr  = Wire( Bits64 )
    s.d_miss_cache = Wire( Bits1  )
    s.d_miss_is_wr = Wire( Bits1  )

    # Internal lookup wires (Layer 1 -> Layer 2)
    s.i_l2_hit_w   = Wire( Bits1  )
    s.i_l2_data_w  = Wire( Bits64 )
    s.d_l2_hit_w   = Wire( Bits1  )
    s.d_l2_data_w  = Wire( Bits64 )

    #---------------------------------------------------------------------
    # 1. Pure Registered Dual-Channel 12-Way Lookup (Acyclic)
    #---------------------------------------------------------------------

    @update
    def up_l2_lookup():
      # --- Instruction miss probe ---
      i_pa   = s.fe_imem_req_addr
      i_dram = i_pa >= b64( 0x80000000 )
      i_set  = i_pa[ 6:tag_lo ]
      i_w    = i_pa[ 3:6 ]
      i_tg   = i_pa[ tag_lo:tag_hi ]
      i_bo   = zext( i_set[ 0:6 ], 64 )
      i_bk   = i_set[ 6:idx_bits ]

      i_hit  = b1( 0 )
      i_db   = DataT( 0 )
      if s.fe_imem_req_val & i_dram & ( ~s.i_hit_pend ) & ( ~s.i_miss_pend ):
        for w in range( nways ):
          sl = zext( i_set, slot_bits ) + SlotT( w * nsets )
          vw = zext( i_bk, vw_bits ) + VwT( w * nbanks )
          v  = trunc( s.valid_b[ vw ] >> i_bo, 1 )
          wv = trunc( s.wmask[ sl ] >> zext( i_w, 8 ), 1 )
          if ( v == b1( 1 ) ) & ( wv == b1( 1 ) ) & ( s.tag[ sl ] == i_tg ):
            i_hit = b1( 1 )
            i_db  = DataT( w * nsets * 8 )

      i_didx = i_db + zext( concat( i_set, i_w ), data_bits )
      s.i_l2_hit_w  @= i_hit
      s.i_l2_data_w @= s.cdata[ i_didx ]

      # --- Data miss probe (cacheable DRAM loads only) ---
      d_pa   = s.lsu_dmem_req_addr
      d_dram = d_pa >= b64( 0x80000000 )
      d_isrd = s.lsu_dmem_req_type == b4( MemMsgType.READ )
      d_set  = d_pa[ 6:tag_lo ]
      d_w    = d_pa[ 3:6 ]
      d_tg   = d_pa[ tag_lo:tag_hi ]
      d_bo   = zext( d_set[ 0:6 ], 64 )
      d_bk   = d_set[ 6:idx_bits ]

      d_hit  = b1( 0 )
      d_db   = DataT( 0 )
      if (
        s.lsu_dmem_req_val & s.lsu_dmem_cacheable & d_dram & d_isrd &
        ( ~s.d_hit_pend ) & ( ~s.d_miss_pend )
      ):
        for w in range( nways ):
          sl = zext( d_set, slot_bits ) + SlotT( w * nsets )
          vw = zext( d_bk, vw_bits ) + VwT( w * nbanks )
          v  = trunc( s.valid_b[ vw ] >> d_bo, 1 )
          wv = trunc( s.wmask[ sl ] >> zext( d_w, 8 ), 1 )
          if ( v == b1( 1 ) ) & ( wv == b1( 1 ) ) & ( s.tag[ sl ] == d_tg ):
            d_hit = b1( 1 )
            d_db  = DataT( w * nsets * 8 )

      d_didx = d_db + zext( concat( d_set, d_w ), data_bits )
      s.d_l2_hit_w  @= d_hit
      s.d_l2_data_w @= s.cdata[ d_didx ]

    #---------------------------------------------------------------------
    # 2. Request Forwarding (Strictly Independent of ext_*_req_rdy)
    #---------------------------------------------------------------------

    @update
    def up_l2_req():
      # Instruction channel: bypass external imem on L2 hit; gate on ~i_miss_pend
      # so multi-cycle external memory never overwrites an in-flight miss addr.
      s.ext_imem_req_val    @= (
        s.fe_imem_req_val & ( ~s.i_l2_hit_w ) & ( ~s.i_hit_pend ) & ( ~s.i_miss_pend )
      )
      s.ext_imem_req_addr   @= s.fe_imem_req_addr
      s.ext_imem_req_opaque @= s.fe_imem_req_opaque

      # Data channel: bypass external dmem on cacheable load L2 hit
      s.ext_dmem_req_val    @= (
        s.lsu_dmem_req_val & ( ~s.d_l2_hit_w ) & ( ~s.d_hit_pend )
      )
      s.ext_dmem_req_type   @= s.lsu_dmem_req_type
      s.ext_dmem_req_addr   @= s.lsu_dmem_req_addr
      s.ext_dmem_req_len    @= s.lsu_dmem_req_len
      s.ext_dmem_req_data   @= s.lsu_dmem_req_data

    #---------------------------------------------------------------------
    # 3. Ready & Response Muxing (1-Cycle Registered Hit vs. External Resp)
    #---------------------------------------------------------------------

    @update
    def up_l2_resp():
      s.fe_imem_req_rdy     @= (
        b1( 0 ) if ( s.i_hit_pend | s.i_miss_pend ) == b1( 1 )
        else ( b1( 1 ) if s.i_l2_hit_w == b1( 1 ) else s.ext_imem_req_rdy )
      )
      if s.i_hit_pend == b1( 1 ):
        s.fe_imem_resp_val    @= b1( 1 )
        s.fe_imem_resp_opaque @= s.i_hit_opq
        s.fe_imem_resp_data   @= s.i_hit_data
        s.fe_imem_resp_err    @= b1( 0 )
      else:
        s.fe_imem_resp_val    @= s.ext_imem_resp_val
        s.fe_imem_resp_opaque @= s.ext_imem_resp_opaque
        s.fe_imem_resp_data   @= s.ext_imem_resp_data
        s.fe_imem_resp_err    @= s.ext_imem_resp_err

      s.lsu_dmem_req_rdy    @= (
        b1( 0 ) if s.d_hit_pend == b1( 1 )
        else ( b1( 1 ) if s.d_l2_hit_w == b1( 1 ) else s.ext_dmem_req_rdy )
      )
      if s.d_hit_pend == b1( 1 ):
        s.lsu_dmem_resp_val  @= b1( 1 )
        s.lsu_dmem_resp_data @= s.d_hit_data
        s.lsu_dmem_resp_err  @= b1( 0 )
      else:
        s.lsu_dmem_resp_val  @= s.ext_dmem_resp_val
        s.lsu_dmem_resp_data @= s.ext_dmem_resp_data
        s.lsu_dmem_resp_err  @= s.ext_dmem_resp_err

    #---------------------------------------------------------------------
    # 4. Sequential 12-Way Refill, Coherent Write-Through & 1-Cycle Flush
    #---------------------------------------------------------------------

    @update_ff
    def up_l2_ff():
      if s.reset | s.flush_all:
        # 8-way unrolled flush loop (<= 48 iters) stays within Verilator 5.020 (64) & Cranelift unroll limits
        for b in range( nv8 ):
          s.valid_b[ b ]         <<= b64( 0 )
          s.valid_b[ b + nv8 ]   <<= b64( 0 )
          s.valid_b[ b + nv8_2 ] <<= b64( 0 )
          s.valid_b[ b + nv8_3 ] <<= b64( 0 )
          s.valid_b[ b + nv8_4 ] <<= b64( 0 )
          s.valid_b[ b + nv8_5 ] <<= b64( 0 )
          s.valid_b[ b + nv8_6 ] <<= b64( 0 )
          s.valid_b[ b + nv8_7 ] <<= b64( 0 )
        if s.reset:
          s.i_hit_pend   <<= b1( 0 )
          s.i_hit_data   <<= b64( 0 )
          s.i_hit_opq    <<= b8( 0 )
          s.i_miss_pend  <<= b1( 0 )
          s.i_miss_addr  <<= b64( 0 )
          s.i_miss_cache <<= b1( 0 )
          s.d_hit_pend   <<= b1( 0 )
          s.d_hit_data   <<= b64( 0 )
          s.d_miss_pend  <<= b1( 0 )
          s.d_miss_addr  <<= b64( 0 )
          s.d_miss_cache <<= b1( 0 )
          s.d_miss_is_wr <<= b1( 0 )
          s.rr_ctr       <<= b4( 0 )
        else:
          # Preserve in-flight hit/miss handshake across SFENCE.VMA / FENCE.I flush,
          # while clearing miss-cacheable flags so pre-flush in-flight responses
          # cannot refill L2 with stale instructions or data after the flush.
          s.i_hit_pend   <<= b1( 0 )
          s.i_miss_cache <<= b1( 0 )
          if s.i_miss_pend & s.ext_imem_resp_val:
            s.i_miss_pend <<= b1( 0 )
          s.d_hit_pend   <<= b1( 0 )
          s.d_miss_cache <<= b1( 0 )
          if s.d_miss_pend & s.ext_dmem_resp_val:
            s.d_miss_pend <<= b1( 0 )
      else:
        # ---- Track I-channel hit & miss pipeline ----
        i_ext_fire = s.ext_imem_req_val & s.ext_imem_req_rdy
        d_ext_fire = s.ext_dmem_req_val & s.ext_dmem_req_rdy
        d_is_wr    = s.lsu_dmem_req_type == b4( MemMsgType.WRITE )
        d_wr_fire  = d_ext_fire & d_is_wr & ( s.lsu_dmem_req_addr >= b64( 0x80000000 ) )
        i_resp_ok  = s.i_miss_pend & s.ext_imem_resp_val & ( ~s.ext_imem_resp_err )

        # Prevent stale I-refill if a committed store writes the same 64B line
        wr_hits_imiss = (
          d_wr_fire & s.i_miss_pend &
          ( s.lsu_dmem_req_addr[ 6:64 ] == s.i_miss_addr[ 6:64 ] )
        )
        wr_hits_ifire = (
          d_wr_fire & i_ext_fire &
          ( s.lsu_dmem_req_addr[ 6:64 ] == s.fe_imem_req_addr[ 6:64 ] )
        )

        s.i_hit_pend <<= b1( 0 )
        if s.i_miss_pend & s.ext_imem_resp_val:
          s.i_miss_pend <<= b1( 0 )
        if wr_hits_imiss == b1( 1 ):
          s.i_miss_cache <<= b1( 0 )

        if s.fe_imem_req_val & s.i_l2_hit_w & ( ~s.i_hit_pend ):
          s.i_hit_pend <<= b1( 1 )
          s.i_hit_data <<= s.i_l2_data_w
          s.i_hit_opq  <<= s.fe_imem_req_opaque
        elif i_ext_fire == b1( 1 ):
          s.i_miss_pend  <<= b1( 1 )
          s.i_miss_addr  <<= s.fe_imem_req_addr
          s.i_miss_cache <<= (
            b1( 1 )
            if ( ( s.fe_imem_req_addr >= b64( 0x80000000 ) ) & ( ~wr_hits_ifire ) )
            else b1( 0 )
          )

        # ---- Track D-channel hit, miss & write-through pipeline ----
        d_resp_ok  = (
          s.d_miss_pend & s.ext_dmem_resp_val &
          ( ~s.ext_dmem_resp_err ) & ( ~s.d_miss_is_wr ) & s.d_miss_cache
        )
        d_wr_err   = (
          s.d_miss_pend & s.ext_dmem_resp_val &
          s.ext_dmem_resp_err & s.d_miss_is_wr
        )

        s.d_hit_pend <<= b1( 0 )
        if s.d_miss_pend & s.ext_dmem_resp_val:
          s.d_miss_pend <<= b1( 0 )

        if s.lsu_dmem_req_val & s.d_l2_hit_w & ( ~s.d_hit_pend ):
          s.d_hit_pend <<= b1( 1 )
          s.d_hit_data <<= s.d_l2_data_w
        elif d_ext_fire == b1( 1 ):
          s.d_miss_pend  <<= b1( 1 )
          s.d_miss_addr  <<= s.lsu_dmem_req_addr
          s.d_miss_cache <<= (
            s.lsu_dmem_cacheable if s.lsu_dmem_req_addr >= b64( 0x80000000 )
            else b1( 0 )
          )
          s.d_miss_is_wr <<= d_is_wr

        # ---- Single Arbitrated L2 Array Write Port (Priority: WrErr > Store > DFill > IFill) ----
        # Strict coherence: committed DRAM writes & write errors always take top priority.
        if d_wr_err == b1( 1 ):
          # Invalidate line on DRAM write bus error
          e_set = s.d_miss_addr[ 6:tag_lo ]
          e_tg  = s.d_miss_addr[ tag_lo:tag_hi ]
          e_bk  = e_set[ 6:idx_bits ]
          e_bo  = zext( e_set[ 0:6 ], 64 )
          e_bit = b64( 1 ) << e_bo
          for w in range( nways ):
            sl = zext( e_set, slot_bits ) + SlotT( w * nsets )
            vw = zext( e_bk, vw_bits ) + VwT( w * nbanks )
            v  = trunc( s.valid_b[ vw ] >> e_bo, 1 )
            if ( v == b1( 1 ) ) & ( s.tag[ sl ] == e_tg ):
              s.valid_b[ vw ] <<= s.valid_b[ vw ] & ( ~e_bit )
        elif d_wr_fire == b1( 1 ):
          # Coherent write-through update (1/2/4/8 B) or write-allocate (aligned 8 B)
          w_pa  = s.lsu_dmem_req_addr
          w_set = w_pa[ 6:tag_lo ]
          w_w   = w_pa[ 3:6 ]
          w_tg  = w_pa[ tag_lo:tag_hi ]
          w_off = w_pa[ 0:3 ]
          w_sh  = zext( w_off, 64 ) << b64( 3 )
          w_bk  = w_set[ 6:idx_bits ]
          w_bo  = zext( w_set[ 0:6 ], 64 )
          w_bit = b64( 1 ) << w_bo
          w_wb  = b8( 1 ) << zext( w_w, 8 )
          w_len = s.lsu_dmem_req_len

          if   w_len == b3( 1 ): bm = b64( 0x00000000000000FF )
          elif w_len == b3( 2 ): bm = b64( 0x000000000000FFFF )
          elif w_len == b3( 4 ): bm = b64( 0x00000000FFFFFFFF )
          else:                  bm = b64( 0xFFFFFFFFFFFFFFFF )
          lm    = bm << w_sh
          lv    = ( s.lsu_dmem_req_data & bm ) << w_sh
          full8 = ( w_len == b3( 0 ) ) & ( w_off == b3( 0 ) )

          wh    = b1( 0 ); whw = b4( 0 ); whv = b1( 0 )
          wiv   = b1( 0 ); wivw = b4( 0 )
          for w in range( nways ):
            sl = zext( w_set, slot_bits ) + SlotT( w * nsets )
            vw = zext( w_bk, vw_bits ) + VwT( w * nbanks )
            v  = trunc( s.valid_b[ vw ] >> w_bo, 1 )
            if ( v == b1( 1 ) ) & ( s.tag[ sl ] == w_tg ):
              wh  = b1( 1 ); whw = b4( w )
              whv = trunc( s.wmask[ sl ] >> zext( w_w, 8 ), 1 )
            elif ( v == b1( 0 ) ) & ( wiv == b1( 0 ) ):
              wiv = b1( 1 ); wivw = b4( w )

          if wh == b1( 1 ):
            t_sl = zext( w_set, slot_bits )
            t_di = zext( concat( w_set, w_w ), data_bits )
            for w in range( nways ):
              if whw == b4( w ):
                t_sl = zext( w_set, slot_bits ) + SlotT( w * nsets )
                t_di = zext( concat( w_set, w_w ), data_bits ) + DataT( w * nsets * 8 )
            if full8 == b1( 1 ):
              s.cdata[ t_di ] <<= s.lsu_dmem_req_data
              s.wmask[ t_sl ] <<= s.wmask[ t_sl ] | w_wb
            elif whv == b1( 1 ):
              s.cdata[ t_di ] <<= ( s.cdata[ t_di ] & ( ~lm ) ) | lv
          elif full8 == b1( 1 ):
            tw   = wivw if wiv == b1( 1 ) else s.rr_ctr
            t_sl = zext( w_set, slot_bits )
            t_di = zext( concat( w_set, w_w ), data_bits )
            t_vw = zext( w_bk, vw_bits )
            for w in range( nways ):
              if tw == b4( w ):
                t_sl = zext( w_set, slot_bits ) + SlotT( w * nsets )
                t_di = zext( concat( w_set, w_w ), data_bits ) + DataT( w * nsets * 8 )
                t_vw = zext( w_bk, vw_bits ) + VwT( w * nbanks )
            s.tag[ t_sl ]     <<= w_tg
            s.wmask[ t_sl ]   <<= w_wb
            s.cdata[ t_di ]   <<= s.lsu_dmem_req_data
            s.valid_b[ t_vw ] <<= s.valid_b[ t_vw ] | w_bit
            if wiv == b1( 0 ):
              nxt = b4( 0 ) if s.rr_ctr == b4( nways - 1 ) else ( s.rr_ctr + b4( 1 ) )
              s.rr_ctr <<= nxt
        elif ( d_resp_ok == b1( 1 ) ) | ( ( i_resp_ok == b1( 1 ) ) & s.i_miss_cache ):
          # Refill L2 from returning D-miss or I-miss DRAM response
          use_d = d_resp_ok
          f_pa  = s.d_miss_addr if use_d == b1( 1 ) else s.i_miss_addr
          f_dat = s.ext_dmem_resp_data if use_d == b1( 1 ) else s.ext_imem_resp_data
          f_set = f_pa[ 6:tag_lo ]
          f_w   = f_pa[ 3:6 ]
          f_tg  = f_pa[ tag_lo:tag_hi ]
          f_bk  = f_set[ 6:idx_bits ]
          f_bo  = zext( f_set[ 0:6 ], 64 )
          f_bit = b64( 1 ) << f_bo
          f_wb  = b8( 1 ) << zext( f_w, 8 )

          fh  = b1( 0 ); fhw = b4( 0 )
          fiv = b1( 0 ); fivw = b4( 0 )
          for w in range( nways ):
            sl = zext( f_set, slot_bits ) + SlotT( w * nsets )
            vw = zext( f_bk, vw_bits ) + VwT( w * nbanks )
            v  = trunc( s.valid_b[ vw ] >> f_bo, 1 )
            if ( v == b1( 1 ) ) & ( s.tag[ sl ] == f_tg ):
              fh  = b1( 1 ); fhw = b4( w )
            elif ( v == b1( 0 ) ) & ( fiv == b1( 0 ) ):
              fiv = b1( 1 ); fivw = b4( w )

          if fh == b1( 1 ):
            tw = fhw
          elif fiv == b1( 1 ):
            tw = fivw
          else:
            tw = s.rr_ctr

          t_sl = zext( f_set, slot_bits )
          t_di = zext( concat( f_set, f_w ), data_bits )
          t_vw = zext( f_bk, vw_bits )
          for w in range( nways ):
            if tw == b4( w ):
              t_sl = zext( f_set, slot_bits ) + SlotT( w * nsets )
              t_di = zext( concat( f_set, f_w ), data_bits ) + DataT( w * nsets * 8 )
              t_vw = zext( f_bk, vw_bits ) + VwT( w * nbanks )

          s.tag[ t_sl ]     <<= f_tg
          s.cdata[ t_di ]   <<= f_dat
          if fh == b1( 1 ):
            s.wmask[ t_sl ] <<= s.wmask[ t_sl ] | f_wb
          else:
            s.wmask[ t_sl ]   <<= f_wb
            s.valid_b[ t_vw ] <<= s.valid_b[ t_vw ] | f_bit
            if fiv == b1( 0 ):
              nxt = b4( 0 ) if s.rr_ctr == b4( nways - 1 ) else ( s.rr_ctr + b4( 1 ) )
              s.rr_ctr <<= nxt
