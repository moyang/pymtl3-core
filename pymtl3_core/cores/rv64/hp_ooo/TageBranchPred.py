"""
==========================================================================
TageBranchPred.py
==========================================================================
State-of-the-art superscalar branch predictor for `hp_ooo` (Apple M-series
/ ARM Neoverse V-series front-end class), combining five cooperating
hardware prediction structures:

  1. **4-Table Geometric TAGE Conditional Predictor (24-bit GHR)**:
     - `T0` (Base Bimodal): 128-entry x 2-bit saturating counters indexed
       by `PC[1:8]`.
     - `T1` (`L = 4` short history): 64-entry tagged table (`idx = PC[1:7]
       ^ GHR[0:6]`, 8-bit tag, 3-bit signed counter, 2-bit usefulness `u`).
     - `T2` (`L = 12` medium history): 64-entry tagged table (`idx` and
       8-bit `tag` use folded XOR hashes of `GHR[0:12]`).
     - `T3` (`L = 24` long history): 64-entry tagged table (`idx` and
       8-bit `tag` use folded XOR hashes of `GHR[0:24]`).
     - Provider selection picks the longest-history hitting tagged table;
       when the provider is a newly allocated weak entry (`cnt == 3` or
       `cnt == 4` and `u == 0`), falls back to the alternate provider
       (`altpred`) to eliminate cold-allocation mispredicts.
     - Commit training updates provider counter, updates `u` when provider
       and alternate disagree, allocates into a longer-history table on
       misprediction, and periodically ages `u` bits.

  2. **16-Entry Hardware Loop Predictor (`LoopPred`)**:
     - Tracks counted loop trip counts (`past_iter`, 10-bit; `curr_iter`,
       10-bit; `conf`, 3-bit; `tag`, 10-bit). Once a branch completes the
       identical trip count >= 3 times, overrides TAGE on the exact exit
       iteration (`curr_iter == past_iter`) to predict NOT-TAKEN — removing
       loop-exit mispredictions across `matmul`, `daxpy`, `qsort`, and
       `CoreMark`.

  3. **128-Entry 2-Way Set-Associative BTB (`64 sets x 2 ways`)**:
     - Stores 48-bit tag (`PC[7:55]`), 64-bit target, 2-bit branch type
       (`BTB_COND`, `BTB_JMP`, `BTB_CALL`, `BTB_RET`), and per-set 1-bit
       LRU replacement.

  4. **32-Entry History-Indexed Indirect BTB (`iBTB`)**:
     - Indexed by `PC[1:6] ^ GHR[0:5]` with 16-bit tag and 64-bit target,
       predicting polymorphic `JALR` targets (C++ vtables, Linux function
       pointers, CoreMark FSM switch jump tables).

  5. **16-Entry Checkpointed Return Address Stack (`RAS`)**:
     - 4-bit stack pointer (`ras_sp`) chained speculatively across all `W`
       (default 10) fetch lanes and restored in 1 cycle on misprediction.

Metadata packing (`pred_meta`, `Bits12`) carried per branch through ROB:
  - `[1:0]`  provider ID (`0=T0`, `1=T1`, `2=T2`, `3=T3`)
  - `[2:2]`  `alt_taken` (alternate prediction direction)
  - `[3:3]`  `provider_taken` (raw TAGE provider direction)
  - `[4:4]`  `used_loop` (loop predictor overrode TAGE)
  - `[5:5]`  `used_ibtb` (indirect BTB supplied target)
  - `[9:6]`  `loop_idx` (4-bit loop table index)
  - `[11:10]` reserved / provider weak flag

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

from pymtl3 import *

from ....isa.defs import BTB_CALL, BTB_COND, BTB_JMP, BTB_RET

#-------------------------------------------------------------------------
# TageBranchPred
#-------------------------------------------------------------------------

class TageBranchPred( Component ):

  def construct(
    s,
    npred : int = 10,
    nupd  : int = 10,
  ):
    assert 1 <= npred <= 12
    assert 1 <= nupd  <= 12

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    # Combinational W-wide chained prediction ports (0..npred-1)
    s.pred_valid    = [ InPort ( Bits1  ) for _ in range( npred ) ]
    s.pred_pc       = [ InPort ( Bits64 ) for _ in range( npred ) ]
    s.pred_ilen     = [ InPort ( Bits64 ) for _ in range( npred ) ]

    s.pred_hit      = [ OutPort( Bits1  ) for _ in range( npred ) ]
    s.pred_type     = [ OutPort( Bits2  ) for _ in range( npred ) ]
    s.pred_taken    = [ OutPort( Bits1  ) for _ in range( npred ) ]
    s.pred_target   = [ OutPort( Bits64 ) for _ in range( npred ) ]
    s.pred_ghr_snap = [ OutPort( Bits24 ) for _ in range( npred ) ]
    s.pred_rsp_snap = [ OutPort( Bits4  ) for _ in range( npred ) ]
    s.pred_meta     = [ OutPort( Bits12 ) for _ in range( npred ) ]

    s.pred_cnt      = OutPort( Bits4  )
    s.pred_next_pc  = OutPort( Bits64 )
    s.ghr_out       = OutPort( Bits24 )
    s.ras_sp_out    = OutPort( Bits4  )

    # Commit speculative GHR/RAS updates from current fetch bundle
    s.spec_en       = InPort ( Bits1  )

    # Commit-time training ports (0..nupd-1)
    s.upd_en        = [ InPort ( Bits1  ) for _ in range( nupd ) ]
    s.upd_pc        = [ InPort ( Bits64 ) for _ in range( nupd ) ]
    s.upd_is_br     = [ InPort ( Bits1  ) for _ in range( nupd ) ]
    s.upd_is_jalr   = [ InPort ( Bits1  ) for _ in range( nupd ) ]
    s.upd_taken     = [ InPort ( Bits1  ) for _ in range( nupd ) ]
    s.upd_target    = [ InPort ( Bits64 ) for _ in range( nupd ) ]
    s.upd_br_type   = [ InPort ( Bits2  ) for _ in range( nupd ) ]
    s.upd_ghr       = [ InPort ( Bits24 ) for _ in range( nupd ) ]
    s.upd_meta      = [ InPort ( Bits12 ) for _ in range( nupd ) ]
    s.upd_mispred   = [ InPort ( Bits1  ) for _ in range( nupd ) ]

    # Exact 1-cycle GHR & RAS recovery on branch misprediction (beats spec_en)
    s.restore_en      = InPort( Bits1  )
    s.restore_is_br   = InPort( Bits1  )
    s.restore_taken   = InPort( Bits1  )
    s.restore_br_type = InPort( Bits2  )
    s.restore_ghr     = InPort( Bits24 )
    s.restore_ras_sp  = InPort( Bits4  )
    s.restore_link    = InPort( Bits64 )

    #---------------------------------------------------------------------
    # Predictor Storage Tables
    #---------------------------------------------------------------------

    # 2-way Set-Associative BTB (64 sets x 2 ways = 128 entries)
    s.btb_v0    = Wire( Bits64 )
    s.btb_v1    = Wire( Bits64 )
    s.btb_ind0  = Wire( Bits64 )   # 1 -> indirect JALR entry (eligible for iBTB)
    s.btb_ind1  = Wire( Bits64 )
    s.btb_lru   = Wire( Bits64 )   # 0 -> way 0 is LRU, 1 -> way 1 is LRU
    s.btb_tag0  = [ Wire( Bits48 ) for _ in range( 64 ) ]
    s.btb_tag1  = [ Wire( Bits48 ) for _ in range( 64 ) ]
    s.btb_tgt0  = [ Wire( Bits64 ) for _ in range( 64 ) ]
    s.btb_tgt1  = [ Wire( Bits64 ) for _ in range( 64 ) ]
    s.btb_typ0  = [ Wire( Bits2  ) for _ in range( 64 ) ]
    s.btb_typ1  = [ Wire( Bits2  ) for _ in range( 64 ) ]

    # 32-entry History-Indexed Indirect BTB (iBTB)
    s.ibtb_v    = Wire( Bits32 )
    s.ibtb_tag  = [ Wire( Bits16 ) for _ in range( 32 ) ]
    s.ibtb_tgt  = [ Wire( Bits64 ) for _ in range( 32 ) ]

    # T0: 128-entry 2-bit Base Bimodal Table
    s.t0_cnt    = [ Wire( Bits2  ) for _ in range( 128 ) ]

    # T1 (L=4), T2 (L=12), T3 (L=24): 64-entry Tagged Geometric Tables
    s.t1_tag    = [ Wire( Bits8  ) for _ in range( 64 ) ]
    s.t1_cnt    = [ Wire( Bits3  ) for _ in range( 64 ) ]
    s.t1_u      = [ Wire( Bits2  ) for _ in range( 64 ) ]

    s.t2_tag    = [ Wire( Bits8  ) for _ in range( 64 ) ]
    s.t2_cnt    = [ Wire( Bits3  ) for _ in range( 64 ) ]
    s.t2_u      = [ Wire( Bits2  ) for _ in range( 64 ) ]

    s.t3_tag    = [ Wire( Bits8  ) for _ in range( 64 ) ]
    s.t3_cnt    = [ Wire( Bits3  ) for _ in range( 64 ) ]
    s.t3_u      = [ Wire( Bits2  ) for _ in range( 64 ) ]

    # 16-entry Hardware Loop Predictor
    s.lp_valid  = Wire( Bits16 )
    s.lp_tag    = [ Wire( Bits10 ) for _ in range( 16 ) ]
    s.lp_past   = [ Wire( Bits10 ) for _ in range( 16 ) ]
    s.lp_curr   = [ Wire( Bits10 ) for _ in range( 16 ) ]
    s.lp_conf   = [ Wire( Bits3  ) for _ in range( 16 ) ]

    # 24-bit GHR, 16-entry RAS, and periodic TAGE usefulness aging counter
    s.ghr       = Wire( Bits24 )
    s.ras       = [ Wire( Bits64 ) for _ in range( 16 ) ]
    s.ras_sp    = Wire( Bits4  )
    s.age_cnt   = Wire( Bits12 )

    # Speculative update wires from up_predict -> up_bpu_ff
    s.next_ghr_w      = Wire( Bits24 )
    s.next_rsp_w      = Wire( Bits4  )
    s.ras_push_en_w   = Wire( Bits1  )
    s.ras_push_idx_w  = Wire( Bits4  )
    s.ras_push_addr_w = Wire( Bits64 )

    # Combinational Loop Predictor multi-commit next-state wires
    s.lp_valid_nxt_w  = Wire( Bits16 )
    s.lp_tag_nxt_w    = [ Wire( Bits10 ) for _ in range( 16 ) ]
    s.lp_past_nxt_w   = [ Wire( Bits10 ) for _ in range( 16 ) ]
    s.lp_curr_nxt_w   = [ Wire( Bits10 ) for _ in range( 16 ) ]
    s.lp_conf_nxt_w   = [ Wire( Bits3  ) for _ in range( 16 ) ]

    #---------------------------------------------------------------------
    # 0. Layer-0 Registered History Outputs (Acyclic)
    #---------------------------------------------------------------------

    @update
    def up_hist_out():
      s.ghr_out    @= s.ghr
      s.ras_sp_out @= s.ras_sp

    #---------------------------------------------------------------------
    # 1. Combinational W-Wide Chained TAGE + Loop + 2-Way BTB + iBTB + RAS
    #---------------------------------------------------------------------

    @update
    def up_predict():
      cur_ghr  = s.ghr
      cur_rsp  = s.ras_sp
      cur_pc   = s.pred_pc[ 0 ]
      cnt      = b4( 0 )
      stop     = b1( 0 )
      rp_en    = b1( 0 )
      rp_idx   = b4( 0 )
      rp_addr  = b64( 0 )

      for k in range( npred ):
        pc_k   = s.pred_pc[ k ]
        ilen_k = s.pred_ilen[ k ]
        seq_pc = pc_k + ilen_k

        # 2-way Set-Associative BTB lookup
        bidx   = pc_k[ 1:7 ]
        btag   = pc_k[ 7:55 ]
        v0     = trunc( s.btb_v0 >> zext( bidx, 64 ), 1 )
        v1     = trunc( s.btb_v1 >> zext( bidx, 64 ), 1 )
        hit0   = ( v0 == b1( 1 ) ) & ( s.btb_tag0[ bidx ] == btag )
        hit1   = ( v1 == b1( 1 ) ) & ( s.btb_tag1[ bidx ] == btag )
        bhit   = hit0 | hit1
        btp    = s.btb_typ0[ bidx ] if hit0 == b1( 1 ) else s.btb_typ1[ bidx ]
        btgt   = s.btb_tgt0[ bidx ] if hit0 == b1( 1 ) else s.btb_tgt1[ bidx ]
        ind0   = trunc( s.btb_ind0 >> zext( bidx, 64 ), 1 )
        ind1   = trunc( s.btb_ind1 >> zext( bidx, 64 ), 1 )
        bind   = ind0 if hit0 == b1( 1 ) else ind1

        # History-Indexed Indirect BTB (iBTB) lookup
        iidx   = pc_k[ 1:6 ] ^ cur_ghr[ 0:5 ]
        itag   = pc_k[ 6:22 ]
        iv     = trunc( s.ibtb_v >> zext( iidx, 32 ), 1 )
        ihit   = ( iv == b1( 1 ) ) & ( s.ibtb_tag[ iidx ] == itag )
        itgt   = s.ibtb_tgt[ iidx ]

        # 4-Table Geometric TAGE lookup (T0 bimodal + T1/T2/T3 tagged)
        t0_idx = pc_k[ 1:8 ]
        t0_p   = s.t0_cnt[ t0_idx ][ 1:2 ]

        # Geometric folded XOR indices (6b) and tags (8b)
        h1_i   = pc_k[ 1:7 ] ^ concat( b2( 0 ), cur_ghr[ 0:4 ] )
        h1_t   = pc_k[ 7:15 ] ^ concat( b4( 0 ), cur_ghr[ 0:4 ] )
        t1_h   = s.t1_tag[ h1_i ] == h1_t
        t1_c   = s.t1_cnt[ h1_i ]
        t1_u   = s.t1_u[ h1_i ]

        h2_i   = pc_k[ 1:7 ] ^ cur_ghr[ 0:6 ] ^ cur_ghr[ 6:12 ]
        h2_t   = pc_k[ 7:15 ] ^ cur_ghr[ 0:8 ] ^ concat( b4( 0 ), cur_ghr[ 8:12 ] )
        t2_h   = s.t2_tag[ h2_i ] == h2_t
        t2_c   = s.t2_cnt[ h2_i ]
        t2_u   = s.t2_u[ h2_i ]

        h3_i   = pc_k[ 1:7 ] ^ cur_ghr[ 0:6 ] ^ cur_ghr[ 6:12 ] ^ cur_ghr[ 12:18 ] ^ cur_ghr[ 18:24 ]
        h3_t   = pc_k[ 7:15 ] ^ cur_ghr[ 0:8 ] ^ cur_ghr[ 8:16 ] ^ cur_ghr[ 16:24 ]
        t3_h   = s.t3_tag[ h3_i ] == h3_t
        t3_c   = s.t3_cnt[ h3_i ]
        t3_u   = s.t3_u[ h3_i ]

        # Provider & alternate-provider arbitration (longest history wins)
        prov_id   = b2( 0 )
        prov_tkn  = t0_p
        alt_tkn   = t0_p
        prov_weak = b1( 0 )

        if t1_h == b1( 1 ):
          alt_tkn   = prov_tkn
          prov_id   = b2( 1 )
          prov_tkn  = t1_c[ 2:3 ]
          prov_weak = ( t1_u == b2( 0 ) ) & ( ( t1_c == b3( 3 ) ) | ( t1_c == b3( 4 ) ) )
        if t2_h == b1( 1 ):
          alt_tkn   = prov_tkn
          prov_id   = b2( 2 )
          prov_tkn  = t2_c[ 2:3 ]
          prov_weak = ( t2_u == b2( 0 ) ) & ( ( t2_c == b3( 3 ) ) | ( t2_c == b3( 4 ) ) )
        if t3_h == b1( 1 ):
          alt_tkn   = prov_tkn
          prov_id   = b2( 3 )
          prov_tkn  = t3_c[ 2:3 ]
          prov_weak = ( t3_u == b2( 0 ) ) & ( ( t3_c == b3( 3 ) ) | ( t3_c == b3( 4 ) ) )

        tage_tkn = alt_tkn if prov_weak == b1( 1 ) else prov_tkn

        # 16-entry Hardware Loop Predictor override check
        lp_idx    = pc_k[ 1:5 ]
        lp_t      = pc_k[ 5:15 ]
        lp_v      = trunc( s.lp_valid >> zext( lp_idx, 16 ), 1 )
        lp_hit    = ( lp_v == b1( 1 ) ) & ( s.lp_tag[ lp_idx ] == lp_t ) & ( s.lp_conf[ lp_idx ] >= b3( 3 ) ) & ( s.lp_past[ lp_idx ] != b10( 0 ) )
        lp_exit   = lp_hit & ( s.lp_curr[ lp_idx ] == s.lp_past[ lp_idx ] )
        used_loop = lp_hit
        cond_tkn  = b1( 0 ) if lp_exit == b1( 1 ) else ( b1( 1 ) if lp_hit == b1( 1 ) else tage_tkn )

        ptkn      = b1( 0 )
        ptgt      = seq_pc
        used_ibtb = b1( 0 )
        if bhit == b1( 1 ):
          if btp == b2( BTB_COND ):
            ptkn = cond_tkn
            if ptkn == b1( 1 ):
              ptgt = btgt
          elif btp == b2( BTB_RET ):
            ptkn = b1( 1 )
            ptgt = s.ras[ cur_rsp - b4( 1 ) ]
          elif btp == b2( BTB_JMP ):
            ptkn = b1( 1 )
            if ( ihit == b1( 1 ) ) & ( bind == b1( 1 ) ):
              ptgt      = itgt
              used_ibtb = b1( 1 )
            else:
              ptgt      = btgt
          else:
            # BTB_CALL (indirect calls also benefit from history-indexed iBTB)
            ptkn = b1( 1 )
            if ( ihit == b1( 1 ) ) & ( bind == b1( 1 ) ):
              ptgt      = itgt
              used_ibtb = b1( 1 )
            else:
              ptgt      = btgt

        meta_k = concat(
          b1( 0 ), prov_weak, lp_idx, used_ibtb, used_loop,
          prov_tkn, alt_tkn, prov_id,
        )

        s.pred_hit[ k ]      @= b1( 0 )
        s.pred_type[ k ]     @= b2( 0 )
        s.pred_taken[ k ]    @= b1( 0 )
        s.pred_target[ k ]   @= seq_pc
        s.pred_ghr_snap[ k ] @= cur_ghr
        s.pred_rsp_snap[ k ] @= cur_rsp
        s.pred_meta[ k ]     @= b12( 0 )

        if ( stop == b1( 0 ) ) & ( s.pred_valid[ k ] == b1( 1 ) ):
          s.pred_hit[ k ]      @= bhit
          s.pred_type[ k ]     @= btp
          s.pred_taken[ k ]    @= ptkn
          s.pred_target[ k ]   @= ptgt
          s.pred_ghr_snap[ k ] @= cur_ghr
          s.pred_rsp_snap[ k ] @= cur_rsp
          s.pred_meta[ k ]     @= meta_k

          cnt = cnt + b4( 1 )

          if bhit & ( btp == b2( BTB_COND ) ):
            cur_ghr = concat( cur_ghr[ 0:23 ], ptkn )
          elif bhit & ( btp == b2( BTB_CALL ) ):
            rp_en   = b1( 1 )
            rp_idx  = cur_rsp
            rp_addr = seq_pc
            cur_rsp = cur_rsp + b4( 1 )
          elif bhit & ( btp == b2( BTB_RET ) ):
            cur_rsp = cur_rsp - b4( 1 )

          cur_pc = ptgt
          if ptkn == b1( 1 ):
            stop = b1( 1 )
        else:
          stop = b1( 1 )

      s.pred_cnt        @= cnt
      s.pred_next_pc    @= cur_pc
      s.next_ghr_w      @= cur_ghr
      s.next_rsp_w      @= cur_rsp
      s.ras_push_en_w   @= rp_en
      s.ras_push_idx_w  @= rp_idx
      s.ras_push_addr_w @= rp_addr

    #---------------------------------------------------------------------
    # 1b. Combinational Multi-Commit Loop Predictor Next-State Accumulation
    #---------------------------------------------------------------------

    @update
    def up_lp_next():
      lp_v_all = s.lp_valid
      for i in range( 16 ):
        lv  = trunc( lp_v_all >> b16( i ), 1 )
        ltg = s.lp_tag[ i ]
        lpa = s.lp_past[ i ]
        lcu = s.lp_curr[ i ]
        lcf = s.lp_conf[ i ]
        for k in range( nupd ):
          if ( s.upd_en[ k ] == b1( 1 ) ) & ( s.upd_is_br[ k ] == b1( 1 ) ):
            upc = s.upd_pc[ k ]
            if upc[ 1:5 ] == b4( i ):
              utkn    = s.upd_taken[ k ]
              utgt    = s.upd_target[ k ]
              is_back = utgt < upc
              lp_t    = upc[ 5:15 ]
              lp_same = ( lv == b1( 1 ) ) & ( ltg == lp_t )
              if lp_same == b1( 1 ):
                if utkn == b1( 1 ):
                  if lcu < b10( 1023 ):
                    lcu = lcu + b10( 1 )
                  else:
                    lcf = b3( 0 )
                    lcu = b10( 0 )
                else:
                  if ( lcu != b10( 0 ) ) & ( lcu == lpa ):
                    lcf = b3( 7 ) if lcf == b3( 7 ) else ( lcf + b3( 1 ) )
                  else:
                    lpa = lcu
                    lcf = b3( 0 )
                  lcu = b10( 0 )
              elif ( utkn == b1( 1 ) ) & ( is_back == b1( 1 ) ):
                lv  = b1( 1 )
                ltg = lp_t
                lpa = b10( 0 )
                lcu = b10( 1 )
                lcf = b3( 0 )
        if lv == b1( 1 ):
          lp_v_all = lp_v_all | ( b16( 1 ) << b16( i ) )
        s.lp_tag_nxt_w[ i ]  @= ltg
        s.lp_past_nxt_w[ i ] @= lpa
        s.lp_curr_nxt_w[ i ] @= lcu
        s.lp_conf_nxt_w[ i ] @= lcf
      s.lp_valid_nxt_w @= lp_v_all

    #---------------------------------------------------------------------
    # 2. Sequential BTB / iBTB / TAGE / Loop Training & Recovery
    #---------------------------------------------------------------------

    @update_ff
    def up_bpu_ff():
      if s.reset:
        s.btb_v0   <<= b64( 0 )
        s.btb_v1   <<= b64( 0 )
        s.btb_ind0 <<= b64( 0 )
        s.btb_ind1 <<= b64( 0 )
        s.btb_lru  <<= b64( 0 )
        s.ibtb_v   <<= b32( 0 )
        s.lp_valid <<= b16( 0 )
        s.ghr      <<= b24( 0 )
        s.ras_sp   <<= b4( 0 )
        s.age_cnt  <<= b12( 0 )

        for i in range( 64 ):
          s.t0_cnt[ i ]      <<= b2( 1 )   # weakly not-taken baseline (<= 64 iters for Verilator 5.020)
          s.t0_cnt[ i + 64 ] <<= b2( 1 )

        for i in range( 64 ):
          s.btb_tag0[ i ] <<= b48( 0 )
          s.btb_tag1[ i ] <<= b48( 0 )
          s.btb_tgt0[ i ] <<= b64( 0 )
          s.btb_tgt1[ i ] <<= b64( 0 )
          s.btb_typ0[ i ] <<= b2( 0 )
          s.btb_typ1[ i ] <<= b2( 0 )
          s.t1_tag[ i ]   <<= b8( 0xFF )
          s.t1_cnt[ i ]   <<= b3( 3 )
          s.t1_u[ i ]     <<= b2( 0 )
          s.t2_tag[ i ]   <<= b8( 0xFF )
          s.t2_cnt[ i ]   <<= b3( 3 )
          s.t2_u[ i ]     <<= b2( 0 )
          s.t3_tag[ i ]   <<= b8( 0xFF )
          s.t3_cnt[ i ]   <<= b3( 3 )
          s.t3_u[ i ]     <<= b2( 0 )

        for i in range( 32 ):
          s.ibtb_tag[ i ] <<= b16( 0 )
          s.ibtb_tgt[ i ] <<= b64( 0 )

        for i in range( 16 ):
          s.lp_tag[ i ]  <<= b10( 0 )
          s.lp_past[ i ] <<= b10( 0 )
          s.lp_curr[ i ] <<= b10( 0 )
          s.lp_conf[ i ] <<= b3( 0 )
          s.ras[ i ]     <<= b64( 0 )
      else:
        # 2a. Speculative GHR / RAS progression or exact mispredict restore
        if s.restore_en == b1( 1 ):
          if s.restore_is_br == b1( 1 ):
            s.ghr <<= concat( s.restore_ghr[ 0:23 ], s.restore_taken )
          else:
            s.ghr <<= s.restore_ghr

          if s.restore_br_type == b2( BTB_CALL ):
            s.ras[ s.restore_ras_sp ] <<= s.restore_link
            s.ras_sp                  <<= s.restore_ras_sp + b4( 1 )
          elif s.restore_br_type == b2( BTB_RET ):
            s.ras_sp                  <<= s.restore_ras_sp - b4( 1 )
          else:
            s.ras_sp                  <<= s.restore_ras_sp
        elif s.spec_en == b1( 1 ):
          s.ghr    <<= s.next_ghr_w
          s.ras_sp <<= s.next_rsp_w
          if s.ras_push_en_w == b1( 1 ):
            s.ras[ s.ras_push_idx_w ] <<= s.ras_push_addr_w

        # Periodic TAGE usefulness decay (every 4096 cycles)
        s.age_cnt <<= s.age_cnt + b12( 1 )
        if s.age_cnt == b12( 0xFFF ):
          for i in range( 64 ):
            s.t1_u[ i ] <<= s.t1_u[ i ] >> b2( 1 )
            s.t2_u[ i ] <<= s.t2_u[ i ] >> b2( 1 )
            s.t3_u[ i ] <<= s.t3_u[ i ] >> b2( 1 )

        # 2b. Commit-time BTB / iBTB / TAGE / Loop training (up to nupd lanes)
        btb_v0_n   = s.btb_v0
        btb_v1_n   = s.btb_v1
        btb_ind0_n = s.btb_ind0
        btb_ind1_n = s.btb_ind1
        btb_lru_n  = s.btb_lru
        ibtb_v_n   = s.ibtb_v

        for k in range( nupd ):
          if s.upd_en[ k ] == b1( 1 ):
            upc    = s.upd_pc[ k ]
            utkn   = s.upd_taken[ k ]
            utgt   = s.upd_target[ k ]
            utyp   = s.upd_br_type[ k ]
            ughr   = s.upd_ghr[ k ]
            umeta  = s.upd_meta[ k ]
            umisp  = s.upd_mispred[ k ]

            # --- 2-Way BTB Update (on taken branches / jumps / calls / rets) ---
            if utkn == b1( 1 ):
              bidx  = upc[ 1:7 ]
              btag  = upc[ 7:55 ]
              bmask = b64( 1 ) << zext( bidx, 64 )
              v0    = trunc( btb_v0_n >> zext( bidx, 64 ), 1 )
              v1    = trunc( btb_v1_n >> zext( bidx, 64 ), 1 )
              h0    = ( v0 == b1( 1 ) ) & ( s.btb_tag0[ bidx ] == btag )
              h1    = ( v1 == b1( 1 ) ) & ( s.btb_tag1[ bidx ] == btag )
              lru_w = trunc( btb_lru_n >> zext( bidx, 64 ), 1 )

              if h0 == b1( 1 ):
                s.btb_tgt0[ bidx ] <<= utgt
                s.btb_typ0[ bidx ] <<= utyp
                btb_ind0_n = (
                  ( btb_ind0_n | bmask ) if s.upd_is_jalr[ k ] == b1( 1 )
                  else ( btb_ind0_n & ( ~bmask ) )
                )
                btb_lru_n = btb_lru_n | bmask         # way 1 is now LRU
              elif h1 == b1( 1 ):
                s.btb_tgt1[ bidx ] <<= utgt
                s.btb_typ1[ bidx ] <<= utyp
                btb_ind1_n = (
                  ( btb_ind1_n | bmask ) if s.upd_is_jalr[ k ] == b1( 1 )
                  else ( btb_ind1_n & ( ~bmask ) )
                )
                btb_lru_n = btb_lru_n & ( ~bmask )    # way 0 is now LRU
              elif ( v0 == b1( 0 ) ) | ( lru_w == b1( 0 ) ):
                btb_v0_n = btb_v0_n | bmask
                btb_ind0_n = (
                  ( btb_ind0_n | bmask ) if s.upd_is_jalr[ k ] == b1( 1 )
                  else ( btb_ind0_n & ( ~bmask ) )
                )
                s.btb_tag0[ bidx ] <<= btag
                s.btb_tgt0[ bidx ] <<= utgt
                s.btb_typ0[ bidx ] <<= utyp
                btb_lru_n = btb_lru_n | bmask
              else:
                btb_v1_n = btb_v1_n | bmask
                btb_ind1_n = (
                  ( btb_ind1_n | bmask ) if s.upd_is_jalr[ k ] == b1( 1 )
                  else ( btb_ind1_n & ( ~bmask ) )
                )
                s.btb_tag1[ bidx ] <<= btag
                s.btb_tgt1[ bidx ] <<= utgt
                s.btb_typ1[ bidx ] <<= utyp
                btb_lru_n = btb_lru_n & ( ~bmask )

            # --- Indirect BTB (iBTB) Update (non-return JALR: indirect jumps & calls) ---
            if ( s.upd_is_jalr[ k ] == b1( 1 ) ) & ( utyp != b2( BTB_RET ) ):
              iidx  = upc[ 1:6 ] ^ ughr[ 0:5 ]
              imask = b32( 1 ) << zext( iidx, 32 )
              ibtb_v_n = ibtb_v_n | imask
              s.ibtb_tag[ iidx ] <<= upc[ 6:22 ]
              s.ibtb_tgt[ iidx ] <<= utgt

            # --- TAGE + Loop Predictor Update (Conditional Branches) ---
            if s.upd_is_br[ k ] == b1( 1 ):
              prov_id  = umeta[ 0:2 ]
              alt_tkn  = umeta[ 2:3 ]
              prov_tkn = umeta[ 3:4 ]

              t0_i = upc[ 1:8 ]
              h1_i = upc[ 1:7 ] ^ concat( b2( 0 ), ughr[ 0:4 ] )
              h1_t = upc[ 7:15 ] ^ concat( b4( 0 ), ughr[ 0:4 ] )
              h2_i = upc[ 1:7 ] ^ ughr[ 0:6 ] ^ ughr[ 6:12 ]
              h2_t = upc[ 7:15 ] ^ ughr[ 0:8 ] ^ concat( b4( 0 ), ughr[ 8:12 ] )
              h3_i = upc[ 1:7 ] ^ ughr[ 0:6 ] ^ ughr[ 6:12 ] ^ ughr[ 12:18 ] ^ ughr[ 18:24 ]
              h3_t = upc[ 7:15 ] ^ ughr[ 0:8 ] ^ ughr[ 8:16 ] ^ ughr[ 16:24 ]

              # Update provider 2-bit/3-bit saturating counter
              if prov_id == b2( 0 ):
                c0 = s.t0_cnt[ t0_i ]
                if utkn == b1( 1 ):
                  s.t0_cnt[ t0_i ] <<= b2( 3 ) if c0 == b2( 3 ) else ( c0 + b2( 1 ) )
                else:
                  s.t0_cnt[ t0_i ] <<= b2( 0 ) if c0 == b2( 0 ) else ( c0 - b2( 1 ) )
              elif prov_id == b2( 1 ):
                c1 = s.t1_cnt[ h1_i ]
                if utkn == b1( 1 ):
                  s.t1_cnt[ h1_i ] <<= b3( 7 ) if c1 == b3( 7 ) else ( c1 + b3( 1 ) )
                else:
                  s.t1_cnt[ h1_i ] <<= b3( 0 ) if c1 == b3( 0 ) else ( c1 - b3( 1 ) )
                if prov_tkn != alt_tkn:
                  u1 = s.t1_u[ h1_i ]
                  if prov_tkn == utkn:
                    s.t1_u[ h1_i ] <<= b2( 3 ) if u1 == b2( 3 ) else ( u1 + b2( 1 ) )
                  else:
                    s.t1_u[ h1_i ] <<= b2( 0 ) if u1 == b2( 0 ) else ( u1 - b2( 1 ) )
              elif prov_id == b2( 2 ):
                c2 = s.t2_cnt[ h2_i ]
                if utkn == b1( 1 ):
                  s.t2_cnt[ h2_i ] <<= b3( 7 ) if c2 == b3( 7 ) else ( c2 + b3( 1 ) )
                else:
                  s.t2_cnt[ h2_i ] <<= b3( 0 ) if c2 == b3( 0 ) else ( c2 - b3( 1 ) )
                if prov_tkn != alt_tkn:
                  u2 = s.t2_u[ h2_i ]
                  if prov_tkn == utkn:
                    s.t2_u[ h2_i ] <<= b2( 3 ) if u2 == b2( 3 ) else ( u2 + b2( 1 ) )
                  else:
                    s.t2_u[ h2_i ] <<= b2( 0 ) if u2 == b2( 0 ) else ( u2 - b2( 1 ) )
              else:
                c3 = s.t3_cnt[ h3_i ]
                if utkn == b1( 1 ):
                  s.t3_cnt[ h3_i ] <<= b3( 7 ) if c3 == b3( 7 ) else ( c3 + b3( 1 ) )
                else:
                  s.t3_cnt[ h3_i ] <<= b3( 0 ) if c3 == b3( 0 ) else ( c3 - b3( 1 ) )
                if prov_tkn != alt_tkn:
                  u3 = s.t3_u[ h3_i ]
                  if prov_tkn == utkn:
                    s.t3_u[ h3_i ] <<= b2( 3 ) if u3 == b2( 3 ) else ( u3 + b2( 1 ) )
                  else:
                    s.t3_u[ h3_i ] <<= b2( 0 ) if u3 == b2( 0 ) else ( u3 - b2( 1 ) )

              # TAGE Allocation into a strictly longer history table on mispredict
              if ( umisp == b1( 1 ) ) & ( prov_id < b2( 3 ) ):
                init_c = b3( 4 ) if utkn == b1( 1 ) else b3( 3 )
                if ( prov_id == b2( 0 ) ) & ( s.t1_u[ h1_i ] == b2( 0 ) ):
                  s.t1_tag[ h1_i ] <<= h1_t
                  s.t1_cnt[ h1_i ] <<= init_c
                  s.t1_u[ h1_i ]   <<= b2( 0 )
                elif ( prov_id <= b2( 1 ) ) & ( s.t2_u[ h2_i ] == b2( 0 ) ):
                  s.t2_tag[ h2_i ] <<= h2_t
                  s.t2_cnt[ h2_i ] <<= init_c
                  s.t2_u[ h2_i ]   <<= b2( 0 )
                elif s.t3_u[ h3_i ] == b2( 0 ):
                  s.t3_tag[ h3_i ] <<= h3_t
                  s.t3_cnt[ h3_i ] <<= init_c
                  s.t3_u[ h3_i ]   <<= b2( 0 )
                else:
                  # All longer tables useful -> decrement usefulness to open space
                  if prov_id == b2( 0 ):
                    s.t1_u[ h1_i ] <<= s.t1_u[ h1_i ] - b2( 1 )
                  if prov_id <= b2( 1 ):
                    s.t2_u[ h2_i ] <<= s.t2_u[ h2_i ] - b2( 1 )
                  s.t3_u[ h3_i ] <<= s.t3_u[ h3_i ] - b2( 1 )

        s.btb_v0   <<= btb_v0_n
        s.btb_v1   <<= btb_v1_n
        s.btb_ind0 <<= btb_ind0_n
        s.btb_ind1 <<= btb_ind1_n
        s.btb_lru  <<= btb_lru_n
        s.ibtb_v   <<= ibtb_v_n
        s.lp_valid <<= s.lp_valid_nxt_w
        for i in range( 16 ):
          s.lp_tag[ i ]  <<= s.lp_tag_nxt_w[ i ]
          s.lp_past[ i ] <<= s.lp_past_nxt_w[ i ]
          s.lp_curr[ i ] <<= s.lp_curr_nxt_w[ i ]
          s.lp_conf[ i ] <<= s.lp_conf_nxt_w[ i ]
