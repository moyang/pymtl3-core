"""
==========================================================================
HpDecodeRename.py
==========================================================================
10-wide (configurable 4..12) superscalar Decode, Register Rename,
Distributed Scheduler Assignment, and Multi-CDB Operand Bypass unit for
`HpOooProc`.

Structurally composes:
  - `W × RvcDecomp`: 16-bit RV64C decompressor lanes.
  - `W × InstDecode`: Shared RV64GC instruction decoders (with `ImmGen`).
  - `W × VecDecode`: RVV 1.0 (`Zve64d`, `VLEN=512`) vector decoder lanes.
  - `HpRenameTable( width=W, rob_size=512, nchk=16 )`: Speculative Int/FP
    RAT with 16-slot Branch Checkpoint Table for O(32) 1-cycle recovery.

Combinational blocks are strictly separated by layer:
  - Layer 1 (`up_decode`): Pure F2D decode, ARF read-address drive, and
    tag-indexed ROB source lookup drive (`rob_src_tag[3*W]`) using Layer-0
    RAT outputs — zero dependency on `rob_src_done`/`val` or CDBs!
  - Layer 3 (`up_dispatch`): Computes `disp_cnt`, assigns ALU ops across
    the 4 `IntIqBank`s (round-robin load balancing), allocates at most 1
    branch checkpoint per cycle, resolves operands across Intra-bundle RAW
    > RAT/ROB/13-CDBs > Commit-Window/ARF, and drives ROB, IQ, SQ, and RAT.

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

from pymtl3 import *

from ....isa.defs import OP_MISC_MEM
from ....structures.IssueQueue import FU_ALU, FU_FPU, FU_MEM
from ....units.InstDecode import InstDecode
from ....units.RvcDecomp import RvcDecomp
from .HpRenameTable import HpRenameTable
from ....units.VecUnit import VecDecode

#-------------------------------------------------------------------------
# HpDecodeRename
#-------------------------------------------------------------------------

class HpDecodeRename( Component ):

  def construct(
    s,
    width    : int = 10,
    rob_size : int = 512,
    sq_size  : int = 32,
  ):
    assert 4 <= width <= 12
    assert rob_size in ( 256, 512 )
    assert sq_size == 32

    rob_bits    = rob_size.bit_length() - 1
    rob_cnt_b   = rob_size.bit_length()
    sq_idx_bits = sq_size.bit_length() - 1
    sq_cnt_bits = sq_size.bit_length()
    nsrc        = 3 * width

    RobTagT = mk_bits( rob_bits )
    RobCntT = mk_bits( rob_cnt_b )
    SqIdxT  = mk_bits( sq_idx_bits )
    SqCntT  = mk_bits( sq_cnt_bits )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    # FetchQueue inputs (Layer 0)
    s.f2d_cnt          = InPort ( Bits5  )
    s.f2d_pc           = [ InPort ( Bits64 ) for _ in range( width ) ]
    s.f2d_raw          = [ InPort ( Bits32 ) for _ in range( width ) ]
    s.f2d_pred_taken   = [ InPort ( Bits1  ) for _ in range( width ) ]
    s.f2d_pred_target  = [ InPort ( Bits64 ) for _ in range( width ) ]
    s.f2d_ghr          = [ InPort ( Bits24 ) for _ in range( width ) ]
    s.f2d_ras_sp       = [ InPort ( Bits4  ) for _ in range( width ) ]
    s.f2d_meta         = [ InPort ( Bits12 ) for _ in range( width ) ]
    s.f2d_exc          = [ InPort ( Bits1  ) for _ in range( width ) ]

    # CSR context
    s.fs_on            = InPort ( Bits1  )
    s.frm              = InPort ( Bits3  )

    # Flush, branch squash, and dispatch gating
    s.stop_disp        = InPort ( Bits1   )
    s.flush_all        = InPort ( Bits1   )
    s.br_mispred       = InPort ( Bits1   )
    s.br_mispred_rob   = InPort ( RobTagT )
    s.br_mispred_cid   = InPort ( Bits4   )

    # ROB state, tag-indexed source reads, and W-entry commit window
    s.rob_head         = InPort ( RobTagT )
    s.rob_tail         = InPort ( RobTagT )
    s.rob_next_head    = InPort ( RobTagT )
    s.rob_next_cnt     = InPort ( RobCntT )
    s.commit_cnt       = InPort ( Bits4   )

    s.rob_src_tag      = [ OutPort( RobTagT ) for _ in range( nsrc ) ]
    s.rob_src_done     = [ InPort ( Bits1   ) for _ in range( nsrc ) ]
    s.rob_src_val      = [ InPort ( Bits64  ) for _ in range( nsrc ) ]

    s.rob_head_rd      = [ InPort ( Bits5   ) for _ in range( width ) ]
    s.rob_head_we_x    = [ InPort ( Bits1   ) for _ in range( width ) ]
    s.rob_head_we_f    = [ InPort ( Bits1   ) for _ in range( width ) ]
    s.rob_head_val     = [ InPort ( Bits64  ) for _ in range( width ) ]

    # Head misaligned-split load retirement (for RAT clear)
    s.head_pop_ld      = InPort ( Bits1  )
    s.head_pop_is_fp   = InPort ( Bits1  )
    s.head_pop_rd      = InPort ( Bits5  )

    # SQ & Distributed IQ free capacities (4×IntIQ, 1×MemIQ, 1×FpIQ)
    s.sq_tail          = InPort ( SqIdxT )
    s.sq_next_cnt      = InPort ( SqCntT )
    s.int_iq_free      = [ InPort ( Bits5 ) for _ in range( 4 ) ]
    s.mem_iq_free      = InPort ( Bits6 )
    s.fp_iq_free       = InPort ( Bits5 )

    # Architectural Register File read ports (2*W int, 3*W fp)
    s.xrf_raddr        = [ OutPort( Bits5  ) for _ in range( 2 * width ) ]
    s.xrf_rdata        = [ InPort ( Bits64 ) for _ in range( 2 * width ) ]
    s.frf_raddr        = [ OutPort( Bits5  ) for _ in range( 3 * width ) ]
    s.frf_rdata        = [ InPort ( Bits64 ) for _ in range( 3 * width ) ]

    # 13 Active CDBs for same-cycle dispatch operand bypass
    s.alu_cdb_v        = [ InPort ( Bits1   ) for _ in range( 8 ) ]
    s.alu_cdb_rob      = [ InPort ( RobTagT ) for _ in range( 8 ) ]
    s.alu_cdb_val      = [ InPort ( Bits64  ) for _ in range( 8 ) ]
    s.ld_fast_cdb_v    = [ InPort ( Bits1   ) for _ in range( 2 ) ]
    s.ld_fast_cdb_rob  = [ InPort ( RobTagT ) for _ in range( 2 ) ]
    s.ld_fast_cdb_val  = [ InPort ( Bits64  ) for _ in range( 2 ) ]
    s.lsu_resp_cdb_v   = InPort ( Bits1   )
    s.lsu_resp_cdb_rob = InPort ( RobTagT )
    s.lsu_resp_cdb_val = InPort ( Bits64  )
    s.fpu_cdb_v        = [ InPort ( Bits1   ) for _ in range( 2 ) ]
    s.fpu_cdb_rob      = [ InPort ( RobTagT ) for _ in range( 2 ) ]
    s.fpu_cdb_val      = [ InPort ( Bits64  ) for _ in range( 2 ) ]

    # Layer-1 lane-0 decode outputs (for serialized SYSTEM/CSR/AMO/FENCE/VEC)
    s.lane0_inst        = OutPort( Bits32 )
    s.lane0_inst_len    = OutPort( Bits64 )
    s.lane0_is_rvc      = OutPort( Bits1  )
    s.lane0_illegal     = OutPort( Bits1  )
    s.lane0_rvc_illegal = OutPort( Bits1  )
    s.lane0_is_lr       = OutPort( Bits1  )
    s.lane0_is_sc       = OutPort( Bits1  )
    s.lane0_is_amo      = OutPort( Bits1  )
    s.lane0_amo_op      = OutPort( Bits5  )
    s.lane0_is_w32      = OutPort( Bits1  )
    s.lane0_mem_size    = OutPort( Bits4  )
    s.lane0_rd          = OutPort( Bits5  )
    s.lane0_rs1         = OutPort( Bits5  )
    s.lane0_rs2         = OutPort( Bits5  )
    s.lane0_is_vec      = OutPort( Bits1  )
    s.lane0_vec_is_cfg  = OutPort( Bits1  )
    s.dec_is_serial     = [ OutPort( Bits1 ) for _ in range( width ) ]

    # Layer-3 W-wide dispatch outputs (to ROB, IssueCluster, SQ, FetchFrontend)
    s.disp_cnt          = OutPort( Bits4  )
    s.disp_en           = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_rob          = [ OutPort( RobTagT ) for _ in range( width ) ]
    s.disp_pc           = [ OutPort( Bits64  ) for _ in range( width ) ]
    s.disp_next_pc      = [ OutPort( Bits64  ) for _ in range( width ) ]
    s.disp_raw          = [ OutPort( Bits32  ) for _ in range( width ) ]
    s.disp_is_rvc       = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_inst_len     = [ OutPort( Bits64  ) for _ in range( width ) ]
    s.disp_rd           = [ OutPort( Bits5   ) for _ in range( width ) ]
    s.disp_we_x         = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_we_f         = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_fu           = [ OutPort( Bits2   ) for _ in range( width ) ]
    s.disp_int_bank     = [ OutPort( Bits2   ) for _ in range( width ) ]
    s.disp_imm          = [ OutPort( Bits64  ) for _ in range( width ) ]
    s.disp_alu_op       = [ OutPort( Bits5   ) for _ in range( width ) ]
    s.disp_alu_a_pc     = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_alu_b_imm    = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_is_ctrl      = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_is_br        = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_br_f3        = [ OutPort( Bits3   ) for _ in range( width ) ]
    s.disp_is_jal       = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_is_jalr      = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_br_type      = [ OutPort( Bits2   ) for _ in range( width ) ]
    s.disp_pred_tkn     = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_pred_tgt     = [ OutPort( Bits64  ) for _ in range( width ) ]
    s.disp_ghr          = [ OutPort( Bits24  ) for _ in range( width ) ]
    s.disp_ras_sp       = [ OutPort( Bits4   ) for _ in range( width ) ]
    s.disp_bpu_meta     = [ OutPort( Bits12  ) for _ in range( width ) ]
    s.disp_chk_cid      = [ OutPort( Bits4   ) for _ in range( width ) ]
    s.disp_is_store     = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_is_fp_mem    = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_mem_size     = [ OutPort( Bits4   ) for _ in range( width ) ]
    s.disp_mem_uns      = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_sq_idx       = [ OutPort( SqIdxT  ) for _ in range( width ) ]
    s.disp_fpu_op       = [ OutPort( Bits5   ) for _ in range( width ) ]
    s.disp_fpu_dbl      = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_fpu_rm       = [ OutPort( Bits3   ) for _ in range( width ) ]
    s.disp_s1_rdy       = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_s1_tag       = [ OutPort( RobTagT ) for _ in range( width ) ]
    s.disp_s1_val       = [ OutPort( Bits64  ) for _ in range( width ) ]
    s.disp_s2_rdy       = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_s2_tag       = [ OutPort( RobTagT ) for _ in range( width ) ]
    s.disp_s2_val       = [ OutPort( Bits64  ) for _ in range( width ) ]
    s.disp_s3_rdy       = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.disp_s3_tag       = [ OutPort( RobTagT ) for _ in range( width ) ]
    s.disp_s3_val       = [ OutPort( Bits64  ) for _ in range( width ) ]

    #---------------------------------------------------------------------
    # Submodules & Internal Wires
    #---------------------------------------------------------------------

    s.rvc  = [ RvcDecomp()  for _ in range( width ) ]
    s.dec  = [ InstDecode() for _ in range( width ) ]
    s.vdec = [ VecDecode()  for _ in range( width ) ]
    s.rat  = HpRenameTable( width=width, rob_size=rob_size, nchk=16 )

    for k in range( width ):
      s.rvc[ k ].inst_in //= s.f2d_raw[ k ]
      s.dec[ k ].inst    //= s.rvc[ k ].inst_out
      s.dec[ k ].fs_on   //= s.fs_on
      s.dec[ k ].frm     //= s.frm
      s.vdec[ k ].inst   //= s.rvc[ k ].inst_out
      s.vdec[ k ].vs_on  //= b1( 1 )

    s.ooo_serial_w = [ Wire( Bits1 ) for _ in range( width ) ]
    s.ooo_fu_w     = [ Wire( Bits2 ) for _ in range( width ) ]
    s.rr_bank_r    = Wire( Bits2 )
    s.rr_bank_nxt  = Wire( Bits2 )

    #---------------------------------------------------------------------
    # 1. Layer-1 Decode Gating, Lane-0 Export, ARF & ROB-Tag Drive
    #---------------------------------------------------------------------

    @update
    def up_decode():
      for k in range( width ):
        s.dec[ k ].rvc_illegal @= s.f2d_exc[ k ] | s.rvc[ k ].illegal
        inst_k   = s.rvc[ k ].inst_out
        is_vec_k = ( ~s.f2d_exc[ k ] ) & ( ~s.rvc[ k ].illegal ) & s.vdec[ k ].is_vec
        is_fence = (
          ( ~s.f2d_exc[ k ] ) & ( ~s.rvc[ k ].illegal ) &
          ( inst_k[ 0:7 ] == b7( OP_MISC_MEM ) ) &
          ( inst_k[ 12:15 ] == b3( 0 ) )
        )
        ser_k = s.f2d_exc[ k ] | s.dec[ k ].is_serial | is_fence | is_vec_k
        s.ooo_serial_w[ k ]  @= ser_k
        s.dec_is_serial[ k ] @= ser_k

        if s.dec[ k ].is_load | s.dec[ k ].is_store:
          s.ooo_fu_w[ k ] @= b2( FU_MEM )
        elif s.dec[ k ].is_fpu == b1( 1 ):
          s.ooo_fu_w[ k ] @= b2( FU_FPU )
        else:
          s.ooo_fu_w[ k ] @= b2( FU_ALU )

        rs1_k = inst_k[ 15:20 ] if is_vec_k == b1( 1 ) else s.dec[ k ].rs1
        rs2_k = inst_k[ 20:25 ] if is_vec_k == b1( 1 ) else s.dec[ k ].rs2
        rs3_k = s.dec[ k ].rs3

        s.xrf_raddr[ 2 * k ]     @= rs1_k
        s.xrf_raddr[ 2 * k + 1 ] @= rs2_k
        s.frf_raddr[ 3 * k ]     @= rs1_k
        s.frf_raddr[ 3 * k + 1 ] @= rs2_k
        s.frf_raddr[ 3 * k + 2 ] @= rs3_k

        # Drive 3*W ROB tag lookup ports from Layer-0 RAT (strictly acyclic!)
        s.rob_src_tag[ 3 * k ]     @= (
          s.rat.frat_tag[ rs1_k ] if s.dec[ k ].use_rs1_f == b1( 1 )
          else s.rat.rat_tag[ rs1_k ]
        )
        s.rob_src_tag[ 3 * k + 1 ] @= (
          s.rat.frat_tag[ rs2_k ] if s.dec[ k ].use_rs2_f == b1( 1 )
          else s.rat.rat_tag[ rs2_k ]
        )
        s.rob_src_tag[ 3 * k + 2 ] @= s.rat.frat_tag[ rs3_k ]

      is_vec0 = ( ~s.f2d_exc[ 0 ] ) & ( ~s.rvc[ 0 ].illegal ) & s.vdec[ 0 ].is_vec
      vec0_ok = is_vec0 & ( ~s.vdec[ 0 ].vec_illegal )
      s.lane0_inst        @= s.rvc[ 0 ].inst_out
      s.lane0_inst_len    @= b64( 2 ) if s.rvc[ 0 ].is_compressed else b64( 4 )
      s.lane0_is_rvc      @= s.rvc[ 0 ].is_compressed
      s.lane0_illegal     @= s.vdec[ 0 ].vec_illegal if is_vec0 == b1( 1 ) else s.dec[ 0 ].illegal
      s.lane0_rvc_illegal @= s.rvc[ 0 ].illegal
      s.lane0_is_lr       @= s.dec[ 0 ].is_lr
      s.lane0_is_sc       @= s.dec[ 0 ].is_sc
      s.lane0_is_amo      @= s.dec[ 0 ].is_amo
      s.lane0_amo_op      @= s.dec[ 0 ].amo_op
      s.lane0_is_w32      @= s.dec[ 0 ].is_w32
      s.lane0_mem_size    @= s.dec[ 0 ].mem_size
      s.lane0_rd          @= s.dec[ 0 ].rd
      s.lane0_rs1         @= s.dec[ 0 ].rs1
      s.lane0_rs2         @= s.dec[ 0 ].rs2
      s.lane0_is_vec      @= vec0_ok
      s.lane0_vec_is_cfg  @= vec0_ok & s.vdec[ 0 ].is_vcfg

    #---------------------------------------------------------------------
    # 2. Layer-3 10-Wide Rename, Operand Resolution & Distributed Dispatch
    #---------------------------------------------------------------------

    @update
    def up_dispatch():
      disp_cnt   = b4( 0 )
      rob_t_cur  = s.rob_tail
      rob_c_cur  = s.rob_next_cnt
      sq_t_cur   = s.sq_tail
      sq_c_cur   = s.sq_next_cnt
      int_f0     = s.int_iq_free[ 0 ]
      int_f1     = s.int_iq_free[ 1 ]
      int_f2     = s.int_iq_free[ 2 ]
      int_f3     = s.int_iq_free[ 3 ]
      mem_rem    = s.mem_iq_free
      fp_rem     = s.fp_iq_free
      rr_b       = s.rr_bank_r
      br_used    = b1( 0 )
      chk_en     = b1( 0 )
      chk_lane   = b4( 0 )
      chk_rob    = RobTagT( 0 )
      stop_d     = s.stop_disp | s.flush_all | s.br_mispred

      # Default locals so SystemVerilog always_comb is latch-free
      rs1_k = b5( 0 ); rs2_k = b5( 0 ); rs3_k = b5( 0 )
      intra1 = b1( 0 ); intra2 = b1( 0 ); intra3 = b1( 0 )
      rt = RobTagT( 0 ); ch = b1( 0 ); ci = RobTagT( 0 )
      fu_k = b2( 0 ); chosen_b = b2( 0 ); has_iq = b1( 0 )
      is_ctrl_k = b1( 0 ); can_chk = b1( 0 ); need_sq = b1( 0 )
      has_rob = b1( 0 ); has_sq = b1( 0 )

      for k in range( width ):
        ilen_k = b64( 2 ) if s.rvc[ k ].is_compressed else b64( 4 )
        en_k   = b1( 0 )
        r_new  = rob_t_cur
        my_sq  = sq_t_cur
        bank_k = b2( 0 )
        cid_k  = s.rat.chk_free_id

        s1_rdy = b1( 1 ); s1_tag = RobTagT( 0 ); s1_val = b64( 0 )
        s2_rdy = b1( 1 ); s2_tag = RobTagT( 0 ); s2_val = b64( 0 )
        s3_rdy = b1( 1 ); s3_tag = RobTagT( 0 ); s3_val = b64( 0 )

        if ( stop_d == b1( 0 ) ) & ( b5( k ) < s.f2d_cnt ):
          if s.ooo_serial_w[ k ] == b1( 1 ):
            stop_d = b1( 1 )
          else:
            is_ctrl_k = s.dec[ k ].is_br | s.dec[ k ].is_jal | s.dec[ k ].is_jalr
            can_chk   = ( ~is_ctrl_k ) | ( ( ~br_used ) & s.rat.chk_avail )
            need_sq   = s.dec[ k ].is_store
            has_rob   = rob_c_cur < RobCntT( rob_size )
            has_sq    = ( ~need_sq ) | ( sq_c_cur < SqCntT( sq_size ) )

            fu_k     = s.ooo_fu_w[ k ]
            has_iq   = b1( 0 )
            chosen_b = rr_b

            if fu_k == b2( FU_MEM ):
              has_iq = b1( 1 ) if mem_rem != b6( 0 ) else b1( 0 )
            elif fu_k == b2( FU_FPU ):
              has_iq = b1( 1 ) if fp_rem != b5( 0 ) else b1( 0 )
            else:
              # Pick first non-full IntIQ bank starting from rr_b
              for off in range( 4 ):
                if has_iq == b1( 0 ):
                  cand_b = rr_b + b2( off )
                  if   ( cand_b == b2( 0 ) ) & ( int_f0 != b5( 0 ) ):
                    has_iq = b1( 1 ); chosen_b = b2( 0 )
                  elif ( cand_b == b2( 1 ) ) & ( int_f1 != b5( 0 ) ):
                    has_iq = b1( 1 ); chosen_b = b2( 1 )
                  elif ( cand_b == b2( 2 ) ) & ( int_f2 != b5( 0 ) ):
                    has_iq = b1( 1 ); chosen_b = b2( 2 )
                  elif ( cand_b == b2( 3 ) ) & ( int_f3 != b5( 0 ) ):
                    has_iq = b1( 1 ); chosen_b = b2( 3 )

            if has_rob & has_sq & has_iq & can_chk:
              en_k   = b1( 1 )
              bank_k = chosen_b

              # --- Resolve Operand 1 (Intra > RAT/ROB/13-CDBs > CommitWin/ARF) ---
              if s.dec[ k ].use_rs1_x == b1( 1 ):
                rs1_k = s.dec[ k ].rs1
                if rs1_k == b5( 0 ):
                  s1_rdy = b1( 1 ); s1_val = b64( 0 )
                else:
                  intra1 = b1( 0 )
                  for j in range( k ):
                    if s.dec[ j ].we_x & ( s.dec[ j ].rd == rs1_k ):
                      intra1 = b1( 1 )
                      s1_rdy = b1( 0 )
                      s1_tag = s.rob_tail + RobTagT( j )
                  if intra1 == b1( 0 ):
                    if s.rat.rat_valid[ rs1_k ] == b1( 1 ):
                      rt = s.rat.rat_tag[ rs1_k ]
                      ch = b1( 0 )
                      for c in range( width ):
                        if ( b4( c ) < s.commit_cnt ) & ( ( s.rob_head + RobTagT( c ) ) == rt ):
                          ch = b1( 1 )
                      if ( ch == b1( 1 ) ) | ( s.rob_src_done[ 3 * k ] == b1( 1 ) ):
                        s1_rdy = b1( 1 ); s1_val = s.rob_src_val[ 3 * k ]
                      else:
                        s1_rdy = b1( 0 ); s1_tag = rt
                        for p in range( 8 ):
                          if s.alu_cdb_v[ p ] & ( s.alu_cdb_rob[ p ] == rt ):
                            s1_rdy = b1( 1 ); s1_val = s.alu_cdb_val[ p ]
                        for p in range( 2 ):
                          if s.ld_fast_cdb_v[ p ] & ( s.ld_fast_cdb_rob[ p ] == rt ):
                            s1_rdy = b1( 1 ); s1_val = s.ld_fast_cdb_val[ p ]
                        if s.lsu_resp_cdb_v & ( s.lsu_resp_cdb_rob == rt ):
                          s1_rdy = b1( 1 ); s1_val = s.lsu_resp_cdb_val
                        for p in range( 2 ):
                          if s.fpu_cdb_v[ p ] & ( s.fpu_cdb_rob[ p ] == rt ):
                            s1_rdy = b1( 1 ); s1_val = s.fpu_cdb_val[ p ]
                    else:
                      s1_rdy = b1( 1 ); s1_val = s.xrf_rdata[ 2 * k ]
                      for c in range( width ):
                        if b4( c ) < s.commit_cnt:
                          if s.rob_head_we_x[ c ] & ( s.rob_head_rd[ c ] == rs1_k ):
                            s1_val = s.rob_head_val[ c ]
              elif s.dec[ k ].use_rs1_f == b1( 1 ):
                rs1_k  = s.dec[ k ].rs1
                intra1 = b1( 0 )
                for j in range( k ):
                  if s.dec[ j ].we_f & ( s.dec[ j ].rd == rs1_k ):
                    intra1 = b1( 1 )
                    s1_rdy = b1( 0 )
                    s1_tag = s.rob_tail + RobTagT( j )
                if intra1 == b1( 0 ):
                  if s.rat.frat_valid[ rs1_k ] == b1( 1 ):
                    rt = s.rat.frat_tag[ rs1_k ]
                    ch = b1( 0 )
                    for c in range( width ):
                      if ( b4( c ) < s.commit_cnt ) & ( ( s.rob_head + RobTagT( c ) ) == rt ):
                        ch = b1( 1 )
                    if ( ch == b1( 1 ) ) | ( s.rob_src_done[ 3 * k ] == b1( 1 ) ):
                      s1_rdy = b1( 1 ); s1_val = s.rob_src_val[ 3 * k ]
                    else:
                      s1_rdy = b1( 0 ); s1_tag = rt
                      for p in range( 8 ):
                        if s.alu_cdb_v[ p ] & ( s.alu_cdb_rob[ p ] == rt ):
                          s1_rdy = b1( 1 ); s1_val = s.alu_cdb_val[ p ]
                      for p in range( 2 ):
                        if s.ld_fast_cdb_v[ p ] & ( s.ld_fast_cdb_rob[ p ] == rt ):
                          s1_rdy = b1( 1 ); s1_val = s.ld_fast_cdb_val[ p ]
                      if s.lsu_resp_cdb_v & ( s.lsu_resp_cdb_rob == rt ):
                        s1_rdy = b1( 1 ); s1_val = s.lsu_resp_cdb_val
                      for p in range( 2 ):
                        if s.fpu_cdb_v[ p ] & ( s.fpu_cdb_rob[ p ] == rt ):
                          s1_rdy = b1( 1 ); s1_val = s.fpu_cdb_val[ p ]
                  else:
                    s1_rdy = b1( 1 ); s1_val = s.frf_rdata[ 3 * k ]
                    for c in range( width ):
                      if b4( c ) < s.commit_cnt:
                        if s.rob_head_we_f[ c ] & ( s.rob_head_rd[ c ] == rs1_k ):
                          s1_val = s.rob_head_val[ c ]

              # --- Resolve Operand 2 ---
              if s.dec[ k ].use_rs2_x == b1( 1 ):
                rs2_k = s.dec[ k ].rs2
                if rs2_k == b5( 0 ):
                  s2_rdy = b1( 1 ); s2_val = b64( 0 )
                else:
                  intra2 = b1( 0 )
                  for j in range( k ):
                    if s.dec[ j ].we_x & ( s.dec[ j ].rd == rs2_k ):
                      intra2 = b1( 1 )
                      s2_rdy = b1( 0 )
                      s2_tag = s.rob_tail + RobTagT( j )
                  if intra2 == b1( 0 ):
                    if s.rat.rat_valid[ rs2_k ] == b1( 1 ):
                      rt = s.rat.rat_tag[ rs2_k ]
                      ch = b1( 0 )
                      for c in range( width ):
                        if ( b4( c ) < s.commit_cnt ) & ( ( s.rob_head + RobTagT( c ) ) == rt ):
                          ch = b1( 1 )
                      if ( ch == b1( 1 ) ) | ( s.rob_src_done[ 3 * k + 1 ] == b1( 1 ) ):
                        s2_rdy = b1( 1 ); s2_val = s.rob_src_val[ 3 * k + 1 ]
                      else:
                        s2_rdy = b1( 0 ); s2_tag = rt
                        for p in range( 8 ):
                          if s.alu_cdb_v[ p ] & ( s.alu_cdb_rob[ p ] == rt ):
                            s2_rdy = b1( 1 ); s2_val = s.alu_cdb_val[ p ]
                        for p in range( 2 ):
                          if s.ld_fast_cdb_v[ p ] & ( s.ld_fast_cdb_rob[ p ] == rt ):
                            s2_rdy = b1( 1 ); s2_val = s.ld_fast_cdb_val[ p ]
                        if s.lsu_resp_cdb_v & ( s.lsu_resp_cdb_rob == rt ):
                          s2_rdy = b1( 1 ); s2_val = s.lsu_resp_cdb_val
                        for p in range( 2 ):
                          if s.fpu_cdb_v[ p ] & ( s.fpu_cdb_rob[ p ] == rt ):
                            s2_rdy = b1( 1 ); s2_val = s.fpu_cdb_val[ p ]
                    else:
                      s2_rdy = b1( 1 ); s2_val = s.xrf_rdata[ 2 * k + 1 ]
                      for c in range( width ):
                        if b4( c ) < s.commit_cnt:
                          if s.rob_head_we_x[ c ] & ( s.rob_head_rd[ c ] == rs2_k ):
                            s2_val = s.rob_head_val[ c ]
              elif s.dec[ k ].use_rs2_f == b1( 1 ):
                rs2_k  = s.dec[ k ].rs2
                intra2 = b1( 0 )
                for j in range( k ):
                  if s.dec[ j ].we_f & ( s.dec[ j ].rd == rs2_k ):
                    intra2 = b1( 1 )
                    s2_rdy = b1( 0 )
                    s2_tag = s.rob_tail + RobTagT( j )
                if intra2 == b1( 0 ):
                  if s.rat.frat_valid[ rs2_k ] == b1( 1 ):
                    rt = s.rat.frat_tag[ rs2_k ]
                    ch = b1( 0 )
                    for c in range( width ):
                      if ( b4( c ) < s.commit_cnt ) & ( ( s.rob_head + RobTagT( c ) ) == rt ):
                        ch = b1( 1 )
                    if ( ch == b1( 1 ) ) | ( s.rob_src_done[ 3 * k + 1 ] == b1( 1 ) ):
                      s2_rdy = b1( 1 ); s2_val = s.rob_src_val[ 3 * k + 1 ]
                    else:
                      s2_rdy = b1( 0 ); s2_tag = rt
                      for p in range( 8 ):
                        if s.alu_cdb_v[ p ] & ( s.alu_cdb_rob[ p ] == rt ):
                          s2_rdy = b1( 1 ); s2_val = s.alu_cdb_val[ p ]
                      for p in range( 2 ):
                        if s.ld_fast_cdb_v[ p ] & ( s.ld_fast_cdb_rob[ p ] == rt ):
                          s2_rdy = b1( 1 ); s2_val = s.ld_fast_cdb_val[ p ]
                      if s.lsu_resp_cdb_v & ( s.lsu_resp_cdb_rob == rt ):
                        s2_rdy = b1( 1 ); s2_val = s.lsu_resp_cdb_val
                      for p in range( 2 ):
                        if s.fpu_cdb_v[ p ] & ( s.fpu_cdb_rob[ p ] == rt ):
                          s2_rdy = b1( 1 ); s2_val = s.fpu_cdb_val[ p ]
                  else:
                    s2_rdy = b1( 1 ); s2_val = s.frf_rdata[ 3 * k + 1 ]
                    for c in range( width ):
                      if b4( c ) < s.commit_cnt:
                        if s.rob_head_we_f[ c ] & ( s.rob_head_rd[ c ] == rs2_k ):
                          s2_val = s.rob_head_val[ c ]

              # --- Resolve Operand 3 (FP FMA rs3) ---
              if s.dec[ k ].use_rs3_f == b1( 1 ):
                rs3_k  = s.dec[ k ].rs3
                intra3 = b1( 0 )
                for j in range( k ):
                  if s.dec[ j ].we_f & ( s.dec[ j ].rd == rs3_k ):
                    intra3 = b1( 1 )
                    s3_rdy = b1( 0 )
                    s3_tag = s.rob_tail + RobTagT( j )
                if intra3 == b1( 0 ):
                  if s.rat.frat_valid[ rs3_k ] == b1( 1 ):
                    rt = s.rat.frat_tag[ rs3_k ]
                    ch = b1( 0 )
                    for c in range( width ):
                      if ( b4( c ) < s.commit_cnt ) & ( ( s.rob_head + RobTagT( c ) ) == rt ):
                        ch = b1( 1 )
                    if ( ch == b1( 1 ) ) | ( s.rob_src_done[ 3 * k + 2 ] == b1( 1 ) ):
                      s3_rdy = b1( 1 ); s3_val = s.rob_src_val[ 3 * k + 2 ]
                    else:
                      s3_rdy = b1( 0 ); s3_tag = rt
                      for p in range( 8 ):
                        if s.alu_cdb_v[ p ] & ( s.alu_cdb_rob[ p ] == rt ):
                          s3_rdy = b1( 1 ); s3_val = s.alu_cdb_val[ p ]
                      for p in range( 2 ):
                        if s.ld_fast_cdb_v[ p ] & ( s.ld_fast_cdb_rob[ p ] == rt ):
                          s3_rdy = b1( 1 ); s3_val = s.ld_fast_cdb_val[ p ]
                      if s.lsu_resp_cdb_v & ( s.lsu_resp_cdb_rob == rt ):
                        s3_rdy = b1( 1 ); s3_val = s.lsu_resp_cdb_val
                      for p in range( 2 ):
                        if s.fpu_cdb_v[ p ] & ( s.fpu_cdb_rob[ p ] == rt ):
                          s3_rdy = b1( 1 ); s3_val = s.fpu_cdb_val[ p ]
                  else:
                    s3_rdy = b1( 1 ); s3_val = s.frf_rdata[ 3 * k + 2 ]
                    for c in range( width ):
                      if b4( c ) < s.commit_cnt:
                        if s.rob_head_we_f[ c ] & ( s.rob_head_rd[ c ] == rs3_k ):
                          s3_val = s.rob_head_val[ c ]

              # Advance capacity counters
              disp_cnt  = disp_cnt + b4( 1 )
              rob_t_cur = rob_t_cur + RobTagT( 1 )
              rob_c_cur = rob_c_cur + RobCntT( 1 )
              if need_sq == b1( 1 ):
                sq_t_cur = sq_t_cur + SqIdxT( 1 )
                sq_c_cur = sq_c_cur + SqCntT( 1 )

              if fu_k == b2( FU_MEM ):
                mem_rem = mem_rem - b6( 1 )
              elif fu_k == b2( FU_FPU ):
                fp_rem = fp_rem - b5( 1 )
              else:
                if   chosen_b == b2( 0 ): int_f0 = int_f0 - b5( 1 )
                elif chosen_b == b2( 1 ): int_f1 = int_f1 - b5( 1 )
                elif chosen_b == b2( 2 ): int_f2 = int_f2 - b5( 1 )
                else:                     int_f3 = int_f3 - b5( 1 )
                rr_b = chosen_b + b2( 1 )

              if is_ctrl_k == b1( 1 ):
                br_used  = b1( 1 )
                chk_en   = b1( 1 )
                chk_lane = b4( k )
                chk_rob  = r_new
            else:
              stop_d = b1( 1 )
        else:
          stop_d = b1( 1 )

        # Drive W-wide dispatch outputs
        s.disp_en[ k ]        @= en_k
        s.disp_rob[ k ]       @= r_new
        s.disp_pc[ k ]        @= s.f2d_pc[ k ]
        s.disp_next_pc[ k ]   @= s.f2d_pc[ k ] + ilen_k
        s.disp_raw[ k ]       @= s.f2d_raw[ k ]
        s.disp_is_rvc[ k ]    @= s.rvc[ k ].is_compressed
        s.disp_inst_len[ k ]  @= ilen_k
        s.disp_rd[ k ]        @= s.dec[ k ].rd
        s.disp_we_x[ k ]      @= s.dec[ k ].we_x
        s.disp_we_f[ k ]      @= s.dec[ k ].we_f
        s.disp_fu[ k ]        @= s.ooo_fu_w[ k ]
        s.disp_int_bank[ k ]  @= bank_k
        s.disp_imm[ k ]       @= s.dec[ k ].imm
        s.disp_alu_op[ k ]    @= s.dec[ k ].alu_op
        s.disp_alu_a_pc[ k ]  @= s.dec[ k ].alu_a_pc
        s.disp_alu_b_imm[ k ] @= s.dec[ k ].alu_b_imm
        s.disp_is_ctrl[ k ]   @= (
          s.dec[ k ].is_br | s.dec[ k ].is_jal | s.dec[ k ].is_jalr
        )
        s.disp_is_br[ k ]     @= s.dec[ k ].is_br
        s.disp_br_f3[ k ]     @= s.dec[ k ].br_f3
        s.disp_is_jal[ k ]    @= s.dec[ k ].is_jal
        s.disp_is_jalr[ k ]   @= s.dec[ k ].is_jalr
        s.disp_br_type[ k ]   @= s.dec[ k ].br_type
        s.disp_pred_tkn[ k ]  @= s.f2d_pred_taken[ k ]
        s.disp_pred_tgt[ k ]  @= s.f2d_pred_target[ k ]
        s.disp_ghr[ k ]       @= s.f2d_ghr[ k ]
        s.disp_ras_sp[ k ]    @= s.f2d_ras_sp[ k ]
        s.disp_bpu_meta[ k ]  @= s.f2d_meta[ k ]
        s.disp_chk_cid[ k ]   @= cid_k
        s.disp_is_store[ k ]  @= s.dec[ k ].is_store
        s.disp_is_fp_mem[ k ] @= s.dec[ k ].is_fp_mem
        s.disp_mem_size[ k ]  @= s.dec[ k ].mem_size
        s.disp_mem_uns[ k ]   @= s.dec[ k ].mem_uns
        s.disp_sq_idx[ k ]    @= my_sq
        s.disp_fpu_op[ k ]    @= s.dec[ k ].fpu_op
        s.disp_fpu_dbl[ k ]   @= s.dec[ k ].fpu_dbl
        s.disp_fpu_rm[ k ]    @= s.dec[ k ].fpu_rm
        s.disp_s1_rdy[ k ]    @= s1_rdy
        s.disp_s1_tag[ k ]    @= s1_tag
        s.disp_s1_val[ k ]    @= s1_val
        s.disp_s2_rdy[ k ]    @= s2_rdy
        s.disp_s2_tag[ k ]    @= s2_tag
        s.disp_s2_val[ k ]    @= s2_val
        s.disp_s3_rdy[ k ]    @= s3_rdy
        s.disp_s3_tag[ k ]    @= s3_tag
        s.disp_s3_val[ k ]    @= s3_val

        # Drive RAT dispatch rename inputs
        s.rat.disp_en[ k ]   @= en_k
        s.rat.disp_we_x[ k ] @= s.dec[ k ].we_x
        s.rat.disp_we_f[ k ] @= s.dec[ k ].we_f
        s.rat.disp_rd[ k ]   @= s.dec[ k ].rd
        s.rat.disp_rob[ k ]  @= r_new

      s.disp_cnt           @= disp_cnt
      s.rr_bank_nxt        @= rr_b
      s.rat.chk_alloc_en   @= chk_en
      s.rat.chk_alloc_lane @= chk_lane
      s.rat.chk_alloc_rob  @= chk_rob

      # Drive RAT flush, O(32) checkpoint recovery & W-wide commit clear
      s.rat.flush        @= s.flush_all
      s.rat.recover_en   @= ( ~s.flush_all ) & s.br_mispred
      s.rat.recover_cid  @= s.br_mispred_cid
      s.rat.recover_rob  @= s.br_mispred_rob
      s.rat.recover_head @= s.rob_next_head
      s.rat.recover_cnt  @= (
        zext( s.br_mispred_rob - s.rob_next_head, rob_cnt_b ) + RobCntT( 1 )
      )
      s.rat.rob_head     @= s.rob_head
      s.rat.commit_cnt   @= b4( 1 ) if s.head_pop_ld == b1( 1 ) else s.commit_cnt

      for c in range( width ):
        if ( c == 0 ) & ( s.head_pop_ld == b1( 1 ) ):
          s.rat.commit_en[ c ]   @= b1( 1 )
          s.rat.commit_we_x[ c ] @= ~s.head_pop_is_fp
          s.rat.commit_we_f[ c ] @= s.head_pop_is_fp
          s.rat.commit_rd[ c ]   @= s.head_pop_rd
          s.rat.commit_rob[ c ]  @= s.rob_head
        elif b4( c ) < s.commit_cnt:
          s.rat.commit_en[ c ]   @= b1( 1 )
          s.rat.commit_we_x[ c ] @= s.rob_head_we_x[ c ]
          s.rat.commit_we_f[ c ] @= s.rob_head_we_f[ c ]
          s.rat.commit_rd[ c ]   @= s.rob_head_rd[ c ]
          s.rat.commit_rob[ c ]  @= s.rob_head + RobTagT( c )
        else:
          s.rat.commit_en[ c ]   @= b1( 0 )
          s.rat.commit_we_x[ c ] @= b1( 0 )
          s.rat.commit_we_f[ c ] @= b1( 0 )
          s.rat.commit_rd[ c ]   @= b5( 0 )
          s.rat.commit_rob[ c ]  @= RobTagT( 0 )

    @update_ff
    def up_rr_ff():
      if s.reset | s.flush_all:
        s.rr_bank_r <<= b2( 0 )
      else:
        s.rr_bank_r <<= s.rr_bank_nxt
