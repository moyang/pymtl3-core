"""
==========================================================================
DecodeRenameUnit.py
==========================================================================
W-wide superscalar Decode, Register Rename, Operand Resolution, and
Dispatch unit for `OooProc`.

Structurally composes:
  - `W × RvcDecomp`: 16-bit RV64C decompressor lanes.
  - `W × InstDecode`: Shared RV64GC instruction decoders (with `ImmGen`).
  - `RenameTable( width=W, rob_size=32 )`: Speculative Int/FP RAT with
    1-cycle ROB recovery on branch misprediction.

Combinational blocks are strictly separated by layer:
  - Layer 1 (`up_decode`): Pure F2D decode and ARF read-address drive
    (drives `CommitUnit` serialized lane-0 checks without waiting on CDBs).
  - Layer 3 (`up_dispatch`): Computes `disp_cnt`, intra-bundle RAW +
    RAT/ROB/CDB/ARF operand resolution, and drives ROB, IQ, SQ, and RAT
    dispatch allocation ports.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from ....isa.defs import OP_MISC_MEM
from ....structures.IssueQueue import FU_ALU, FU_FPU, FU_MEM
from ....structures.RenameTable import RenameTable
from ....units.InstDecode import InstDecode
from ....units.RvcDecomp import RvcDecomp

#-------------------------------------------------------------------------
# DecodeRenameUnit
#-------------------------------------------------------------------------

class DecodeRenameUnit( Component ):

  def construct(
    s,
    width    : int = 5,
    rob_size : int = 32,
    sq_size  : int = 8,
    iq_size  : int = 16,
  ):
    assert 1 <= width <= 8
    rob_bits    = rob_size.bit_length() - 1
    rob_cnt_b   = rob_size.bit_length()
    sq_idx_bits = sq_size.bit_length() - 1
    sq_cnt_bits = sq_size.bit_length()
    iq_cnt_bits = iq_size.bit_length()

    RobTagT = mk_bits( rob_bits )
    RobCntT = mk_bits( rob_cnt_b )
    SqIdxT  = mk_bits( sq_idx_bits )
    SqCntT  = mk_bits( sq_cnt_bits )
    IqCntT  = mk_bits( iq_cnt_bits )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    # FetchQueue inputs (Layer 0)
    s.f2d_cnt          = InPort ( Bits4  )
    s.f2d_pc           = [ InPort ( Bits64 ) for _ in range( width ) ]
    s.f2d_raw          = [ InPort ( Bits32 ) for _ in range( width ) ]
    s.f2d_pred_taken   = [ InPort ( Bits1  ) for _ in range( width ) ]
    s.f2d_pred_target  = [ InPort ( Bits64 ) for _ in range( width ) ]
    s.f2d_ghr          = [ InPort ( Bits6  ) for _ in range( width ) ]
    s.f2d_ras_sp       = [ InPort ( Bits3  ) for _ in range( width ) ]
    s.f2d_exc          = [ InPort ( Bits1  ) for _ in range( width ) ]

    # CSR context (for FP enable & dynamic rounding mode)
    s.fs_on            = InPort ( Bits1  )
    s.frm              = InPort ( Bits3  )

    # Flush, branch squash, and dispatch gating
    s.stop_disp        = InPort ( Bits1   )
    s.flush_all        = InPort ( Bits1   )
    s.br_mispred       = InPort ( Bits1   )
    s.br_mispred_rob   = InPort ( RobTagT )

    # ROB state & commit context
    s.rob_head         = InPort ( RobTagT )
    s.rob_tail         = InPort ( RobTagT )
    s.rob_next_head    = InPort ( RobTagT )
    s.rob_next_cnt     = InPort ( RobCntT )
    s.rob_done         = [ InPort ( Bits1  ) for _ in range( rob_size ) ]
    s.rob_val          = [ InPort ( Bits64 ) for _ in range( rob_size ) ]
    s.rob_rd           = [ InPort ( Bits5  ) for _ in range( rob_size ) ]
    s.rob_we_x         = [ InPort ( Bits1  ) for _ in range( rob_size ) ]
    s.rob_we_f         = [ InPort ( Bits1  ) for _ in range( rob_size ) ]
    s.commit_cnt       = InPort ( Bits4   )

    # Head misaligned-split load retirement (for RAT clear)
    s.head_pop_ld      = InPort ( Bits1  )
    s.head_pop_is_fp   = InPort ( Bits1  )
    s.head_pop_rd      = InPort ( Bits5  )

    # SQ & IQ capacity context
    s.sq_tail          = InPort ( SqIdxT )
    s.sq_next_cnt      = InPort ( SqCntT )
    s.iq_free_cnt      = InPort ( IqCntT )

    # Architectural Register File read ports (2*W int, 3*W fp)
    s.xrf_raddr        = [ OutPort( Bits5  ) for _ in range( 2 * width ) ]
    s.xrf_rdata        = [ InPort ( Bits64 ) for _ in range( 2 * width ) ]
    s.frf_raddr        = [ OutPort( Bits5  ) for _ in range( 3 * width ) ]
    s.frf_rdata        = [ InPort ( Bits64 ) for _ in range( 3 * width ) ]

    # Active CDBs for same-cycle dispatch operand bypass
    s.alu_cdb_v        = [ InPort ( Bits1   ) for _ in range( width ) ]
    s.alu_cdb_rob      = [ InPort ( RobTagT ) for _ in range( width ) ]
    s.alu_cdb_val      = [ InPort ( Bits64  ) for _ in range( width ) ]
    s.lsu_resp_cdb_v   = InPort ( Bits1   )
    s.lsu_resp_cdb_rob = InPort ( RobTagT )
    s.lsu_resp_cdb_val = InPort ( Bits64  )
    s.lsu_fwd_cdb_v    = InPort ( Bits1   )
    s.lsu_fwd_cdb_rob  = InPort ( RobTagT )
    s.lsu_fwd_cdb_val  = InPort ( Bits64  )
    s.fpu_cdb_v        = InPort ( Bits1   )
    s.fpu_cdb_rob      = InPort ( RobTagT )
    s.fpu_cdb_val      = InPort ( Bits64  )

    # Layer-1 lane-0 decode outputs (for serialized SYSTEM/CSR/AMO/FENCE)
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
    s.dec_is_serial     = [ OutPort( Bits1 ) for _ in range( width ) ]

    # Layer-3 W-wide dispatch outputs (to ROB, IQ, SQ, FetchFrontend)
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
    s.disp_ghr          = [ OutPort( Bits6   ) for _ in range( width ) ]
    s.disp_ras_sp       = [ OutPort( Bits3   ) for _ in range( width ) ]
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
    # Submodules
    #---------------------------------------------------------------------

    s.rvc = [ RvcDecomp()  for _ in range( width ) ]
    s.dec = [ InstDecode() for _ in range( width ) ]
    s.rat = RenameTable( width=width, rob_size=rob_size )

    for k in range( width ):
      s.rvc[ k ].inst_in //= s.f2d_raw[ k ]
      s.dec[ k ].inst    //= s.rvc[ k ].inst_out
      s.dec[ k ].fs_on   //= s.fs_on
      s.dec[ k ].frm     //= s.frm

    for i in range( rob_size ):
      s.rat.rob_rd[ i ]   //= s.rob_rd[ i ]
      s.rat.rob_we_x[ i ] //= s.rob_we_x[ i ]
      s.rat.rob_we_f[ i ] //= s.rob_we_f[ i ]

    # Internal OOO serial & FU class wires (Layer 1 -> Layer 3)
    s.ooo_serial_w = [ Wire( Bits1 ) for _ in range( width ) ]
    s.ooo_fu_w     = [ Wire( Bits2 ) for _ in range( width ) ]

    #---------------------------------------------------------------------
    # 1. Layer-1 Decode Gating, Lane-0 Export & ARF Read-Address Drive
    #---------------------------------------------------------------------

    @update
    def up_decode():
      for k in range( width ):
        s.dec[ k ].rvc_illegal @= s.f2d_exc[ k ] | s.rvc[ k ].illegal
        inst_k   = s.rvc[ k ].inst_out
        is_fence = (
          ( ~s.f2d_exc[ k ] ) & ( ~s.rvc[ k ].illegal ) &
          ( inst_k[ 0:7 ] == b7( OP_MISC_MEM ) ) &
          ( inst_k[ 12:15 ] == b3( 0 ) )
        )
        ser_k = s.f2d_exc[ k ] | s.dec[ k ].is_serial | is_fence
        s.ooo_serial_w[ k ]  @= ser_k
        s.dec_is_serial[ k ] @= ser_k

        if s.dec[ k ].is_load | s.dec[ k ].is_store:
          s.ooo_fu_w[ k ] @= b2( FU_MEM )
        elif s.dec[ k ].is_fpu == b1( 1 ):
          s.ooo_fu_w[ k ] @= b2( FU_FPU )
        else:
          s.ooo_fu_w[ k ] @= b2( FU_ALU )

        s.xrf_raddr[ 2 * k ]     @= s.dec[ k ].rs1
        s.xrf_raddr[ 2 * k + 1 ] @= s.dec[ k ].rs2
        s.frf_raddr[ 3 * k ]     @= s.dec[ k ].rs1
        s.frf_raddr[ 3 * k + 1 ] @= s.dec[ k ].rs2
        s.frf_raddr[ 3 * k + 2 ] @= s.dec[ k ].rs3

      s.lane0_inst        @= s.rvc[ 0 ].inst_out
      s.lane0_inst_len    @= b64( 2 ) if s.rvc[ 0 ].is_compressed else b64( 4 )
      s.lane0_is_rvc      @= s.rvc[ 0 ].is_compressed
      s.lane0_illegal     @= s.dec[ 0 ].illegal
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

    #---------------------------------------------------------------------
    # 2. Layer-3 W-Wide Rename, Operand Resolution & Dispatch Allocation
    #---------------------------------------------------------------------

    @update
    def up_dispatch():
      disp_cnt  = b4( 0 )
      rob_t_cur = s.rob_tail
      rob_c_cur = s.rob_next_cnt
      sq_t_cur  = s.sq_tail
      sq_c_cur  = s.sq_next_cnt
      iq_rem    = s.iq_free_cnt
      stop_d    = s.stop_disp | s.flush_all | s.br_mispred

      for k in range( width ):
        ilen_k = b64( 2 ) if s.rvc[ k ].is_compressed else b64( 4 )
        en_k   = b1( 0 )
        r_new  = rob_t_cur
        my_sq  = sq_t_cur

        s1_rdy = b1( 1 ); s1_tag = RobTagT( 0 ); s1_val = b64( 0 )
        s2_rdy = b1( 1 ); s2_tag = RobTagT( 0 ); s2_val = b64( 0 )
        s3_rdy = b1( 1 ); s3_tag = RobTagT( 0 ); s3_val = b64( 0 )

        if ( stop_d == b1( 0 ) ) & ( b4( k ) < s.f2d_cnt ):
          if s.ooo_serial_w[ k ] == b1( 1 ):
            stop_d = b1( 1 )
          else:
            need_sq = s.dec[ k ].is_store
            has_rob = rob_c_cur < RobCntT( rob_size )
            has_sq  = ( ~need_sq ) | ( sq_c_cur < SqCntT( sq_size ) )
            has_iq  = iq_rem != IqCntT( 0 )

            if has_rob & has_sq & has_iq:
              en_k = b1( 1 )

              # --- Resolve Operand 1 (Intra > RAT/ROB/CDB > ARF) ---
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
                        if (
                          ( b4( c ) < s.commit_cnt ) &
                          ( ( s.rob_head + RobTagT( c ) ) == rt )
                        ):
                          ch = b1( 1 )
                      if ( ch == b1( 1 ) ) | ( s.rob_done[ rt ] == b1( 1 ) ):
                        s1_rdy = b1( 1 ); s1_val = s.rob_val[ rt ]
                      else:
                        s1_rdy = b1( 0 ); s1_tag = rt
                        for p in range( width ):
                          if s.alu_cdb_v[ p ] & ( s.alu_cdb_rob[ p ] == rt ):
                            s1_rdy = b1( 1 ); s1_val = s.alu_cdb_val[ p ]
                        if s.lsu_resp_cdb_v & ( s.lsu_resp_cdb_rob == rt ):
                          s1_rdy = b1( 1 ); s1_val = s.lsu_resp_cdb_val
                        if s.lsu_fwd_cdb_v & ( s.lsu_fwd_cdb_rob == rt ):
                          s1_rdy = b1( 1 ); s1_val = s.lsu_fwd_cdb_val
                        if s.fpu_cdb_v & ( s.fpu_cdb_rob == rt ):
                          s1_rdy = b1( 1 ); s1_val = s.fpu_cdb_val
                    else:
                      s1_rdy = b1( 1 ); s1_val = s.xrf_rdata[ 2 * k ]
                      for c in range( width ):
                        if b4( c ) < s.commit_cnt:
                          ci = s.rob_head + RobTagT( c )
                          if s.rob_we_x[ ci ] & ( s.rob_rd[ ci ] == rs1_k ):
                            s1_val = s.rob_val[ ci ]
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
                      if (
                        ( b4( c ) < s.commit_cnt ) &
                        ( ( s.rob_head + RobTagT( c ) ) == rt )
                      ):
                        ch = b1( 1 )
                    if ( ch == b1( 1 ) ) | ( s.rob_done[ rt ] == b1( 1 ) ):
                      s1_rdy = b1( 1 ); s1_val = s.rob_val[ rt ]
                    else:
                      s1_rdy = b1( 0 ); s1_tag = rt
                      for p in range( width ):
                        if s.alu_cdb_v[ p ] & ( s.alu_cdb_rob[ p ] == rt ):
                          s1_rdy = b1( 1 ); s1_val = s.alu_cdb_val[ p ]
                      if s.lsu_resp_cdb_v & ( s.lsu_resp_cdb_rob == rt ):
                        s1_rdy = b1( 1 ); s1_val = s.lsu_resp_cdb_val
                      if s.lsu_fwd_cdb_v & ( s.lsu_fwd_cdb_rob == rt ):
                        s1_rdy = b1( 1 ); s1_val = s.lsu_fwd_cdb_val
                      if s.fpu_cdb_v & ( s.fpu_cdb_rob == rt ):
                        s1_rdy = b1( 1 ); s1_val = s.fpu_cdb_val
                  else:
                    s1_rdy = b1( 1 ); s1_val = s.frf_rdata[ 3 * k ]
                    for c in range( width ):
                      if b4( c ) < s.commit_cnt:
                        ci = s.rob_head + RobTagT( c )
                        if s.rob_we_f[ ci ] & ( s.rob_rd[ ci ] == rs1_k ):
                          s1_val = s.rob_val[ ci ]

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
                        if (
                          ( b4( c ) < s.commit_cnt ) &
                          ( ( s.rob_head + RobTagT( c ) ) == rt )
                        ):
                          ch = b1( 1 )
                      if ( ch == b1( 1 ) ) | ( s.rob_done[ rt ] == b1( 1 ) ):
                        s2_rdy = b1( 1 ); s2_val = s.rob_val[ rt ]
                      else:
                        s2_rdy = b1( 0 ); s2_tag = rt
                        for p in range( width ):
                          if s.alu_cdb_v[ p ] & ( s.alu_cdb_rob[ p ] == rt ):
                            s2_rdy = b1( 1 ); s2_val = s.alu_cdb_val[ p ]
                        if s.lsu_resp_cdb_v & ( s.lsu_resp_cdb_rob == rt ):
                          s2_rdy = b1( 1 ); s2_val = s.lsu_resp_cdb_val
                        if s.lsu_fwd_cdb_v & ( s.lsu_fwd_cdb_rob == rt ):
                          s2_rdy = b1( 1 ); s2_val = s.lsu_fwd_cdb_val
                        if s.fpu_cdb_v & ( s.fpu_cdb_rob == rt ):
                          s2_rdy = b1( 1 ); s2_val = s.fpu_cdb_val
                    else:
                      s2_rdy = b1( 1 ); s2_val = s.xrf_rdata[ 2 * k + 1 ]
                      for c in range( width ):
                        if b4( c ) < s.commit_cnt:
                          ci = s.rob_head + RobTagT( c )
                          if s.rob_we_x[ ci ] & ( s.rob_rd[ ci ] == rs2_k ):
                            s2_val = s.rob_val[ ci ]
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
                      if (
                        ( b4( c ) < s.commit_cnt ) &
                        ( ( s.rob_head + RobTagT( c ) ) == rt )
                      ):
                        ch = b1( 1 )
                    if ( ch == b1( 1 ) ) | ( s.rob_done[ rt ] == b1( 1 ) ):
                      s2_rdy = b1( 1 ); s2_val = s.rob_val[ rt ]
                    else:
                      s2_rdy = b1( 0 ); s2_tag = rt
                      for p in range( width ):
                        if s.alu_cdb_v[ p ] & ( s.alu_cdb_rob[ p ] == rt ):
                          s2_rdy = b1( 1 ); s2_val = s.alu_cdb_val[ p ]
                      if s.lsu_resp_cdb_v & ( s.lsu_resp_cdb_rob == rt ):
                        s2_rdy = b1( 1 ); s2_val = s.lsu_resp_cdb_val
                      if s.lsu_fwd_cdb_v & ( s.lsu_fwd_cdb_rob == rt ):
                        s2_rdy = b1( 1 ); s2_val = s.lsu_fwd_cdb_val
                      if s.fpu_cdb_v & ( s.fpu_cdb_rob == rt ):
                        s2_rdy = b1( 1 ); s2_val = s.fpu_cdb_val
                  else:
                    s2_rdy = b1( 1 ); s2_val = s.frf_rdata[ 3 * k + 1 ]
                    for c in range( width ):
                      if b4( c ) < s.commit_cnt:
                        ci = s.rob_head + RobTagT( c )
                        if s.rob_we_f[ ci ] & ( s.rob_rd[ ci ] == rs2_k ):
                          s2_val = s.rob_val[ ci ]

              # --- Resolve Operand 3 (FP FMA) ---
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
                      if (
                        ( b4( c ) < s.commit_cnt ) &
                        ( ( s.rob_head + RobTagT( c ) ) == rt )
                      ):
                        ch = b1( 1 )
                    if ( ch == b1( 1 ) ) | ( s.rob_done[ rt ] == b1( 1 ) ):
                      s3_rdy = b1( 1 ); s3_val = s.rob_val[ rt ]
                    else:
                      s3_rdy = b1( 0 ); s3_tag = rt
                      for p in range( width ):
                        if s.alu_cdb_v[ p ] & ( s.alu_cdb_rob[ p ] == rt ):
                          s3_rdy = b1( 1 ); s3_val = s.alu_cdb_val[ p ]
                      if s.lsu_resp_cdb_v & ( s.lsu_resp_cdb_rob == rt ):
                        s3_rdy = b1( 1 ); s3_val = s.lsu_resp_cdb_val
                      if s.lsu_fwd_cdb_v & ( s.lsu_fwd_cdb_rob == rt ):
                        s3_rdy = b1( 1 ); s3_val = s.lsu_fwd_cdb_val
                      if s.fpu_cdb_v & ( s.fpu_cdb_rob == rt ):
                        s3_rdy = b1( 1 ); s3_val = s.fpu_cdb_val
                  else:
                    s3_rdy = b1( 1 ); s3_val = s.frf_rdata[ 3 * k + 2 ]
                    for c in range( width ):
                      if b4( c ) < s.commit_cnt:
                        ci = s.rob_head + RobTagT( c )
                        if s.rob_we_f[ ci ] & ( s.rob_rd[ ci ] == rs3_k ):
                          s3_val = s.rob_val[ ci ]

              rob_t_cur = rob_t_cur + RobTagT( 1 )
              rob_c_cur = rob_c_cur + RobCntT( 1 )
              iq_rem    = iq_rem - IqCntT( 1 )
              if need_sq == b1( 1 ):
                sq_t_cur = sq_t_cur + SqIdxT( 1 )
                sq_c_cur = sq_c_cur + SqCntT( 1 )
              disp_cnt = disp_cnt + b4( 1 )
            else:
              stop_d = b1( 1 )

        # Drive dispatch outputs for lane k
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

        # Drive RenameTable dispatch allocation
        s.rat.disp_en[ k ]   @= en_k
        s.rat.disp_we_x[ k ] @= s.dec[ k ].we_x
        s.rat.disp_we_f[ k ] @= s.dec[ k ].we_f
        s.rat.disp_rd[ k ]   @= s.dec[ k ].rd
        s.rat.disp_rob[ k ]  @= r_new

      s.disp_cnt @= disp_cnt

      # Drive RenameTable flush, recovery & commit clear
      s.rat.flush        @= s.flush_all
      s.rat.recover_en   @= ( ~s.flush_all ) & s.br_mispred
      s.rat.recover_head @= s.rob_next_head
      s.rat.recover_cnt  @= (
        zext( s.br_mispred_rob - s.rob_next_head, rob_cnt_b ) +
        RobCntT( 1 )
      )

      for c in range( width ):
        if ( c == 0 ) & ( s.head_pop_ld == b1( 1 ) ):
          s.rat.commit_en[ c ]   @= b1( 1 )
          s.rat.commit_we_x[ c ] @= ~s.head_pop_is_fp
          s.rat.commit_we_f[ c ] @= s.head_pop_is_fp
          s.rat.commit_rd[ c ]   @= s.head_pop_rd
          s.rat.commit_rob[ c ]  @= s.rob_head
        elif b4( c ) < s.commit_cnt:
          ci = s.rob_head + RobTagT( c )
          s.rat.commit_en[ c ]   @= b1( 1 )
          s.rat.commit_we_x[ c ] @= s.rob_we_x[ ci ]
          s.rat.commit_we_f[ c ] @= s.rob_we_f[ ci ]
          s.rat.commit_rd[ c ]   @= s.rob_rd[ ci ]
          s.rat.commit_rob[ c ]  @= ci
        else:
          s.rat.commit_en[ c ]   @= b1( 0 )
          s.rat.commit_we_x[ c ] @= b1( 0 )
          s.rat.commit_we_f[ c ] @= b1( 0 )
          s.rat.commit_rd[ c ]   @= b5( 0 )
          s.rat.commit_rob[ c ]  @= RobTagT( 0 )
