"""
==========================================================================
HpExecCluster.py
==========================================================================
10-Pipe Scalar Out-of-Order Execution Cluster for `HpOooProc`:
  - `8 × IntAluMulDiv`: 8 parallel 64-bit integer ALU + RV64M pipes.
  - 8-lane oldest-mispredict branch arbiter exporting exact `24`-bit GHR,
    `4`-bit RAS SP, and `4`-bit RAT Checkpoint ID for 1-cycle recovery.
  - `2 × Fpu`: 2 independent IEEE-754 single/double-precision FPU pipes
    (single-cycle arithmetic + independent non-blocking `FDIV`/`FSQRT`).

`fpu_busy_out[0..1]` is isolated in a Layer-0 `@update` block so
`HpIssueCluster.fp_iq.up_select` stays strictly acyclic.

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

from pymtl3 import *

from ....isa.defs import ALU_ADD, FPU_ADD
from ....units.fpu import Fpu
from ....units.IntAluMulDiv import IntAluMulDiv

#-------------------------------------------------------------------------
# HpExecCluster
#-------------------------------------------------------------------------

class HpExecCluster( Component ):

  def construct( s, rob_size: int = 512, nalu: int = 8, nfpu: int = 2 ):
    assert nalu == 8
    assert nfpu == 2
    rob_bits = rob_size.bit_length() - 1
    RobTagT  = mk_bits( rob_bits )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    s.rob_head         = InPort( RobTagT )
    s.flush_all        = InPort( Bits1   )

    # 8 parallel ALU/Branch issue ports
    s.sel_alu_v        = [ InPort( Bits1   ) for _ in range( nalu ) ]
    s.sel_alu_rob      = [ InPort( RobTagT ) for _ in range( nalu ) ]
    s.sel_alu_pc       = [ InPort( Bits64  ) for _ in range( nalu ) ]
    s.sel_alu_inst_len = [ InPort( Bits64  ) for _ in range( nalu ) ]
    s.sel_alu_imm      = [ InPort( Bits64  ) for _ in range( nalu ) ]
    s.sel_alu_op       = [ InPort( Bits5   ) for _ in range( nalu ) ]
    s.sel_alu_a_pc     = [ InPort( Bits1   ) for _ in range( nalu ) ]
    s.sel_alu_b_imm    = [ InPort( Bits1   ) for _ in range( nalu ) ]
    s.sel_alu_is_br    = [ InPort( Bits1   ) for _ in range( nalu ) ]
    s.sel_alu_br_f3    = [ InPort( Bits3   ) for _ in range( nalu ) ]
    s.sel_alu_is_jal   = [ InPort( Bits1   ) for _ in range( nalu ) ]
    s.sel_alu_is_jalr  = [ InPort( Bits1   ) for _ in range( nalu ) ]
    s.sel_alu_br_type  = [ InPort( Bits2   ) for _ in range( nalu ) ]
    s.sel_alu_pred_tkn = [ InPort( Bits1   ) for _ in range( nalu ) ]
    s.sel_alu_pred_tgt = [ InPort( Bits64  ) for _ in range( nalu ) ]
    s.sel_alu_ghr      = [ InPort( Bits24  ) for _ in range( nalu ) ]
    s.sel_alu_ras_sp   = [ InPort( Bits4   ) for _ in range( nalu ) ]
    s.sel_alu_chk_cid  = [ InPort( Bits4   ) for _ in range( nalu ) ]
    s.sel_alu_s1_val   = [ InPort( Bits64  ) for _ in range( nalu ) ]
    s.sel_alu_s2_val   = [ InPort( Bits64  ) for _ in range( nalu ) ]

    # 2 parallel FPU issue ports
    s.sel_fpu_v        = [ InPort( Bits1   ) for _ in range( nfpu ) ]
    s.sel_fpu_rob      = [ InPort( RobTagT ) for _ in range( nfpu ) ]
    s.sel_fpu_op       = [ InPort( Bits5   ) for _ in range( nfpu ) ]
    s.sel_fpu_dbl      = [ InPort( Bits1   ) for _ in range( nfpu ) ]
    s.sel_fpu_rm       = [ InPort( Bits3   ) for _ in range( nfpu ) ]
    s.sel_fpu_s1_val   = [ InPort( Bits64  ) for _ in range( nfpu ) ]
    s.sel_fpu_s2_val   = [ InPort( Bits64  ) for _ in range( nfpu ) ]
    s.sel_fpu_s3_val   = [ InPort( Bits64  ) for _ in range( nfpu ) ]

    # Layer-0 registered FPU busy status (acyclic feed to FpIQ & Commit)
    s.fpu_busy_out     = [ OutPort( Bits1 ) for _ in range( nfpu ) ]
    s.fpu_any_busy_out = OutPort( Bits1 )

    # 8 parallel ALU CDB outputs
    s.alu_cdb_v        = [ OutPort( Bits1   ) for _ in range( nalu ) ]
    s.alu_cdb_rob      = [ OutPort( RobTagT ) for _ in range( nalu ) ]
    s.alu_cdb_val      = [ OutPort( Bits64  ) for _ in range( nalu ) ]
    s.alu_br_tkn       = [ OutPort( Bits1   ) for _ in range( nalu ) ]
    s.alu_br_tgt       = [ OutPort( Bits64  ) for _ in range( nalu ) ]
    s.alu_br_mispred   = [ OutPort( Bits1   ) for _ in range( nalu ) ]

    # Oldest mispredicted branch outputs
    s.br_mispred       = OutPort( Bits1   )
    s.br_mispred_rob   = OutPort( RobTagT )
    s.br_mispred_cid   = OutPort( Bits4   )
    s.br_mispred_tgt   = OutPort( Bits64  )
    s.br_mispred_tkn   = OutPort( Bits1   )
    s.br_mispred_isbr  = OutPort( Bits1   )
    s.br_mispred_type  = OutPort( Bits2   )
    s.br_mispred_ghr   = OutPort( Bits24  )
    s.br_mispred_rsp   = OutPort( Bits4   )
    s.br_mispred_link  = OutPort( Bits64  )

    # 2 parallel FPU CDB outputs
    s.fpu_cdb_v        = [ OutPort( Bits1   ) for _ in range( nfpu ) ]
    s.fpu_cdb_rob      = [ OutPort( RobTagT ) for _ in range( nfpu ) ]
    s.fpu_cdb_val      = [ OutPort( Bits64  ) for _ in range( nfpu ) ]
    s.fpu_cdb_fflags   = [ OutPort( Bits5   ) for _ in range( nfpu ) ]

    #---------------------------------------------------------------------
    # Submodules & Iterative FPU Tracking State
    #---------------------------------------------------------------------

    s.alu          = [ IntAluMulDiv() for _ in range( nalu ) ]
    s.fpu          = [ Fpu()          for _ in range( nfpu ) ]

    # Intermediate wires for clean C++/Rust/Verilog submodule array access
    s.fpu_rval_w   = [ Wire( Bits1  ) for _ in range( nfpu ) ]
    s.fpu_out_w    = [ Wire( Bits64 ) for _ in range( nfpu ) ]
    s.fpu_ff_w     = [ Wire( Bits5  ) for _ in range( nfpu ) ]
    for p in range( nfpu ):
      s.fpu_rval_w[ p ] //= s.fpu[ p ].resp_val
      s.fpu_out_w[ p ]  //= s.fpu[ p ].out
      s.fpu_ff_w[ p ]   //= s.fpu[ p ].fflags

    s.fpu_busy_r   = [ Wire( Bits1   ) for _ in range( nfpu ) ]
    s.fpu_rob_r    = [ Wire( RobTagT ) for _ in range( nfpu ) ]
    s.fpu_killed_r = [ Wire( Bits1   ) for _ in range( nfpu ) ]

    #---------------------------------------------------------------------
    # 0. Layer-0 Registered FPU Busy Status
    #---------------------------------------------------------------------

    @update
    def up_fpu_status():
      s.fpu_busy_out[ 0 ] @= s.fpu_busy_r[ 0 ]
      s.fpu_busy_out[ 1 ] @= s.fpu_busy_r[ 1 ]
      s.fpu_any_busy_out  @= s.fpu_busy_r[ 0 ] | s.fpu_busy_r[ 1 ]

    #---------------------------------------------------------------------
    # 1. Layer-1 Drive 8 ALU & 2 FPU Submodule Operands
    #---------------------------------------------------------------------

    @update
    def up_exec_drive():
      for p in range( nalu ):
        if s.sel_alu_v[ p ] == b1( 1 ):
          s.alu[ p ].op @= s.sel_alu_op[ p ]
          s.alu[ p ].a  @= (
            s.sel_alu_pc[ p ] if s.sel_alu_a_pc[ p ] == b1( 1 )
            else s.sel_alu_s1_val[ p ]
          )
          s.alu[ p ].b  @= (
            s.sel_alu_imm[ p ] if s.sel_alu_b_imm[ p ] == b1( 1 )
            else s.sel_alu_s2_val[ p ]
          )
        else:
          s.alu[ p ].op @= b5( ALU_ADD )
          s.alu[ p ].a  @= b64( 0 )
          s.alu[ p ].b  @= b64( 0 )

      for p in range( nfpu ):
        if s.sel_fpu_v[ p ] == b1( 1 ):
          s.fpu[ p ].req_val   @= b1( 1 )
          s.fpu[ p ].op        @= s.sel_fpu_op[ p ]
          s.fpu[ p ].is_double @= s.sel_fpu_dbl[ p ]
          s.fpu[ p ].rm        @= s.sel_fpu_rm[ p ]
          s.fpu[ p ].a         @= s.sel_fpu_s1_val[ p ]
          s.fpu[ p ].b         @= s.sel_fpu_s2_val[ p ]
          s.fpu[ p ].c         @= s.sel_fpu_s3_val[ p ]
        else:
          s.fpu[ p ].req_val   @= b1( 0 )
          s.fpu[ p ].op        @= b5( FPU_ADD )
          s.fpu[ p ].is_double @= b1( 1 )
          s.fpu[ p ].rm        @= b3( 0 )
          s.fpu[ p ].a         @= b64( 0 )
          s.fpu[ p ].b         @= b64( 0 )
          s.fpu[ p ].c         @= b64( 0 )

    #---------------------------------------------------------------------
    # 2A. 8 Parallel ALU CDBs & Oldest-Mispredict Arbitration
    #---------------------------------------------------------------------

    @update
    def up_alu_br_cdb():
      misp_any  = b1( 0 )
      misp_age  = RobTagT( rob_size - 1 )
      misp_rob  = RobTagT( 0 )
      misp_cid  = b4( 0 )
      misp_tgt  = b64( 0 )
      misp_tkn  = b1( 0 )
      misp_isbr = b1( 0 )
      misp_type = b2( 0 )
      misp_ghr  = b24( 0 )
      misp_rsp  = b4( 0 )
      misp_link = b64( 0 )

      # Default locals for latch-free Verilog always_comb
      r1 = b64( 0 ); r2 = b64( 0 ); pc_i = b64( 0 ); ln_i = b64( 0 )
      im_i = b64( 0 ); seq = b64( 0 ); an = b1( 0 ); bn = b1( 0 )
      slt = b1( 0 ); ult = b1( 0 ); f3 = b3( 0 ); bc = b1( 0 )
      atkn = b1( 0 ); atgt = b64( 0 ); res = b64( 0 ); mp = b1( 0 )
      age_p = RobTagT( 0 )

      for p in range( nalu ):
        if s.sel_alu_v[ p ] == b1( 1 ):
          r1   = s.sel_alu_s1_val[ p ]
          r2   = s.sel_alu_s2_val[ p ]
          pc_i = s.sel_alu_pc[ p ]
          ln_i = s.sel_alu_inst_len[ p ]
          im_i = s.sel_alu_imm[ p ]
          seq  = pc_i + ln_i

          an = r1[ 63:64 ]
          bn = r2[ 63:64 ]
          if an != bn:
            slt = b1( 1 ) if an == b1( 1 ) else b1( 0 )
          else:
            slt = b1( 1 ) if r1 < r2 else b1( 0 )
          ult = b1( 1 ) if r1 < r2 else b1( 0 )

          f3 = s.sel_alu_br_f3[ p ]
          bc = b1( 0 )
          if   f3 == b3( 0 ): bc = b1( 1 ) if r1 == r2 else b1( 0 )
          elif f3 == b3( 1 ): bc = b1( 1 ) if r1 != r2 else b1( 0 )
          elif f3 == b3( 4 ): bc = slt
          elif f3 == b3( 5 ): bc = ~slt
          elif f3 == b3( 6 ): bc = ult
          elif f3 == b3( 7 ): bc = ~ult

          if s.sel_alu_is_jal[ p ] == b1( 1 ):
            atkn = b1( 1 )
            atgt = pc_i + im_i
            res  = seq
          elif s.sel_alu_is_jalr[ p ] == b1( 1 ):
            atkn = b1( 1 )
            atgt = ( r1 + im_i ) & b64( 0xFFFFFFFFFFFFFFFE )
            res  = seq
          elif s.sel_alu_is_br[ p ] == b1( 1 ):
            atkn = bc
            atgt = ( pc_i + im_i ) if bc == b1( 1 ) else seq
            res  = b64( 0 )
          else:
            atkn = b1( 0 )
            atgt = seq
            res  = s.alu[ p ].out

          mp = (
            ( atkn != s.sel_alu_pred_tkn[ p ] ) |
            ( ( atkn == b1( 1 ) ) & ( atgt != s.sel_alu_pred_tgt[ p ] ) )
          )
          s.alu_cdb_v[ p ]      @= b1( 1 )
          s.alu_cdb_rob[ p ]    @= s.sel_alu_rob[ p ]
          s.alu_cdb_val[ p ]    @= res
          s.alu_br_tkn[ p ]     @= atkn
          s.alu_br_tgt[ p ]     @= atgt
          s.alu_br_mispred[ p ] @= mp

          if mp == b1( 1 ):
            age_p = s.sel_alu_rob[ p ] - s.rob_head
            if ( misp_any == b1( 0 ) ) | ( age_p < misp_age ):
              misp_any  = b1( 1 )
              misp_age  = age_p
              misp_rob  = s.sel_alu_rob[ p ]
              misp_cid  = s.sel_alu_chk_cid[ p ]
              misp_tgt  = atgt
              misp_tkn  = atkn
              misp_isbr = s.sel_alu_is_br[ p ]
              misp_type = s.sel_alu_br_type[ p ]
              misp_ghr  = s.sel_alu_ghr[ p ]
              misp_rsp  = s.sel_alu_ras_sp[ p ]
              misp_link = seq
        else:
          s.alu_cdb_v[ p ]      @= b1( 0 )
          s.alu_cdb_rob[ p ]    @= RobTagT( 0 )
          s.alu_cdb_val[ p ]    @= b64( 0 )
          s.alu_br_tkn[ p ]     @= b1( 0 )
          s.alu_br_tgt[ p ]     @= b64( 0 )
          s.alu_br_mispred[ p ] @= b1( 0 )

      s.br_mispred      @= misp_any
      s.br_mispred_rob  @= misp_rob
      s.br_mispred_cid  @= misp_cid
      s.br_mispred_tgt  @= misp_tgt
      s.br_mispred_tkn  @= misp_tkn
      s.br_mispred_isbr @= misp_isbr
      s.br_mispred_type @= misp_type
      s.br_mispred_ghr  @= misp_ghr
      s.br_mispred_rsp  @= misp_rsp
      s.br_mispred_link @= misp_link

    #---------------------------------------------------------------------
    # 2B. 2 Parallel FPU CDBs (Single-Cycle & Iterative FDIV/FSQRT)
    #---------------------------------------------------------------------

    @update
    def up_fpu_cdb():
      for p in range( nfpu ):
        fpu_ok_imm  = s.sel_fpu_v[ p ] & s.fpu_rval_w[ p ]
        fpu_ok_iter = s.fpu_busy_r[ p ] & s.fpu_rval_w[ p ] & ( ~s.fpu_killed_r[ p ] )
        s.fpu_cdb_v[ p ]      @= fpu_ok_imm | fpu_ok_iter
        s.fpu_cdb_rob[ p ]    @= (
          s.sel_fpu_rob[ p ] if fpu_ok_imm == b1( 1 ) else s.fpu_rob_r[ p ]
        )
        s.fpu_cdb_val[ p ]    @= s.fpu_out_w[ p ]
        s.fpu_cdb_fflags[ p ] @= s.fpu_ff_w[ p ]

    #---------------------------------------------------------------------
    # 3. Sequential Iterative FPU Tracking & Mispredict / Flush Kill
    #---------------------------------------------------------------------

    @update_ff
    def up_fpu_ff():
      if s.reset:
        for p in range( nfpu ):
          s.fpu_busy_r[ p ]   <<= b1( 0 )
          s.fpu_rob_r[ p ]    <<= RobTagT( 0 )
          s.fpu_killed_r[ p ] <<= b1( 0 )
      else:
        for p in range( nfpu ):
          f_nxt = s.fpu_busy_r[ p ]
          if s.fpu_busy_r[ p ] & s.fpu_rval_w[ p ]:
            s.fpu_busy_r[ p ]   <<= b1( 0 )
            s.fpu_killed_r[ p ] <<= b1( 0 )
            f_nxt = b1( 0 )
          elif s.sel_fpu_v[ p ] & ( ~s.fpu_rval_w[ p ] ):
            s.fpu_busy_r[ p ]   <<= b1( 1 )
            s.fpu_rob_r[ p ]    <<= s.sel_fpu_rob[ p ]
            s.fpu_killed_r[ p ] <<= (
              b1( 1 ) if (
                s.flush_all |
                (
                  s.br_mispred &
                  ( ( s.sel_fpu_rob[ p ] - s.rob_head ) >
                    ( s.br_mispred_rob - s.rob_head ) )
                )
              ) else b1( 0 )
            )
            f_nxt = b1( 1 )

          if ( f_nxt == b1( 1 ) ) & s.fpu_busy_r[ p ]:
            if s.flush_all == b1( 1 ):
              s.fpu_killed_r[ p ] <<= b1( 1 )
            elif (
              s.br_mispred &
              ( ( s.fpu_rob_r[ p ] - s.rob_head ) >
                ( s.br_mispred_rob - s.rob_head ) )
            ):
              s.fpu_killed_r[ p ] <<= b1( 1 )
