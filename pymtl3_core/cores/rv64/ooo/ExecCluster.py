"""
==========================================================================
ExecCluster.py
==========================================================================
Out-of-order Integer & Floating-Point Execution Cluster for `OooProc`.

Structurally composes:
  - `W × IntAluMulDiv`: W parallel 64-bit integer ALU + RV64M pipes.
  - `Fpu`: IEEE-754 single/double-precision FPU (single-cycle arithmetic
    and iterative non-blocking `FDIV`/`FSQRT`).

Computes W parallel ALU Common Data Buses (CDBs), arbitrates the oldest
mispredicted branch across all W lanes for eager out-of-order branch
recovery, tracks iterative FPU occupancy/kill state, and drives the FPU
CDB. `fpu_busy_out` is isolated in a Layer-0 `@update` block so
`IssueQueue.up_select` stays strictly acyclic.

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from ....isa.defs import ALU_ADD, FPU_ADD
from ....units.fpu import Fpu
from ....units.IntAluMulDiv import IntAluMulDiv

#-------------------------------------------------------------------------
# ExecCluster
#-------------------------------------------------------------------------

class ExecCluster( Component ):

  def construct( s, width: int = 5, rob_size: int = 32 ):
    assert 1 <= width <= 8
    rob_bits = rob_size.bit_length() - 1
    RobTagT  = mk_bits( rob_bits )

    #---------------------------------------------------------------------
    # Interface
    #---------------------------------------------------------------------

    s.rob_head        = InPort ( RobTagT )
    s.flush_all       = InPort ( Bits1   )

    # W parallel ALU issue ports (from IssueQueue)
    s.sel_alu_v        = [ InPort ( Bits1   ) for _ in range( width ) ]
    s.sel_alu_rob      = [ InPort ( RobTagT ) for _ in range( width ) ]
    s.sel_alu_pc       = [ InPort ( Bits64  ) for _ in range( width ) ]
    s.sel_alu_inst_len = [ InPort ( Bits64  ) for _ in range( width ) ]
    s.sel_alu_imm      = [ InPort ( Bits64  ) for _ in range( width ) ]
    s.sel_alu_op       = [ InPort ( Bits5   ) for _ in range( width ) ]
    s.sel_alu_a_pc     = [ InPort ( Bits1   ) for _ in range( width ) ]
    s.sel_alu_b_imm    = [ InPort ( Bits1   ) for _ in range( width ) ]
    s.sel_alu_is_br    = [ InPort ( Bits1   ) for _ in range( width ) ]
    s.sel_alu_br_f3    = [ InPort ( Bits3   ) for _ in range( width ) ]
    s.sel_alu_is_jal   = [ InPort ( Bits1   ) for _ in range( width ) ]
    s.sel_alu_is_jalr  = [ InPort ( Bits1   ) for _ in range( width ) ]
    s.sel_alu_br_type  = [ InPort ( Bits2   ) for _ in range( width ) ]
    s.sel_alu_pred_tkn = [ InPort ( Bits1   ) for _ in range( width ) ]
    s.sel_alu_pred_tgt = [ InPort ( Bits64  ) for _ in range( width ) ]
    s.sel_alu_ghr      = [ InPort ( Bits6   ) for _ in range( width ) ]
    s.sel_alu_ras_sp   = [ InPort ( Bits3   ) for _ in range( width ) ]
    s.sel_alu_s1_val   = [ InPort ( Bits64  ) for _ in range( width ) ]
    s.sel_alu_s2_val   = [ InPort ( Bits64  ) for _ in range( width ) ]

    # FPU issue port (from IssueQueue)
    s.sel_fpu_v        = InPort ( Bits1   )
    s.sel_fpu_rob      = InPort ( RobTagT )
    s.sel_fpu_op       = InPort ( Bits5   )
    s.sel_fpu_dbl      = InPort ( Bits1   )
    s.sel_fpu_rm       = InPort ( Bits3   )
    s.sel_fpu_s1_val   = InPort ( Bits64  )
    s.sel_fpu_s2_val   = InPort ( Bits64  )
    s.sel_fpu_s3_val   = InPort ( Bits64  )

    # Layer-0 registered FPU busy status (feeds IssueQueue — acyclic!)
    s.fpu_busy_out     = OutPort( Bits1   )
    s.fpu_resp_val_out = OutPort( Bits1   )

    # W parallel ALU CDB outputs
    s.alu_cdb_v        = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.alu_cdb_rob      = [ OutPort( RobTagT ) for _ in range( width ) ]
    s.alu_cdb_val      = [ OutPort( Bits64  ) for _ in range( width ) ]
    s.alu_br_tkn       = [ OutPort( Bits1   ) for _ in range( width ) ]
    s.alu_br_tgt       = [ OutPort( Bits64  ) for _ in range( width ) ]

    # Oldest mispredicted branch outputs
    s.br_mispred       = OutPort( Bits1   )
    s.br_mispred_rob   = OutPort( RobTagT )
    s.br_mispred_tgt   = OutPort( Bits64  )
    s.br_mispred_tkn   = OutPort( Bits1   )
    s.br_mispred_isbr  = OutPort( Bits1   )
    s.br_mispred_type  = OutPort( Bits2   )
    s.br_mispred_ghr   = OutPort( Bits6   )
    s.br_mispred_rsp   = OutPort( Bits3   )
    s.br_mispred_link  = OutPort( Bits64  )

    # FPU CDB outputs
    s.fpu_cdb_v        = OutPort( Bits1   )
    s.fpu_cdb_rob      = OutPort( RobTagT )
    s.fpu_cdb_val      = OutPort( Bits64  )
    s.fpu_cdb_fflags   = OutPort( Bits5   )

    #---------------------------------------------------------------------
    # Submodules & Iterative FPU Tracking State
    #---------------------------------------------------------------------

    s.alu = [ IntAluMulDiv() for _ in range( width ) ]
    s.fpu = Fpu()

    s.fpu_busy_r   = Wire( Bits1   )
    s.fpu_rob_r    = Wire( RobTagT )
    s.fpu_killed_r = Wire( Bits1   )

    #---------------------------------------------------------------------
    # 0. Layer-0 Registered FPU Busy Status (Acyclic feed to IssueQueue)
    #---------------------------------------------------------------------

    @update
    def up_fpu_status():
      s.fpu_busy_out @= s.fpu_busy_r

    #---------------------------------------------------------------------
    # 1. Layer-1 Drive ALU & FPU Submodule Operands
    #---------------------------------------------------------------------

    @update
    def up_exec_drive():
      for p in range( width ):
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

      if s.sel_fpu_v == b1( 1 ):
        s.fpu.req_val   @= b1( 1 )
        s.fpu.op        @= s.sel_fpu_op
        s.fpu.is_double @= s.sel_fpu_dbl
        s.fpu.rm        @= s.sel_fpu_rm
        s.fpu.a         @= s.sel_fpu_s1_val
        s.fpu.b         @= s.sel_fpu_s2_val
        s.fpu.c         @= s.sel_fpu_s3_val
      else:
        s.fpu.req_val   @= b1( 0 )
        s.fpu.op        @= b5( FPU_ADD )
        s.fpu.is_double @= b1( 1 )
        s.fpu.rm        @= b3( 0 )
        s.fpu.a         @= b64( 0 )
        s.fpu.b         @= b64( 0 )
        s.fpu.c         @= b64( 0 )

    #---------------------------------------------------------------------
    # 2A. W Parallel ALU CDBs & Oldest-Mispredict Arbitration
    #---------------------------------------------------------------------

    @update
    def up_alu_br_cdb():
      misp_any  = b1( 0 )
      misp_age  = RobTagT( rob_size - 1 )
      misp_rob  = RobTagT( 0 )
      misp_tgt  = b64( 0 )
      misp_tkn  = b1( 0 )
      misp_isbr = b1( 0 )
      misp_type = b2( 0 )
      misp_ghr  = b6( 0 )
      misp_rsp  = b3( 0 )
      misp_link = b64( 0 )

      for p in range( width ):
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
          s.alu_cdb_v[ p ]   @= b1( 1 )
          s.alu_cdb_rob[ p ] @= s.sel_alu_rob[ p ]
          s.alu_cdb_val[ p ] @= res
          s.alu_br_tkn[ p ]  @= atkn
          s.alu_br_tgt[ p ]  @= atgt

          if mp == b1( 1 ):
            age_p = s.sel_alu_rob[ p ] - s.rob_head
            if ( misp_any == b1( 0 ) ) | ( age_p < misp_age ):
              misp_any  = b1( 1 )
              misp_age  = age_p
              misp_rob  = s.sel_alu_rob[ p ]
              misp_tgt  = atgt
              misp_tkn  = atkn
              misp_isbr = s.sel_alu_is_br[ p ]
              misp_type = s.sel_alu_br_type[ p ]
              misp_ghr  = s.sel_alu_ghr[ p ]
              misp_rsp  = s.sel_alu_ras_sp[ p ]
              misp_link = seq
        else:
          s.alu_cdb_v[ p ]   @= b1( 0 )
          s.alu_cdb_rob[ p ] @= RobTagT( 0 )
          s.alu_cdb_val[ p ] @= b64( 0 )
          s.alu_br_tkn[ p ]  @= b1( 0 )
          s.alu_br_tgt[ p ]  @= b64( 0 )

      s.br_mispred      @= misp_any
      s.br_mispred_rob  @= misp_rob
      s.br_mispred_tgt  @= misp_tgt
      s.br_mispred_tkn  @= misp_tkn
      s.br_mispred_isbr @= misp_isbr
      s.br_mispred_type @= misp_type
      s.br_mispred_ghr  @= misp_ghr
      s.br_mispred_rsp  @= misp_rsp
      s.br_mispred_link @= misp_link

    #---------------------------------------------------------------------
    # 2B. FPU CDB Output
    #---------------------------------------------------------------------

    @update
    def up_fpu_cdb():
      fc_v   = b1( 0 )
      fc_rob = RobTagT( 0 )
      if s.fpu_busy_r == b1( 1 ):
        if s.fpu.resp_val & ( ~s.fpu_killed_r ):
          fc_v   = b1( 1 )
          fc_rob = s.fpu_rob_r
      elif s.sel_fpu_v & s.fpu.resp_val:
        fc_v   = b1( 1 )
        fc_rob = s.sel_fpu_rob

      s.fpu_cdb_v        @= fc_v
      s.fpu_cdb_rob      @= fc_rob
      s.fpu_cdb_val      @= s.fpu.out
      s.fpu_cdb_fflags   @= s.fpu.fflags
      s.fpu_resp_val_out @= s.fpu.resp_val

    #---------------------------------------------------------------------
    # 3. Sequential Iterative FPU Tracking & Kill State
    #---------------------------------------------------------------------

    @update_ff
    def up_fpu_ff():
      if s.reset:
        s.fpu_busy_r   <<= b1( 0 )
        s.fpu_rob_r    <<= RobTagT( 0 )
        s.fpu_killed_r <<= b1( 0 )
      else:
        if s.fpu_busy_r & s.fpu.resp_val:
          s.fpu_busy_r   <<= b1( 0 )
          s.fpu_killed_r <<= b1( 0 )

        if s.flush_all == b1( 1 ):
          if ( s.fpu_busy_r | s.sel_fpu_v ) & ( ~s.fpu.resp_val ):
            s.fpu_busy_r   <<= b1( 1 )
            s.fpu_killed_r <<= b1( 1 )
        else:
          br_age = s.br_mispred_rob - s.rob_head
          if s.sel_fpu_v & ( ~s.fpu.resp_val ):
            s.fpu_busy_r   <<= b1( 1 )
            s.fpu_rob_r    <<= s.sel_fpu_rob
            s.fpu_killed_r <<= (
              b1( 1 )
              if ( s.br_mispred & ( ( s.sel_fpu_rob - s.rob_head ) > br_age ) )
              else b1( 0 )
            )
          elif (
            s.fpu_busy_r & ( ~s.fpu.resp_val ) & s.br_mispred &
            ( ( s.fpu_rob_r - s.rob_head ) > br_age )
          ):
            s.fpu_killed_r <<= b1( 1 )
