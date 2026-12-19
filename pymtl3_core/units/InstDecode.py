"""
==========================================================================
InstDecode.py
==========================================================================
Pure combinational RV64GC (RV64IMAFDC + Zicsr + Zifencei + Privileged
v1.12) instruction decoder shared across `FsmProc`, `InOrderProc`, and
`OooProc` (instantiated `W` times in superscalar OOO).

Structurally composes `ImmGen` and emits the full control/operand bundle,
including illegal-encoding checks (`mstatus.FS == 0`, dynamic rounding
mode validation, `FCVT.{S.D,D.S}` rs2 checks, and RV64A validity).

Author : Moyang Wang, Yanghui Ou
  Date : Dec 19, 2026
"""

from pymtl3 import *

from ..rtl.defs import (
  ALU_ADD,
  ALU_ADDW,
  ALU_AND,
  ALU_DIV,
  ALU_DIVU,
  ALU_DIVUW,
  ALU_DIVW,
  ALU_MUL,
  ALU_MULH,
  ALU_MULHSU,
  ALU_MULHU,
  ALU_MULW,
  ALU_OR,
  ALU_PASS_B,
  ALU_REM,
  ALU_REMU,
  ALU_REMUW,
  ALU_REMW,
  ALU_SLL,
  ALU_SLLW,
  ALU_SLT,
  ALU_SLTU,
  ALU_SRA,
  ALU_SRAW,
  ALU_SRL,
  ALU_SRLW,
  ALU_SUB,
  ALU_SUBW,
  ALU_XOR,
  AMO_ADD,
  AMO_AND,
  AMO_LR,
  AMO_MAX,
  AMO_MAXU,
  AMO_MIN,
  AMO_MINU,
  AMO_OR,
  AMO_SC,
  AMO_SWAP,
  AMO_XOR,
  BTB_CALL,
  BTB_COND,
  BTB_JMP,
  BTB_RET,
  FPU_ADD,
  FPU_CVT_D_S,
  FPU_CVT_F_L,
  FPU_CVT_F_LU,
  FPU_CVT_F_W,
  FPU_CVT_F_WU,
  FPU_CVT_L_F,
  FPU_CVT_LU_F,
  FPU_CVT_S_D,
  FPU_CVT_W_F,
  FPU_CVT_WU_F,
  FPU_DIV,
  FPU_FCLASS,
  FPU_FEQ,
  FPU_FLE,
  FPU_FLT,
  FPU_FMADD,
  FPU_FMSUB,
  FPU_FNMADD,
  FPU_FNMSUB,
  FPU_MAX,
  FPU_MIN,
  FPU_MUL,
  FPU_MV_F_X,
  FPU_MV_X_F,
  FPU_SGNJ,
  FPU_SGNJN,
  FPU_SGNJX,
  FPU_SQRT,
  FPU_SUB,
  OP_AMO,
  OP_AUIPC,
  OP_BRANCH,
  OP_FMADD,
  OP_FMSUB,
  OP_FNMADD,
  OP_FNMSUB,
  OP_JAL,
  OP_JALR,
  OP_LOAD,
  OP_LOAD_FP,
  OP_LUI,
  OP_MISC_MEM,
  OP_OP,
  OP_OP_32,
  OP_OP_FP,
  OP_OP_IMM,
  OP_OP_IMM_32,
  OP_STORE,
  OP_STORE_FP,
  OP_SYSTEM,
)
from .ImmGen import ImmGen

#-------------------------------------------------------------------------
# InstDecode
#-------------------------------------------------------------------------

class InstDecode( Component ):

  def construct( s ):

    # Inputs

    s.inst        = InPort ( Bits32 )
    s.rvc_illegal = InPort ( Bits1  )
    s.fs_on       = InPort ( Bits1  )
    s.frm         = InPort ( Bits3  )

    # Decoded register & immediate outputs

    s.illegal     = OutPort( Bits1  )
    s.is_serial   = OutPort( Bits1  )
    s.rs1         = OutPort( Bits5  )
    s.rs2         = OutPort( Bits5  )
    s.rs3         = OutPort( Bits5  )
    s.rd          = OutPort( Bits5  )
    s.use_rs1_x   = OutPort( Bits1  )
    s.use_rs2_x   = OutPort( Bits1  )
    s.use_rs1_f   = OutPort( Bits1  )
    s.use_rs2_f   = OutPort( Bits1  )
    s.use_rs3_f   = OutPort( Bits1  )
    s.imm         = OutPort( Bits64 )

    # ALU & branch control outputs

    s.alu_op      = OutPort( Bits5  )
    s.alu_a_pc    = OutPort( Bits1  )
    s.alu_b_imm   = OutPort( Bits1  )
    s.we_x        = OutPort( Bits1  )
    s.we_f        = OutPort( Bits1  )
    s.is_br       = OutPort( Bits1  )
    s.br_f3       = OutPort( Bits3  )
    s.is_jal      = OutPort( Bits1  )
    s.is_jalr     = OutPort( Bits1  )
    s.br_type     = OutPort( Bits2  )

    # Load / Store / AMO control outputs

    s.is_load     = OutPort( Bits1  )
    s.is_store    = OutPort( Bits1  )
    s.is_fp_mem   = OutPort( Bits1  )
    s.mem_size    = OutPort( Bits4  )
    s.mem_uns     = OutPort( Bits1  )
    s.is_lr       = OutPort( Bits1  )
    s.is_sc       = OutPort( Bits1  )
    s.is_amo      = OutPort( Bits1  )
    s.amo_op      = OutPort( Bits5  )
    s.is_w32      = OutPort( Bits1  )

    # FPU & system control outputs

    s.is_fpu      = OutPort( Bits1  )
    s.fpu_op      = OutPort( Bits5  )
    s.fpu_dbl     = OutPort( Bits1  )
    s.fpu_rm      = OutPort( Bits3  )
    s.fpu_from_x  = OutPort( Bits1  )
    s.is_fence_i  = OutPort( Bits1  )
    s.is_system   = OutPort( Bits1  )

    # Immediate generator subunit

    s.imm_gen = ImmGen()
    s.imm_gen.inst //= s.inst

    @update
    def up_decode():
      inst   = s.inst
      opcode = inst[ 0:7 ]
      rd     = inst[ 7:12 ]
      funct3 = inst[ 12:15 ]
      rs1    = inst[ 15:20 ]
      rs2    = inst[ 20:25 ]
      funct7 = inst[ 25:32 ]
      rs3    = inst[ 27:32 ]

      ill        = s.rvc_illegal
      serial     = s.rvc_illegal
      u_rs1_x    = b1( 0 )
      u_rs2_x    = b1( 0 )
      u_rs1_f    = b1( 0 )
      u_rs2_f    = b1( 0 )
      u_rs3_f    = b1( 0 )
      imm        = b64( 0 )
      alu_op     = b5( ALU_ADD )
      alu_a_pc   = b1( 0 )
      alu_b_imm  = b1( 0 )
      we_x       = b1( 0 )
      we_f       = b1( 0 )
      is_br      = b1( 0 )
      is_jal     = b1( 0 )
      is_jalr    = b1( 0 )
      br_type    = b2( BTB_COND )
      is_ld      = b1( 0 )
      is_st      = b1( 0 )
      is_fp_mem  = b1( 0 )
      mem_sz     = b4( 8 )
      mem_uns    = b1( 0 )
      is_lr      = b1( 0 )
      is_sc      = b1( 0 )
      is_amo     = b1( 0 )
      amo_op     = b5( 0 )
      is_w32     = b1( 0 )
      is_fpu     = b1( 0 )
      fpu_op     = b5( FPU_ADD )
      fmt2       = inst[ 25:27 ]
      fpu_dbl    = b1( 1 ) if fmt2 == b2( 1 ) else b1( 0 )
      eff_rm     = s.frm if funct3 == b3( 7 ) else funct3
      fpu_from_x = b1( 0 )
      is_fence_i = b1( 0 )
      is_system  = b1( 0 )

      if s.rvc_illegal == b1( 0 ):
        if opcode == b7( OP_LUI ):
          alu_op    = b5( ALU_PASS_B )
          alu_b_imm = b1( 1 )
          imm       = s.imm_gen.imm_u
          we_x      = b1( 1 )

        elif opcode == b7( OP_AUIPC ):
          alu_op    = b5( ALU_ADD )
          alu_a_pc  = b1( 1 )
          alu_b_imm = b1( 1 )
          imm       = s.imm_gen.imm_u
          we_x      = b1( 1 )

        elif opcode == b7( OP_OP_IMM ):
          u_rs1_x   = b1( 1 )
          alu_b_imm = b1( 1 )
          imm       = s.imm_gen.imm_i
          we_x      = b1( 1 )
          if funct3 == b3( 0 ):
            alu_op = b5( ALU_ADD )
          elif funct3 == b3( 1 ):
            alu_op = b5( ALU_SLL )
            if inst[ 26:32 ] != b6( 0 ):
              ill = b1( 1 )
          elif funct3 == b3( 2 ):
            alu_op = b5( ALU_SLT )
          elif funct3 == b3( 3 ):
            alu_op = b5( ALU_SLTU )
          elif funct3 == b3( 4 ):
            alu_op = b5( ALU_XOR )
          elif funct3 == b3( 5 ):
            alu_op = (
              b5( ALU_SRA ) if inst[ 30:31 ] == b1( 1 ) else b5( ALU_SRL )
            )
            if ( inst[ 26:32 ] != b6( 0 ) ) & ( inst[ 26:32 ] != b6( 0x10 ) ):
              ill = b1( 1 )
          elif funct3 == b3( 6 ):
            alu_op = b5( ALU_OR )
          else:
            alu_op = b5( ALU_AND )

        elif opcode == b7( OP_OP_IMM_32 ):
          u_rs1_x   = b1( 1 )
          alu_b_imm = b1( 1 )
          imm       = s.imm_gen.imm_i
          we_x      = b1( 1 )
          if funct3 == b3( 0 ):
            alu_op = b5( ALU_ADDW )
          elif funct3 == b3( 1 ):
            alu_op = b5( ALU_SLLW )
            if funct7 != b7( 0 ):
              ill = b1( 1 )
          elif funct3 == b3( 5 ):
            alu_op = (
              b5( ALU_SRAW ) if inst[ 30:31 ] == b1( 1 ) else b5( ALU_SRLW )
            )
            if ( funct7 != b7( 0 ) ) & ( funct7 != b7( 0x20 ) ):
              ill = b1( 1 )
          else:
            ill = b1( 1 )

        elif opcode == b7( OP_OP ):
          u_rs1_x = b1( 1 )
          u_rs2_x = b1( 1 )
          we_x    = b1( 1 )
          if funct7 == b7( 0x01 ):
            if   funct3 == b3( 0 ): alu_op = b5( ALU_MUL    )
            elif funct3 == b3( 1 ): alu_op = b5( ALU_MULH   )
            elif funct3 == b3( 2 ): alu_op = b5( ALU_MULHSU )
            elif funct3 == b3( 3 ): alu_op = b5( ALU_MULHU  )
            elif funct3 == b3( 4 ): alu_op = b5( ALU_DIV    )
            elif funct3 == b3( 5 ): alu_op = b5( ALU_DIVU   )
            elif funct3 == b3( 6 ): alu_op = b5( ALU_REM    )
            else:                   alu_op = b5( ALU_REMU   )
          elif funct7 == b7( 0x00 ):
            if   funct3 == b3( 0 ): alu_op = b5( ALU_ADD  )
            elif funct3 == b3( 1 ): alu_op = b5( ALU_SLL  )
            elif funct3 == b3( 2 ): alu_op = b5( ALU_SLT  )
            elif funct3 == b3( 3 ): alu_op = b5( ALU_SLTU )
            elif funct3 == b3( 4 ): alu_op = b5( ALU_XOR  )
            elif funct3 == b3( 5 ): alu_op = b5( ALU_SRL  )
            elif funct3 == b3( 6 ): alu_op = b5( ALU_OR   )
            else:                   alu_op = b5( ALU_AND  )
          elif ( funct7 == b7( 0x20 ) ) & (
            ( funct3 == b3( 0 ) ) | ( funct3 == b3( 5 ) )
          ):
            alu_op = b5( ALU_SUB ) if funct3 == b3( 0 ) else b5( ALU_SRA )
          else:
            ill = b1( 1 )

        elif opcode == b7( OP_OP_32 ):
          u_rs1_x = b1( 1 )
          u_rs2_x = b1( 1 )
          we_x    = b1( 1 )
          if funct7 == b7( 0x01 ):
            if   funct3 == b3( 0 ): alu_op = b5( ALU_MULW  )
            elif funct3 == b3( 4 ): alu_op = b5( ALU_DIVW  )
            elif funct3 == b3( 5 ): alu_op = b5( ALU_DIVUW )
            elif funct3 == b3( 6 ): alu_op = b5( ALU_REMW  )
            elif funct3 == b3( 7 ): alu_op = b5( ALU_REMUW )
            else:                   ill    = b1( 1 )
          elif funct7 == b7( 0x00 ):
            if   funct3 == b3( 0 ): alu_op = b5( ALU_ADDW )
            elif funct3 == b3( 1 ): alu_op = b5( ALU_SLLW )
            elif funct3 == b3( 5 ): alu_op = b5( ALU_SRLW )
            else:                   ill    = b1( 1 )
          elif ( funct7 == b7( 0x20 ) ) & (
            ( funct3 == b3( 0 ) ) | ( funct3 == b3( 5 ) )
          ):
            alu_op = b5( ALU_SUBW ) if funct3 == b3( 0 ) else b5( ALU_SRAW )
          else:
            ill = b1( 1 )

        elif opcode == b7( OP_BRANCH ):
          if ( funct3 == b3( 2 ) ) | ( funct3 == b3( 3 ) ):
            ill = b1( 1 )
          else:
            u_rs1_x = b1( 1 )
            u_rs2_x = b1( 1 )
            is_br   = b1( 1 )
            imm     = s.imm_gen.imm_b
            br_type = b2( BTB_COND )

        elif opcode == b7( OP_JAL ):
          is_jal  = b1( 1 )
          imm     = s.imm_gen.imm_j
          we_x    = b1( 1 )
          br_type = (
            b2( BTB_CALL )
            if ( ( rd == b5( 1 ) ) | ( rd == b5( 5 ) ) )
            else b2( BTB_JMP )
          )

        elif opcode == b7( OP_JALR ):
          if funct3 != b3( 0 ):
            ill = b1( 1 )
          else:
            u_rs1_x     = b1( 1 )
            is_jalr     = b1( 1 )
            imm         = s.imm_gen.imm_i
            we_x        = b1( 1 )
            is_rd_link  = ( rd  == b5( 1 ) ) | ( rd  == b5( 5 ) )
            is_rs1_link = ( rs1 == b5( 1 ) ) | ( rs1 == b5( 5 ) )
            if is_rd_link:
              br_type = b2( BTB_CALL )
            elif is_rs1_link:
              br_type = b2( BTB_RET )
            else:
              br_type = b2( BTB_JMP )

        elif ( opcode == b7( OP_LOAD ) ) | ( opcode == b7( OP_LOAD_FP ) ):
          is_fp = opcode == b7( OP_LOAD_FP )
          if is_fp:
            ld_ok = s.fs_on & ( ( funct3 == b3( 2 ) ) | ( funct3 == b3( 3 ) ) )
          else:
            ld_ok = funct3 != b3( 7 )
          if ld_ok == b1( 0 ):
            ill = b1( 1 )
          else:
            u_rs1_x   = b1( 1 )
            alu_op    = b5( ALU_ADD )
            alu_b_imm = b1( 1 )
            imm       = s.imm_gen.imm_i
            is_ld     = b1( 1 )
            is_fp_mem = b1( 1 ) if is_fp else b1( 0 )
            we_f      = b1( 1 ) if is_fp else b1( 0 )
            we_x      = b1( 0 ) if is_fp else b1( 1 )
            mem_uns   = funct3[ 2:3 ]
            if   funct3[ 0:2 ] == b2( 0 ): mem_sz = b4( 1 )
            elif funct3[ 0:2 ] == b2( 1 ): mem_sz = b4( 2 )
            elif funct3[ 0:2 ] == b2( 2 ): mem_sz = b4( 4 )
            else:                          mem_sz = b4( 8 )

        elif ( opcode == b7( OP_STORE ) ) | ( opcode == b7( OP_STORE_FP ) ):
          is_fp = opcode == b7( OP_STORE_FP )
          if is_fp:
            st_ok = s.fs_on & ( ( funct3 == b3( 2 ) ) | ( funct3 == b3( 3 ) ) )
          else:
            st_ok = funct3 <= b3( 3 )
          if st_ok == b1( 0 ):
            ill = b1( 1 )
          else:
            u_rs1_x   = b1( 1 )
            u_rs2_f   = b1( 1 ) if is_fp else b1( 0 )
            u_rs2_x   = b1( 0 ) if is_fp else b1( 1 )
            alu_op    = b5( ALU_ADD )
            alu_b_imm = b1( 1 )
            imm       = s.imm_gen.imm_s
            is_st     = b1( 1 )
            is_fp_mem = b1( 1 ) if is_fp else b1( 0 )
            if   funct3[ 0:2 ] == b2( 0 ): mem_sz = b4( 1 )
            elif funct3[ 0:2 ] == b2( 1 ): mem_sz = b4( 2 )
            elif funct3[ 0:2 ] == b2( 2 ): mem_sz = b4( 4 )
            else:                          mem_sz = b4( 8 )

        elif opcode == b7( OP_AMO ):
          amo5      = inst[ 27:32 ]
          amo_valid = ( ( funct3 == b3( 2 ) ) | ( funct3 == b3( 3 ) ) ) & (
            ( amo5 == b5( AMO_ADD  ) ) | ( amo5 == b5( AMO_SWAP ) ) |
            ( ( amo5 == b5( AMO_LR ) ) & ( rs2 == b5( 0 ) ) )       |
            ( amo5 == b5( AMO_SC   ) ) | ( amo5 == b5( AMO_XOR  ) ) |
            ( amo5 == b5( AMO_OR   ) ) | ( amo5 == b5( AMO_AND  ) ) |
            ( amo5 == b5( AMO_MIN  ) ) | ( amo5 == b5( AMO_MAX  ) ) |
            ( amo5 == b5( AMO_MINU ) ) | ( amo5 == b5( AMO_MAXU ) )
          )
          if amo_valid == b1( 0 ):
            ill = b1( 1 )
          else:
            u_rs1_x = b1( 1 )
            u_rs2_x = b1( 1 )
            we_x    = b1( 1 )
            is_w32  = b1( 1 ) if funct3 == b3( 2 ) else b1( 0 )
            mem_sz  = b4( 4 ) if is_w32 == b1( 1 ) else b4( 8 )
            is_lr   = b1( 1 ) if amo5 == b5( AMO_LR ) else b1( 0 )
            is_sc   = b1( 1 ) if amo5 == b5( AMO_SC ) else b1( 0 )
            is_amo  = (
              b1( 1 )
              if ( amo5 != b5( AMO_LR ) ) & ( amo5 != b5( AMO_SC ) )
              else b1( 0 )
            )
            amo_op  = amo5
            serial  = b1( 1 )

        elif (
          ( opcode == b7( OP_FMADD  ) ) | ( opcode == b7( OP_FMSUB  ) ) |
          ( opcode == b7( OP_FNMSUB ) ) | ( opcode == b7( OP_FNMADD ) )
        ):
          fp_ok = (
            s.fs_on &
            ( ( fmt2 == b2( 0 ) ) | ( fmt2 == b2( 1 ) ) ) &
            ( eff_rm <= b3( 4 ) )
          )
          if fp_ok == b1( 0 ):
            ill = b1( 1 )
          else:
            is_fpu  = b1( 1 )
            we_f    = b1( 1 )
            u_rs1_f = b1( 1 )
            u_rs2_f = b1( 1 )
            u_rs3_f = b1( 1 )
            if   opcode == b7( OP_FMADD  ): fpu_op = b5( FPU_FMADD  )
            elif opcode == b7( OP_FMSUB  ): fpu_op = b5( FPU_FMSUB  )
            elif opcode == b7( OP_FNMSUB ): fpu_op = b5( FPU_FNMSUB )
            else:                           fpu_op = b5( FPU_FNMADD )

        elif opcode == b7( OP_OP_FP ):
          fp_ok = s.fs_on & ( ( fmt2 == b2( 0 ) ) | ( fmt2 == b2( 1 ) ) )
          f5    = inst[ 27:32 ]
          to_x  = b1( 0 )
          if f5 == b5( 0x00 ):
            fpu_op = b5( FPU_ADD ); u_rs1_f = b1( 1 ); u_rs2_f = b1( 1 )
            if eff_rm > b3( 4 ): fp_ok = b1( 0 )
          elif f5 == b5( 0x01 ):
            fpu_op = b5( FPU_SUB ); u_rs1_f = b1( 1 ); u_rs2_f = b1( 1 )
            if eff_rm > b3( 4 ): fp_ok = b1( 0 )
          elif f5 == b5( 0x02 ):
            fpu_op = b5( FPU_MUL ); u_rs1_f = b1( 1 ); u_rs2_f = b1( 1 )
            if eff_rm > b3( 4 ): fp_ok = b1( 0 )
          elif f5 == b5( 0x03 ):
            fpu_op = b5( FPU_DIV ); u_rs1_f = b1( 1 ); u_rs2_f = b1( 1 )
            if eff_rm > b3( 4 ): fp_ok = b1( 0 )
          elif f5 == b5( 0x0B ):
            fpu_op = b5( FPU_SQRT ); u_rs1_f = b1( 1 )
            if ( rs2 != b5( 0 ) ) | ( eff_rm > b3( 4 ) ):
              fp_ok = b1( 0 )
          elif f5 == b5( 0x04 ):
            u_rs1_f = b1( 1 ); u_rs2_f = b1( 1 )
            if   funct3 == b3( 0 ): fpu_op = b5( FPU_SGNJ  )
            elif funct3 == b3( 1 ): fpu_op = b5( FPU_SGNJN )
            elif funct3 == b3( 2 ): fpu_op = b5( FPU_SGNJX )
            else:                   fp_ok  = b1( 0 )
          elif f5 == b5( 0x05 ):
            u_rs1_f = b1( 1 ); u_rs2_f = b1( 1 )
            if   funct3 == b3( 0 ): fpu_op = b5( FPU_MIN )
            elif funct3 == b3( 1 ): fpu_op = b5( FPU_MAX )
            else:                   fp_ok  = b1( 0 )
          elif f5 == b5( 0x08 ):
            u_rs1_f = b1( 1 )
            if ( fpu_dbl == b1( 1 ) ) & ( rs2 == b5( 0 ) ):
              fpu_op = b5( FPU_CVT_D_S )
            elif ( fpu_dbl == b1( 0 ) ) & ( rs2 == b5( 1 ) ):
              fpu_op = b5( FPU_CVT_S_D )
            else:
              fp_ok = b1( 0 )
            if eff_rm > b3( 4 ):
              fp_ok = b1( 0 )
          elif f5 == b5( 0x14 ):
            to_x = b1( 1 ); u_rs1_f = b1( 1 ); u_rs2_f = b1( 1 )
            if   funct3 == b3( 2 ): fpu_op = b5( FPU_FEQ )
            elif funct3 == b3( 1 ): fpu_op = b5( FPU_FLT )
            elif funct3 == b3( 0 ): fpu_op = b5( FPU_FLE )
            else:                   fp_ok  = b1( 0 )
          elif f5 == b5( 0x18 ):
            to_x = b1( 1 ); u_rs1_f = b1( 1 )
            if eff_rm > b3( 4 ): fp_ok = b1( 0 )
            if   rs2 == b5( 0 ): fpu_op = b5( FPU_CVT_W_F  )
            elif rs2 == b5( 1 ): fpu_op = b5( FPU_CVT_WU_F )
            elif rs2 == b5( 2 ): fpu_op = b5( FPU_CVT_L_F  )
            elif rs2 == b5( 3 ): fpu_op = b5( FPU_CVT_LU_F )
            else:                fp_ok  = b1( 0 )
          elif f5 == b5( 0x1A ):
            fpu_from_x = b1( 1 ); u_rs1_x = b1( 1 )
            if eff_rm > b3( 4 ): fp_ok = b1( 0 )
            if   rs2 == b5( 0 ): fpu_op = b5( FPU_CVT_F_W  )
            elif rs2 == b5( 1 ): fpu_op = b5( FPU_CVT_F_WU )
            elif rs2 == b5( 2 ): fpu_op = b5( FPU_CVT_F_L  )
            elif rs2 == b5( 3 ): fpu_op = b5( FPU_CVT_F_LU )
            else:                fp_ok  = b1( 0 )
          elif f5 == b5( 0x1C ):
            to_x = b1( 1 ); u_rs1_f = b1( 1 )
            if ( rs2 == b5( 0 ) ) & ( funct3 == b3( 0 ) ):
              fpu_op = b5( FPU_MV_X_F )
            elif ( rs2 == b5( 0 ) ) & ( funct3 == b3( 1 ) ):
              fpu_op = b5( FPU_FCLASS )
            else:
              fp_ok = b1( 0 )
          elif f5 == b5( 0x1E ):
            fpu_from_x = b1( 1 ); u_rs1_x = b1( 1 )
            if ( rs2 == b5( 0 ) ) & ( funct3 == b3( 0 ) ):
              fpu_op = b5( FPU_MV_F_X )
            else:
              fp_ok = b1( 0 )
          else:
            fp_ok = b1( 0 )

          if fp_ok == b1( 0 ):
            ill = b1( 1 )
          else:
            is_fpu = b1( 1 )
            we_x   = to_x
            we_f   = ~to_x

        elif opcode == b7( OP_MISC_MEM ):
          if funct3 == b3( 0 ):
            pass
          elif funct3 == b3( 1 ):
            serial     = b1( 1 )
            is_fence_i = b1( 1 )
          else:
            ill = b1( 1 )

        elif opcode == b7( OP_SYSTEM ):
          serial    = b1( 1 )
          is_system = b1( 1 )

        else:
          ill = b1( 1 )

      if ill == b1( 1 ):
        serial = b1( 1 )

      s.illegal    @= ill
      s.is_serial  @= serial
      s.rs1        @= rs1
      s.rs2        @= rs2
      s.rs3        @= rs3
      s.rd         @= rd
      s.use_rs1_x  @= u_rs1_x
      s.use_rs2_x  @= u_rs2_x
      s.use_rs1_f  @= u_rs1_f
      s.use_rs2_f  @= u_rs2_f
      s.use_rs3_f  @= u_rs3_f
      s.imm        @= imm
      s.alu_op     @= alu_op
      s.alu_a_pc   @= alu_a_pc
      s.alu_b_imm  @= alu_b_imm
      s.we_x       @= we_x
      s.we_f       @= we_f
      s.is_br      @= is_br
      s.br_f3      @= funct3
      s.is_jal     @= is_jal
      s.is_jalr    @= is_jalr
      s.br_type    @= br_type
      s.is_load    @= is_ld
      s.is_store   @= is_st
      s.is_fp_mem  @= is_fp_mem
      s.mem_size   @= mem_sz
      s.mem_uns    @= mem_uns
      s.is_lr      @= is_lr
      s.is_sc      @= is_sc
      s.is_amo     @= is_amo
      s.amo_op     @= amo_op
      s.is_w32     @= is_w32
      s.is_fpu     @= is_fpu
      s.fpu_op     @= fpu_op
      s.fpu_dbl    @= fpu_dbl
      s.fpu_rm     @= eff_rm
      s.fpu_from_x @= fpu_from_x
      s.is_fence_i @= is_fence_i
      s.is_system  @= is_system
