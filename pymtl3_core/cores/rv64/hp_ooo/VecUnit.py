"""
==========================================================================
VecUnit.py
==========================================================================
512-bit RISC-V Vector Extension (RVV 1.0 / Zve64d) Execution Engine and
Instruction Decoder for the `hp_ooo` super-core.

Architectural specifications (rivals ARM Neoverse V4 4x128-bit SVE2 &
Apple M-series 512-bit SIMD/AMX):
  - `VLEN = 512` bits (`vlenb = 64` bytes), `ELEN = 64` bits.
  - 32 architectural vector registers (`v0..v31`) stored as a flat
    256-entry x 64-bit register bank (`vrf[vreg * 8 + lane]`), keeping
    every PyMTL3 RTL operand strictly <= 64 bits.
  - **8 parallel 64-bit SIMD execution lanes** (`8 x 64b` = `16 x 32b` =
    `32 x 16b` = `64 x 8b` elements per register):
    - Integer SIMD (`OPIVV`, `OPIVX`, `OPIVI`, `OPMVV`, `OPMVX`):
      `vadd`, `vsub`, `vrsub`, `vand`, `vor`, `vxor`, `vsll`, `vsrl`,
      `vsra`, `vmin`/`vminu`, `vmax`/`vmaxu`, `vmul`, `vmadd`, `vnmsub`,
      `vmacc`, `vnmsac`, `vmv.v.v/x/i`, `vmv.x.s`, `vmv.s.x`, `vid.v`,
      mask comparisons (`vmseq..vmsgt`), and tree reductions
      (`vredsum/and/or/xor/min/max.vs`).
    - IEEE-754 Floating-Point SIMD (`OPFVV`, `OPFVF`) composing **8
      parallel `Fpu` units** = **8 double-precision FMAs = 16 FP64
      FLOPs/cycle** (`SEW=64`, 1 cycle for `LMUL=1`; `SEW=32` sequences
      lower/upper 8x32-bit halves across the 8 `Fpu` pipes):
      `vfadd`, `vfsub`, `vfrsub`, `vfmul`, `vfdiv`, `vfrdiv`, `vfsqrt`,
      `vfmacc`, `vfnmacc`, `vfmsac`, `vfnmsac`, `vfmadd`, `vfnmadd`,
      `vfmsub`, `vfnmsub`, `vfmin`, `vfmax`, `vfsgnj*`, `vfmv.v.f/f.s/s.f`,
      and `vfredusum.vs`/`vfredosum.vs`.
    - Vector Configuration: `vsetvli`, `vsetivli`, `vsetvl` supporting
      `SEW in {8, 16, 32, 64}` and `LMUL in {1/8, 1/4, 1/2, 1, 2, 4, 8}`.
    - Vector Memory Engine: Unit-stride (`vle8/16/32/64.v`, `vse*.v`,
      whole-register `vl1r*.v`/`vs1r.v`) and strided (`vlse*.v`,
      `vsse*.v`) loads/stores streaming through the core's Sv39 DTLB/PTW
      and `dmem` with coherent L1D/L1I updates and precise Sv39 faults.
    - Full `v0` predication masking (`vm=0`) and multi-register `LMUL`
      sequencing (`LMUL=1..8`).

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 20, 2026
"""

from pymtl3 import *

from ....isa.defs import (
  CAUSE_ILLEGAL_INST,
  FPU_ADD,
  FPU_DIV,
  FPU_FMADD,
  FPU_FMSUB,
  FPU_FNMADD,
  FPU_FNMSUB,
  FPU_MAX,
  FPU_MIN,
  FPU_MUL,
  FPU_SGNJ,
  FPU_SGNJN,
  FPU_SGNJX,
  FPU_SQRT,
  FPU_SUB,
  NAN_BOX_PREFIX,
  OP_LOAD_FP,
  OP_STORE_FP,
  OP_VEC,
)
from ....units.fpu import Fpu

#-------------------------------------------------------------------------
# Vector Unit Constants
#-------------------------------------------------------------------------

VLEN_BITS  = 512
VLEN_BYTES = 64
NLANES     = 8      # 8 x 64-bit lanes = 512 bits / vector register

# Internal vector execution FSM states
VS_IDLE     = 0
VS_INT_EXEC = 1     # 1 cycle per LMUL register for integer SIMD / compare
VS_FP_EXEC  = 2     # 1 cycle per LMUL reg (SEW=64) or 2 cycles (SEW=32), waits FDIV/FSQRT
VS_RED_EXEC = 3     # Tree reduction across LMUL registers (Int or FP)
VS_MEM_REQ  = 4     # Issue vector load/store memory beat to LSU/MMU
VS_MEM_WAIT = 5     # Wait for LSU/MMU memory beat response

#-------------------------------------------------------------------------
# VecDecode (Pure Combinational RVV 1.0 Instruction Recognizer)
#-------------------------------------------------------------------------

class VecDecode( Component ):
  """Lightweight combinational recognizer for RVV 1.0 instructions.

  Identifies `OP_VEC` (`0x57`) and vector loads/stores (`OP_LOAD_FP` /
  `OP_STORE_FP` with `funct3 in {0, 5, 6, 7}`), checking `mstatus.VS != 0`.
  All recognized RVV instructions serialize cleanly to `VecUnit` at the
  ROB head so scalar/vector architectural ordering is exact.
  """

  def construct( s ):
    s.inst       = InPort ( Bits32 )
    s.vs_on      = InPort ( Bits1  )

    s.is_vec     = OutPort( Bits1  )   # Any recognized RVV 1.0 instruction
    s.vec_illegal = OutPort( Bits1 )   # Recognized RVV opcode but VS==0 or invalid
    s.is_vcfg    = OutPort( Bits1  )   # vsetvli / vsetivli / vsetvl
    s.is_vload   = OutPort( Bits1  )   # vle* / vlse* / vl1r*
    s.is_vstore  = OutPort( Bits1  )   # vse* / vsse* / vs1r*
    s.is_vop     = OutPort( Bits1  )   # OP_VEC arithmetic / FP / mask / red

    @update
    def up_vdec():
      op     = s.inst[ 0:7 ]
      funct3 = s.inst[ 12:15 ]
      rs1    = s.inst[ 15:20 ]
      vs2    = s.inst[ 20:25 ]
      vm     = s.inst[ 25:26 ]
      mop    = s.inst[ 26:28 ]
      nf     = s.inst[ 29:32 ]
      funct6 = s.inst[ 26:32 ]

      is_v   = b1( 0 )
      ill    = b1( 0 )
      vcfg   = b1( 0 )
      vld    = b1( 0 )
      vst    = b1( 0 )
      vop    = b1( 0 )

      is_veew = ( funct3 == b3( 0 ) ) | ( funct3 == b3( 5 ) ) | \
                ( funct3 == b3( 6 ) ) | ( funct3 == b3( 7 ) )
      nf_wh_ok = ( nf == b3( 0 ) ) | ( nf == b3( 1 ) ) | \
                 ( nf == b3( 3 ) ) | ( nf == b3( 7 ) )

      if op == b7( OP_VEC ):
        is_v = b1( 1 )
        if funct3 == b3( 7 ):
          vcfg = b1( 1 )
          # vsetvl requires inst[25:30] == 0
          if ( s.inst[ 30:32 ] == b2( 2 ) ) & ( s.inst[ 25:30 ] != b5( 0 ) ):
            ill = b1( 1 )
        else:
          vop = b1( 1 )
          ok  = b1( 0 )
          if ( funct3 == b3( 0 ) ) | ( funct3 == b3( 3 ) ) | ( funct3 == b3( 4 ) ):
            # OPIVV (0), OPIVI (3), OPIVX (4)
            if ( funct6 == b6( 0x00 ) ) | ( funct6 == b6( 0x09 ) ) | \
               ( funct6 == b6( 0x0A ) ) | ( funct6 == b6( 0x0B ) ) | \
               ( funct6 == b6( 0x18 ) ) | ( funct6 == b6( 0x19 ) ) | \
               ( funct6 == b6( 0x1C ) ) | ( funct6 == b6( 0x1D ) ) | \
               ( funct6 == b6( 0x25 ) ) | ( funct6 == b6( 0x28 ) ) | \
               ( funct6 == b6( 0x29 ) ):
              ok = b1( 1 )
            elif ( funct6 == b6( 0x02 ) ) | ( funct6 == b6( 0x04 ) ) | \
                 ( funct6 == b6( 0x05 ) ) | ( funct6 == b6( 0x06 ) ) | \
                 ( funct6 == b6( 0x07 ) ) | ( funct6 == b6( 0x1A ) ) | \
                 ( funct6 == b6( 0x1B ) ):
              ok = b1( 1 ) if funct3 != b3( 3 ) else b1( 0 )
            elif ( funct6 == b6( 0x03 ) ) | ( funct6 == b6( 0x1E ) ) | \
                 ( funct6 == b6( 0x1F ) ):
              ok = b1( 1 ) if funct3 != b3( 0 ) else b1( 0 )
            elif funct6 == b6( 0x17 ):
              # vmv.v.v/x/i only (vmerge with vm==0 or vs2!=0 traps illegal)
              ok = b1( 1 ) if ( ( vm == b1( 1 ) ) & ( vs2 == b5( 0 ) ) ) else b1( 0 )
          elif funct3 == b3( 2 ):
            # OPMVV: reductions, vmv.x.s, vid.v, int mul/mac
            if ( funct6 <= b6( 0x07 ) ) | ( funct6 == b6( 0x25 ) ) | \
               ( funct6 == b6( 0x29 ) ) | ( funct6 == b6( 0x2B ) ) | \
               ( funct6 == b6( 0x2D ) ) | ( funct6 == b6( 0x2F ) ):
              ok = b1( 1 )
            elif ( funct6 == b6( 0x10 ) ) & ( rs1 == b5( 0 ) ) & ( vm == b1( 1 ) ):
              ok = b1( 1 )
            elif ( funct6 == b6( 0x14 ) ) & ( vs2 == b5( 0 ) ) & ( rs1 == b5( 17 ) ):
              ok = b1( 1 )
          elif funct3 == b3( 6 ):
            # OPMVX: vmv.s.x, int mul/mac
            if ( funct6 == b6( 0x25 ) ) | ( funct6 == b6( 0x29 ) ) | \
               ( funct6 == b6( 0x2B ) ) | ( funct6 == b6( 0x2D ) ) | \
               ( funct6 == b6( 0x2F ) ):
              ok = b1( 1 )
            elif ( funct6 == b6( 0x10 ) ) & ( vs2 == b5( 0 ) ) & ( vm == b1( 1 ) ):
              ok = b1( 1 )
          elif funct3 == b3( 1 ):
            # OPFVV: FP add/sub/min/max/sgnj/div/mul/fma/red/sqrt/vfmv.f.s
            if ( funct6 == b6( 0x00 ) ) | ( funct6 == b6( 0x01 ) ) | \
               ( funct6 == b6( 0x02 ) ) | ( funct6 == b6( 0x03 ) ) | \
               ( funct6 == b6( 0x04 ) ) | ( funct6 == b6( 0x06 ) ) | \
               ( funct6 == b6( 0x08 ) ) | ( funct6 == b6( 0x09 ) ) | \
               ( funct6 == b6( 0x0A ) ) | ( funct6 == b6( 0x20 ) ) | \
               ( funct6 == b6( 0x24 ) ) | \
               ( ( funct6 >= b6( 0x28 ) ) & ( funct6 <= b6( 0x2F ) ) ):
              ok = b1( 1 )
            elif ( funct6 == b6( 0x10 ) ) & ( rs1 == b5( 0 ) ) & ( vm == b1( 1 ) ):
              ok = b1( 1 )
            elif ( funct6 == b6( 0x13 ) ) & ( rs1 == b5( 0 ) ):
              ok = b1( 1 )
          elif funct3 == b3( 5 ):
            # OPFVF: FP add/sub/rsub/min/max/sgnj/div/rdiv/mul/fma/vfmv.s.f/vfmv.v.f
            if ( funct6 == b6( 0x00 ) ) | ( funct6 == b6( 0x02 ) ) | \
               ( funct6 == b6( 0x04 ) ) | ( funct6 == b6( 0x06 ) ) | \
               ( funct6 == b6( 0x08 ) ) | ( funct6 == b6( 0x09 ) ) | \
               ( funct6 == b6( 0x0A ) ) | ( funct6 == b6( 0x20 ) ) | \
               ( funct6 == b6( 0x21 ) ) | ( funct6 == b6( 0x24 ) ) | \
               ( funct6 == b6( 0x27 ) ) | \
               ( ( funct6 >= b6( 0x28 ) ) & ( funct6 <= b6( 0x2F ) ) ):
              ok = b1( 1 )
            elif ( ( funct6 == b6( 0x10 ) ) | ( funct6 == b6( 0x17 ) ) ) & \
                 ( vs2 == b5( 0 ) ) & ( vm == b1( 1 ) ):
              ok = b1( 1 )
          if ok == b1( 0 ):
            ill = b1( 1 )
      elif ( ( op == b7( OP_LOAD_FP ) ) | ( op == b7( OP_STORE_FP ) ) ) & is_veew:
        is_v = b1( 1 )
        if op == b7( OP_LOAD_FP ):
          vld = b1( 1 )
        else:
          vst = b1( 1 )
        # Whitelist: unit-stride (mop=0, umop=0, nf=0), whole-register
        # (mop=0, umop=8, vm=1, nf in {0,1,3,7}), strided (mop=2, nf=0)
        is_unit_ok  = ( mop == b2( 0 ) ) & ( vs2 == b5( 0 ) ) & ( nf == b3( 0 ) )
        is_whole_ok = ( mop == b2( 0 ) ) & ( vs2 == b5( 8 ) ) & ( vm == b1( 1 ) ) & nf_wh_ok
        is_strd_ok  = ( mop == b2( 2 ) ) & ( nf == b3( 0 ) )
        if ( is_unit_ok | is_whole_ok | is_strd_ok ) == b1( 0 ):
          ill = b1( 1 )

      if ( is_v == b1( 1 ) ) & ( s.vs_on == b1( 0 ) ):
        ill = b1( 1 )

      s.is_vec      @= is_v
      s.vec_illegal @= ill
      s.is_vcfg     @= vcfg
      s.is_vload    @= vld
      s.is_vstore   @= vst
      s.is_vop      @= vop

#-------------------------------------------------------------------------
# VecUnit (512-bit RVV 1.0 Execution Engine)
#-------------------------------------------------------------------------

class VecUnit( Component ):

  def construct( s ):

    #---------------------------------------------------------------------
    # Interface (Connected to HpCommitUnit & HpLsuUnit)
    #---------------------------------------------------------------------

    # Launch handshake from CommitUnit (when ROB is empty & lane 0 is RVV)
    s.launch      = InPort ( Bits1  )
    s.inst        = InPort ( Bits32 )
    s.pc          = InPort ( Bits64 )
    s.rs1_val     = InPort ( Bits64 )   # Scalar x[rs1] operand
    s.rs2_val     = InPort ( Bits64 )   # Scalar x[rs2] operand (stride / vsetvl)
    s.fs1_val     = InPort ( Bits64 )   # Scalar f[rs1] operand (OPFVF)
    s.frm         = InPort ( Bits3  )   # Rounding mode from fcsr.frm
    s.csr_vl      = InPort ( Bits64 )
    s.csr_vtype   = InPort ( Bits64 )
    s.csr_vstart  = InPort ( Bits64 )
    s.flush       = InPort ( Bits1  )

    # Layer-0 busy status (acyclic)
    s.busy        = OutPort( Bits1  )

    # Completion & architectural writeback to CommitUnit / CsrFile
    s.done        = OutPort( Bits1  )
    s.done_we_x   = OutPort( Bits1  )
    s.done_we_f   = OutPort( Bits1  )
    s.done_rd     = OutPort( Bits5  )
    s.done_val    = OutPort( Bits64 )
    s.done_vcfg   = OutPort( Bits1  )
    s.done_vl     = OutPort( Bits64 )
    s.done_vtype  = OutPort( Bits64 )
    s.done_vs_dirty = OutPort( Bits1 )
    s.done_fflags_we = OutPort( Bits1 )
    s.done_fflags = OutPort( Bits5  )
    s.done_trap   = OutPort( Bits1  )
    s.done_trap_c = OutPort( Bits6  )
    s.done_trap_tv = OutPort( Bits64 )
    s.done_vstart_we = OutPort( Bits1 )
    s.done_vstart = OutPort( Bits64 )

    # Memory Master Bridge to HpLsuUnit (Sv39 translated 1/2/4/8 B beats)
    s.mem_req_val  = OutPort( Bits1  )
    s.mem_req_st   = OutPort( Bits1  )
    s.mem_req_va   = OutPort( Bits64 )
    s.mem_req_size = OutPort( Bits4  )
    s.mem_req_data = OutPort( Bits64 )
    s.mem_req_rdy  = InPort ( Bits1  )

    s.mem_resp_val = InPort ( Bits1  )
    s.mem_resp_data = InPort( Bits64 )
    s.mem_resp_exc = InPort ( Bits1  )
    s.mem_resp_ec  = InPort ( Bits6  )
    s.mem_resp_etv = InPort ( Bits64 )

    #---------------------------------------------------------------------
    # Architectural 512-bit Vector Register File (32 x 8 x 64b = 2 KiB)
    # and 8 Parallel IEEE-754 FPU Lanes (16 FP64 FLOPs / cycle!)
    #---------------------------------------------------------------------

    s.vrf      = [ Wire( Bits64 ) for _ in range( 256 ) ]
    s.vfpu     = [ Fpu() for _ in range( NLANES ) ]
    s.vfpu_out = [ Wire( Bits64 ) for _ in range( NLANES ) ]
    s.vfpu_ff  = [ Wire( Bits5  ) for _ in range( NLANES ) ]
    s.vfpu_rdy = [ Wire( Bits1  ) for _ in range( NLANES ) ]
    for lane in range( NLANES ):
      s.vfpu_out[ lane ] //= s.vfpu[ lane ].out
      s.vfpu_ff[ lane ]  //= s.vfpu[ lane ].fflags
      s.vfpu_rdy[ lane ] //= s.vfpu[ lane ].resp_val

    #---------------------------------------------------------------------
    # Execution State Machine Registers
    #---------------------------------------------------------------------

    s.state      = Wire( Bits3  )
    s.inst_r     = Wire( Bits32 )
    s.rs1_r      = Wire( Bits64 )
    s.rs2_r      = Wire( Bits64 )
    s.fs1_r      = Wire( Bits64 )
    s.frm_r      = Wire( Bits3  )
    s.vl_r       = Wire( Bits64 )
    s.vtype_r    = Wire( Bits64 )
    s.vstart_r   = Wire( Bits64 )

    # Micro-step counters (LMUL register index 0..7, sub-pass, element/beat idx)
    s.reg_idx      = Wire( Bits4  )
    s.reg_cnt      = Wire( Bits4  )   # Effective LMUL register count (1..8)
    s.fp_half      = Wire( Bits1  )   # 0 = low 8x32b, 1 = high 8x32b (SEW=32)
    s.fp_started   = Wire( Bits1  )
    s.fp_lane_done = Wire( Bits8  )   # Per-lane completion latch (fixes mixed special/iterative FPU)
    s.fp_lane_res  = [ Wire( Bits64 ) for _ in range( NLANES ) ]
    s.fp_lane_ff   = [ Wire( Bits5  ) for _ in range( NLANES ) ]
    s.acc_fflags   = Wire( Bits5  )

    # Buffered mask-compare results across LMUL>1 (prevents vd==v0 clobber & preserves undisturbed bits)
    s.cmp_set_buf  = [ Wire( Bits64 ) for _ in range( NLANES ) ]
    s.cmp_act_buf  = [ Wire( Bits64 ) for _ in range( NLANES ) ]

    # Reduction & memory streaming state
    s.red_acc      = Wire( Bits64 )
    s.red_elem     = Wire( Bits10 )
    s.mem_is_st    = Wire( Bits1  )
    s.mem_strided  = Wire( Bits1  )
    s.mem_vm       = Wire( Bits1  )
    s.mem_stride_r = Wire( Bits64 )
    s.mem_eew      = Wire( Bits4  )   # Element width in bytes: 1, 2, 4, 8
    s.mem_beat     = Wire( Bits10 )   # Beat/element cursor
    s.mem_start_b  = Wire( Bits10 )   # Initial beat/element cursor (for VS dirty check)
    s.mem_sub_byte = Wire( Bits3  )   # Sub-byte offset (0..7) for unaligned masked/strided beats
    s.mem_total    = Wire( Bits10 )   # Total beats/elements
    s.mem_va_cur   = Wire( Bits64 )

    # Completion pulse registers (Layer 0 outputs)
    s.done_r         = Wire( Bits1  )
    s.done_we_x_r    = Wire( Bits1  )
    s.done_we_f_r    = Wire( Bits1  )
    s.done_rd_r      = Wire( Bits5  )
    s.done_val_r     = Wire( Bits64 )
    s.done_vcfg_r    = Wire( Bits1  )
    s.done_vl_r      = Wire( Bits64 )
    s.done_vtype_r   = Wire( Bits64 )
    s.done_vs_d_r    = Wire( Bits1  )
    s.done_ff_we_r   = Wire( Bits1  )
    s.done_ff_r      = Wire( Bits5  )
    s.done_trap_r    = Wire( Bits1  )
    s.done_trap_c_r  = Wire( Bits6  )
    s.done_trap_tv_r = Wire( Bits64 )

    # Combinational 8-lane integer SIMD writeback wires (keeps @update_ff loop tiny for Verilator 5.020)
    s.int_wb_en_w    = [ Wire( Bits1  ) for _ in range( NLANES ) ]
    s.int_wb_dat_w   = [ Wire( Bits64 ) for _ in range( NLANES ) ]
    s.int_cmp_bits_w = Wire( Bits64 )
    s.int_cmp_act_w  = Wire( Bits64 )
    s.int_is_cmp_w   = Wire( Bits1  )
    s.done_vst_we_r  = Wire( Bits1  )
    s.done_vst_r     = Wire( Bits64 )

    # Combinational helpers for FP lanes & memory beat data
    s.fp_all_done = Wire( Bits1 )

    #---------------------------------------------------------------------
    # 0. Layer-0 Registered Status & Completion Outputs (Acyclic)
    #---------------------------------------------------------------------

    @update
    def up_vec_status():
      s.busy           @= b1( 1 ) if s.state != b3( VS_IDLE ) else b1( 0 )
      s.done           @= s.done_r
      s.done_we_x      @= s.done_we_x_r
      s.done_we_f      @= s.done_we_f_r
      s.done_rd        @= s.done_rd_r
      s.done_val       @= s.done_val_r
      s.done_vcfg      @= s.done_vcfg_r
      s.done_vl        @= s.done_vl_r
      s.done_vtype     @= s.done_vtype_r
      s.done_vs_dirty  @= s.done_vs_d_r
      s.done_fflags_we @= s.done_ff_we_r
      s.done_fflags    @= s.done_ff_r
      s.done_trap      @= s.done_trap_r
      s.done_trap_c    @= s.done_trap_c_r
      s.done_trap_tv   @= s.done_trap_tv_r
      s.done_vstart_we @= s.done_vst_we_r
      s.done_vstart    @= s.done_vst_r

    #---------------------------------------------------------------------
    # 1. Combinational Drive of 8 Parallel FPU Lanes & Memory Request Port
    #---------------------------------------------------------------------

    @update
    def up_vec_drive():
      funct6 = s.inst_r[ 26:32 ]
      funct3 = s.inst_r[ 12:15 ]
      vs1_b  = s.inst_r[ 15:20 ]
      vs2_b  = s.inst_r[ 20:25 ]
      vd_b   = s.inst_r[ 7:12 ]
      vsew   = s.vtype_r[ 3:6 ]
      is_dbl = b1( 1 ) if vsew == b3( 3 ) else b1( 0 )

      # Map RVV FP funct6 to Fpu op + operand order
      fop    = b5( FPU_ADD )
      is_fvf = b1( 1 ) if funct3 == b3( 5 ) else b1( 0 )
      is_mac = b1( 0 )   # vd = op(vs1/fs1, vs2, vd)
      is_mad = b1( 0 )   # vd = op(vs1/fs1, vd, vs2)
      is_rev = b1( 0 )   # reverse operands (vfrsub / vfrdiv)
      is_red_fp = ( s.state == b3( VS_RED_EXEC ) ) & ( funct3 == b3( 1 ) )

      if   funct6 == b6( 0x00 ): fop = b5( FPU_ADD )
      elif funct6 == b6( 0x01 ): fop = b5( FPU_ADD )     # vfredusum
      elif funct6 == b6( 0x02 ): fop = b5( FPU_SUB )
      elif funct6 == b6( 0x03 ): fop = b5( FPU_ADD )     # vfredosum
      elif funct6 == b6( 0x04 ): fop = b5( FPU_MIN )
      elif funct6 == b6( 0x06 ): fop = b5( FPU_MAX )
      elif funct6 == b6( 0x08 ): fop = b5( FPU_SGNJ )
      elif funct6 == b6( 0x09 ): fop = b5( FPU_SGNJN )
      elif funct6 == b6( 0x0A ): fop = b5( FPU_SGNJX )
      elif funct6 == b6( 0x13 ): fop = b5( FPU_SQRT )    # vfsqrt.v
      elif funct6 == b6( 0x20 ): fop = b5( FPU_DIV )
      elif funct6 == b6( 0x21 ): fop = b5( FPU_DIV ); is_rev = b1( 1 )
      elif funct6 == b6( 0x24 ): fop = b5( FPU_MUL )
      elif funct6 == b6( 0x27 ): fop = b5( FPU_SUB ); is_rev = b1( 1 )
      elif funct6 == b6( 0x28 ): fop = b5( FPU_FMADD );  is_mad = b1( 1 )
      elif funct6 == b6( 0x29 ): fop = b5( FPU_FNMADD ); is_mad = b1( 1 )
      elif funct6 == b6( 0x2A ): fop = b5( FPU_FMSUB );  is_mad = b1( 1 )
      elif funct6 == b6( 0x2B ): fop = b5( FPU_FNMSUB ); is_mad = b1( 1 )
      elif funct6 == b6( 0x2C ): fop = b5( FPU_FMADD );  is_mac = b1( 1 )
      elif funct6 == b6( 0x2D ): fop = b5( FPU_FNMADD ); is_mac = b1( 1 )
      elif funct6 == b6( 0x2E ): fop = b5( FPU_FMSUB );  is_mac = b1( 1 )
      elif funct6 == b6( 0x2F ): fop = b5( FPU_FNMSUB ); is_mac = b1( 1 )

      ri5  = zext( s.reg_idx, 5 )
      r_s1 = vs1_b + ri5
      r_s2 = vs2_b + ri5
      r_vd = vd_b  + ri5

      fp_req = ( ( s.state == b3( VS_FP_EXEC ) ) & ( ~s.fp_started ) )

      # Default initializations to keep Verilog always_comb latch-free
      w_idx  = b4( 0 ); rl3   = b3( 0 )
      w2_64  = b64( 0 ); w1_64 = b64( 0 ); wd_64 = b64( 0 )
      w2_32  = b32( 0 ); w1_32 = b32( 0 ); wd_32 = b32( 0 )
      re     = b10( 0 ); r_reg = b5( 0 ); r_lane = b3( 0 )
      r_w64  = b64( 0 ); r_w32 = b32( 0 ); r_elem = b64( 0 )
      fa     = b64( 0 ); fb    = b64( 0 ); fc     = b64( 0 )
      eb     = b10( 0 ); s_reg = b5( 0 ); s_ln   = b3( 0 )
      w64    = b64( 0 ); sh    = b64( 0 ); s_dat  = b64( 0 )
      rem_b  = b10( 0 ); m_sz  = b4( 1 ); b_reg  = b5( 0 ); b_ln = b3( 0 )

      for lane in range( NLANES ):
        l3 = b3( lane )
        if is_dbl == b1( 1 ):
          v2_raw = s.vrf[ concat( r_s2, l3 ) ]
          v1_raw = s.fs1_r if is_fvf == b1( 1 ) else s.vrf[ concat( r_s1, l3 ) ]
          vd_raw = s.vrf[ concat( r_vd, l3 ) ]
        else:
          # SEW=32: 16 x binary32 elements per 512b reg; fp_half selects [0..7] or [8..15]
          # lane 0..7 maps to word idx = (fp_half*8 + lane) -> reg_lane = idx[1:4], hi32 = idx[0]
          w_idx  = concat( s.fp_half, l3 )
          rl3    = w_idx[ 1:4 ]
          w2_64  = s.vrf[ concat( r_s2, rl3 ) ]
          w1_64  = s.vrf[ concat( r_s1, rl3 ) ]
          wd_64  = s.vrf[ concat( r_vd, rl3 ) ]
          w2_32  = w2_64[ 32:64 ] if w_idx[ 0:1 ] == b1( 1 ) else w2_64[ 0:32 ]
          w1_32  = w1_64[ 32:64 ] if w_idx[ 0:1 ] == b1( 1 ) else w1_64[ 0:32 ]
          wd_32  = wd_64[ 32:64 ] if w_idx[ 0:1 ] == b1( 1 ) else wd_64[ 0:32 ]
          v2_raw = b64( NAN_BOX_PREFIX ) | zext( w2_32, 64 )
          v1_raw = s.fs1_r if is_fvf == b1( 1 ) else ( b64( NAN_BOX_PREFIX ) | zext( w1_32, 64 ) )
          vd_raw = b64( NAN_BOX_PREFIX ) | zext( wd_32, 64 )

        # Lane 0 also handles sequential FP reduction (`vfredusum`/`vfredosum`)
        if ( lane == 0 ) & ( is_red_fp == b1( 1 ) ):
          re = s.red_elem
          if is_dbl == b1( 1 ):
            r_reg  = vs2_b + zext( re[ 3:6 ], 5 )
            r_lane = re[ 0:3 ]
            r_elem = s.vrf[ concat( r_reg, r_lane ) ]
          else:
            r_reg  = vs2_b + zext( re[ 4:7 ], 5 )
            r_lane = re[ 1:4 ]
            r_w64  = s.vrf[ concat( r_reg, r_lane ) ]
            r_w32  = r_w64[ 32:64 ] if re[ 0:1 ] == b1( 1 ) else r_w64[ 0:32 ]
            r_elem = b64( NAN_BOX_PREFIX ) | zext( r_w32, 64 )
          s.vfpu[ 0 ].req_val   @= b1( 1 )
          s.vfpu[ 0 ].op        @= b5( FPU_ADD )
          s.vfpu[ 0 ].is_double @= is_dbl
          s.vfpu[ 0 ].rm        @= s.frm_r
          s.vfpu[ 0 ].a         @= s.red_acc
          s.vfpu[ 0 ].b         @= r_elem
          s.vfpu[ 0 ].c         @= b64( 0 )
        else:
          # Standard SIMD lane operand routing
          if is_mac == b1( 1 ):
            fa = v1_raw; fb = v2_raw; fc = vd_raw
          elif is_mad == b1( 1 ):
            fa = v1_raw; fb = vd_raw; fc = v2_raw
          elif is_rev == b1( 1 ):
            fa = v1_raw; fb = v2_raw; fc = b64( 0 )
          else:
            fa = v2_raw; fb = v1_raw; fc = b64( 0 )
          s.vfpu[ lane ].req_val   @= fp_req
          s.vfpu[ lane ].op        @= fop
          s.vfpu[ lane ].is_double @= is_dbl
          s.vfpu[ lane ].rm        @= s.frm_r
          s.vfpu[ lane ].a         @= fa
          s.vfpu[ lane ].b         @= fb
          s.vfpu[ lane ].c         @= fc

      cur_rdy = b8( 0 )
      for lane in range( NLANES ):
        if s.vfpu_rdy[ lane ] == b1( 1 ):
          cur_rdy = cur_rdy | ( b8( 1 ) << b8( lane ) )
      s.fp_all_done @= (
        b1( 1 ) if ( s.fp_lane_done | cur_rdy ) == b8( 0xFF ) else b1( 0 )
      )

      # Mask check for strided / masked memory beats
      m_v0w = s.vrf[ concat( b5( 0 ), s.mem_beat[ 6:9 ] ) ]
      m_act = (
        b1( 1 ) if ( ( s.mem_strided == b1( 0 ) ) | ( s.mem_vm == b1( 1 ) ) )
        else trunc( m_v0w >> zext( s.mem_beat[ 0:6 ], 64 ), 1 )
      )

      # Memory request drive (unit-stride 8B bursts or strided/masked EEW beats)
      elem_unaligned = (
        ( s.mem_strided == b1( 1 ) ) & (
          ( ( s.mem_eew == b4( 8 ) ) & ( s.mem_va_cur[ 0:3 ] != b3( 0 ) ) ) |
          ( ( s.mem_eew == b4( 4 ) ) & ( s.mem_va_cur[ 0:2 ] != b2( 0 ) ) ) |
          ( ( s.mem_eew == b4( 2 ) ) & ( s.mem_va_cur[ 0:1 ] != b1( 0 ) ) )
        )
      )
      s.mem_req_val  @= (
        m_act if s.state == b3( VS_MEM_REQ ) else b1( 0 )
      )
      s.mem_req_st   @= s.mem_is_st
      s.mem_req_va   @= (
        ( s.mem_va_cur + zext( s.mem_sub_byte, 64 ) )
        if elem_unaligned == b1( 1 ) else s.mem_va_cur
      )

      # Compute store data & size for current beat
      if s.mem_strided == b1( 1 ):
        # Strided / masked element-by-element: 1 element of size mem_eew (or 1B sub-beats when unaligned)
        eb    = s.mem_beat
        if   s.mem_eew == b4( 8 ):
          s_reg = vd_b + zext( eb[ 3:6 ], 5 )
          s_ln  = eb[ 0:3 ]
          s_dat = s.vrf[ concat( s_reg, s_ln ) ]
        elif s.mem_eew == b4( 4 ):
          s_reg = vd_b + zext( eb[ 4:7 ], 5 )
          s_ln  = eb[ 1:4 ]
          w64   = s.vrf[ concat( s_reg, s_ln ) ]
          s_dat = zext( w64[ 32:64 ] if eb[ 0:1 ] == b1( 1 ) else w64[ 0:32 ], 64 )
        elif s.mem_eew == b4( 2 ):
          s_reg = vd_b + zext( eb[ 5:8 ], 5 )
          s_ln  = eb[ 2:5 ]
          w64   = s.vrf[ concat( s_reg, s_ln ) ]
          sh    = zext( eb[ 0:2 ], 64 ) << b64( 4 )
          s_dat = ( w64 >> sh ) & b64( 0xFFFF )
        else:
          s_reg = vd_b + zext( eb[ 6:9 ], 5 )
          s_ln  = eb[ 3:6 ]
          w64   = s.vrf[ concat( s_reg, s_ln ) ]
          sh    = zext( eb[ 0:3 ], 64 ) << b64( 3 )
          s_dat = ( w64 >> sh ) & b64( 0xFF )
        if elem_unaligned == b1( 1 ):
          s.mem_req_size @= b4( 1 )
          s.mem_req_data @= (
            ( s_dat >> ( zext( s.mem_sub_byte, 64 ) << b64( 3 ) ) ) & b64( 0xFF )
          )
        else:
          s.mem_req_size @= s.mem_eew
          s.mem_req_data @= s_dat
      else:
        # Unmasked unit-stride: require BOTH VA and VRF cursor alignment for wide beats
        rem_b = s.mem_total - s.mem_beat
        if (
          ( rem_b >= b10( 8 ) ) &
          ( s.mem_va_cur[ 0:3 ] == b3( 0 ) ) &
          ( s.mem_beat[ 0:3 ] == b3( 0 ) )
        ):
          m_sz  = b4( 8 )
          b_reg = vd_b + zext( s.mem_beat[ 6:9 ], 5 )
          b_ln  = s.mem_beat[ 3:6 ]
          s_dat = s.vrf[ concat( b_reg, b_ln ) ]
        elif (
          ( rem_b >= b10( 4 ) ) &
          ( s.mem_va_cur[ 0:2 ] == b2( 0 ) ) &
          ( s.mem_beat[ 0:2 ] == b2( 0 ) )
        ):
          m_sz  = b4( 4 )
          b_reg = vd_b + zext( s.mem_beat[ 6:9 ], 5 )
          b_ln  = s.mem_beat[ 3:6 ]
          w64   = s.vrf[ concat( b_reg, b_ln ) ]
          s_dat = zext( w64[ 32:64 ] if s.mem_beat[ 2:3 ] == b1( 1 ) else w64[ 0:32 ], 64 )
        else:
          m_sz  = b4( 1 )
          b_reg = vd_b + zext( s.mem_beat[ 6:9 ], 5 )
          b_ln  = s.mem_beat[ 3:6 ]
          w64   = s.vrf[ concat( b_reg, b_ln ) ]
          sh    = zext( s.mem_beat[ 0:3 ], 64 ) << b64( 3 )
          s_dat = ( w64 >> sh ) & b64( 0xFF )
        s.mem_req_size @= m_sz
        s.mem_req_data @= s_dat

    #---------------------------------------------------------------------
    # 1b. Combinational 8-Lane Integer SIMD Execution Datapath (VS_INT_EXEC)
    #---------------------------------------------------------------------

    @update
    def up_vec_int_comb():
      funct6 = s.inst_r[ 26:32 ]
      funct3 = s.inst_r[ 12:15 ]
      vs1_b  = s.inst_r[ 15:20 ]
      vs2_b  = s.inst_r[ 20:25 ]
      vd_b   = s.inst_r[ 7:12 ]
      vm     = s.inst_r[ 25:26 ]
      vsew   = s.vtype_r[ 3:6 ]
      ri5    = zext( s.reg_idx, 5 )
      r_s1   = vs1_b + ri5
      r_s2   = vs2_b + ri5
      r_vd   = vd_b  + ri5

      imm5_s = sext( vs1_b, 64 )
      imm5_u = zext( vs1_b, 64 )
      is_vi  = funct3 == b3( 3 )
      is_vx  = ( funct3 == b3( 4 ) ) | ( funct3 == b3( 6 ) )
      is_mvf = ( funct3 == b3( 5 ) ) & ( funct6 == b6( 0x17 ) )
      is_opm = ( funct3 == b3( 2 ) ) | ( funct3 == b3( 6 ) )
      is_cmp = ( ~is_opm ) & ( ~is_mvf ) & ( funct6 >= b6( 0x18 ) ) & ( funct6 <= b6( 0x1F ) )
      is_vid = ( funct3 == b3( 2 ) ) & ( funct6 == b6( 0x14 ) ) & ( vs1_b == b5( 17 ) )

      cmp_bits = b64( 0 )
      cmp_act  = b64( 0 )

      for lane in range( NLANES ):
        l3   = b3( lane )
        v2_w = s.vrf[ concat( r_s2, l3 ) ]
        v1_w = s.vrf[ concat( r_s1, l3 ) ]
        vd_w = s.vrf[ concat( r_vd, l3 ) ]
        wb_e = b1( 0 )
        wb_d = vd_w

        if vsew == b3( 3 ):
          # --- SEW = 64: 1 x 64-bit element per lane (8 elements/reg) ---
          e_idx = ( zext( s.reg_idx, 10 ) << b10( 3 ) ) + b10( lane )
          v0_w  = s.vrf[ concat( b5( 0 ), e_idx[ 6:9 ] ) ]
          m_bit = b1( 1 ) if vm == b1( 1 ) else trunc( v0_w >> zext( e_idx[ 0:6 ], 64 ), 1 )
          act   = (
            ( zext( e_idx, 64 ) >= s.vstart_r ) &
            ( zext( e_idx, 64 ) < s.vl_r ) &
            ( m_bit == b1( 1 ) )
          )

          op_a  = v2_w
          if   is_mvf == b1( 1 ): op_b = s.fs1_r
          elif is_vi  == b1( 1 ): op_b = imm5_u if ( funct6 >= b6( 0x25 ) ) else imm5_s
          elif is_vx  == b1( 1 ): op_b = s.rs1_r
          else:                   op_b = v1_w

          a_neg = op_a[ 63:64 ]
          b_neg = op_b[ 63:64 ]
          s_lt  = ( b1( 1 ) if a_neg == b1( 1 ) else b1( 0 ) ) if ( a_neg != b_neg ) else ( b1( 1 ) if op_a < op_b else b1( 0 ) )
          u_lt  = b1( 1 ) if op_a < op_b else b1( 0 )
          eq    = b1( 1 ) if op_a == op_b else b1( 0 )

          res = vd_w
          if is_mvf == b1( 1 ):
            res = s.fs1_r
          elif is_vid == b1( 1 ):
            res = zext( e_idx, 64 )
          elif is_opm == b1( 1 ):
            if   funct6 == b6( 0x25 ): res = op_a * op_b                      # vmul
            elif funct6 == b6( 0x29 ): res = ( op_b * vd_w ) + op_a           # vmadd
            elif funct6 == b6( 0x2B ): res = op_a - ( op_b * vd_w )           # vnmsub
            elif funct6 == b6( 0x2D ): res = vd_w + ( op_b * op_a )           # vmacc
            elif funct6 == b6( 0x2F ): res = vd_w - ( op_b * op_a )           # vnmsac
          else:
            sh = op_b[ 0:6 ]
            if   funct6 == b6( 0x00 ): res = op_a + op_b
            elif funct6 == b6( 0x02 ): res = op_a - op_b
            elif funct6 == b6( 0x03 ): res = op_b - op_a
            elif funct6 == b6( 0x04 ): res = op_a if u_lt == b1( 1 ) else op_b
            elif funct6 == b6( 0x05 ): res = op_a if s_lt == b1( 1 ) else op_b
            elif funct6 == b6( 0x06 ): res = op_b if u_lt == b1( 1 ) else op_a
            elif funct6 == b6( 0x07 ): res = op_b if s_lt == b1( 1 ) else op_a
            elif funct6 == b6( 0x09 ): res = op_a & op_b
            elif funct6 == b6( 0x0A ): res = op_a | op_b
            elif funct6 == b6( 0x0B ): res = op_a ^ op_b
            elif funct6 == b6( 0x17 ): res = op_b                             # vmv.v.v/x/i
            elif funct6 == b6( 0x25 ): res = op_a << zext( sh, 64 )
            elif funct6 == b6( 0x28 ): res = op_a >> zext( sh, 64 )
            elif funct6 == b6( 0x29 ):
              sgn_fill = b64( 0xFFFFFFFFFFFFFFFF ) if a_neg == b1( 1 ) else b64( 0 )
              res = ( op_a >> zext( sh, 64 ) ) | ( sgn_fill << ( b64( 64 ) - zext( sh, 64 ) ) ) if sh != b6( 0 ) else op_a

          if is_cmp == b1( 1 ):
            c_b = b1( 0 )
            if   funct6 == b6( 0x18 ): c_b = eq
            elif funct6 == b6( 0x19 ): c_b = ~eq
            elif funct6 == b6( 0x1A ): c_b = u_lt
            elif funct6 == b6( 0x1B ): c_b = s_lt
            elif funct6 == b6( 0x1C ): c_b = u_lt | eq
            elif funct6 == b6( 0x1D ): c_b = s_lt | eq
            elif funct6 == b6( 0x1E ): c_b = ( ~u_lt ) & ( ~eq )
            elif funct6 == b6( 0x1F ): c_b = ( ~s_lt ) & ( ~eq )
            if act == b1( 1 ):
              bit_m   = b64( 1 ) << zext( e_idx[ 0:6 ], 64 )
              cmp_act = cmp_act | bit_m
              if c_b == b1( 1 ):
                cmp_bits = cmp_bits | bit_m
          elif act == b1( 1 ):
            wb_e = b1( 1 )
            wb_d = res

        elif vsew == b3( 2 ):
          # --- SEW = 32: 2 x 32-bit elements per 64-bit lane (16 elements/reg) ---
          out64 = vd_w
          for sub in range( 2 ):
            e_idx = ( zext( s.reg_idx, 10 ) << b10( 4 ) ) + b10( lane * 2 + sub )
            v0_w  = s.vrf[ concat( b5( 0 ), e_idx[ 6:9 ] ) ]
            m_bit = b1( 1 ) if vm == b1( 1 ) else trunc( v0_w >> zext( e_idx[ 0:6 ], 64 ), 1 )
            act   = (
              ( zext( e_idx, 64 ) >= s.vstart_r ) &
              ( zext( e_idx, 64 ) < s.vl_r ) &
              ( m_bit == b1( 1 ) )
            )

            a32 = v2_w[ 32:64 ] if sub == 1 else v2_w[ 0:32 ]
            d32 = vd_w[ 32:64 ] if sub == 1 else vd_w[ 0:32 ]
            if   is_mvf == b1( 1 ): b32_v = s.fs1_r[ 0:32 ]
            elif is_vi  == b1( 1 ): b32_v = trunc( imm5_u if ( funct6 >= b6( 0x25 ) ) else imm5_s, 32 )
            elif is_vx  == b1( 1 ): b32_v = s.rs1_r[ 0:32 ]
            else:                   b32_v = v1_w[ 32:64 ] if sub == 1 else v1_w[ 0:32 ]

            a_neg = a32[ 31:32 ]
            b_neg = b32_v[ 31:32 ]
            s_lt  = ( b1( 1 ) if a_neg == b1( 1 ) else b1( 0 ) ) if ( a_neg != b_neg ) else ( b1( 1 ) if a32 < b32_v else b1( 0 ) )
            u_lt  = b1( 1 ) if a32 < b32_v else b1( 0 )
            eq    = b1( 1 ) if a32 == b32_v else b1( 0 )

            r32 = d32
            if is_mvf == b1( 1 ):
              r32 = s.fs1_r[ 0:32 ]
            elif is_vid == b1( 1 ):
              r32 = zext( e_idx, 32 )
            elif is_opm == b1( 1 ):
              p32 = trunc( zext( a32, 64 ) * zext( b32_v, 64 ), 32 )
              pd3 = trunc( zext( b32_v, 64 ) * zext( d32, 64 ), 32 )
              if   funct6 == b6( 0x25 ): r32 = p32
              elif funct6 == b6( 0x29 ): r32 = pd3 + a32
              elif funct6 == b6( 0x2B ): r32 = a32 - pd3
              elif funct6 == b6( 0x2D ): r32 = d32 + p32
              elif funct6 == b6( 0x2F ): r32 = d32 - p32
            else:
              sh5 = b32_v[ 0:5 ]
              if   funct6 == b6( 0x00 ): r32 = a32 + b32_v
              elif funct6 == b6( 0x02 ): r32 = a32 - b32_v
              elif funct6 == b6( 0x03 ): r32 = b32_v - a32
              elif funct6 == b6( 0x04 ): r32 = a32 if u_lt == b1( 1 ) else b32_v
              elif funct6 == b6( 0x05 ): r32 = a32 if s_lt == b1( 1 ) else b32_v
              elif funct6 == b6( 0x06 ): r32 = b32_v if u_lt == b1( 1 ) else a32
              elif funct6 == b6( 0x07 ): r32 = b32_v if s_lt == b1( 1 ) else a32
              elif funct6 == b6( 0x09 ): r32 = a32 & b32_v
              elif funct6 == b6( 0x0A ): r32 = a32 | b32_v
              elif funct6 == b6( 0x0B ): r32 = a32 ^ b32_v
              elif funct6 == b6( 0x17 ): r32 = b32_v
              elif funct6 == b6( 0x25 ): r32 = a32 << zext( sh5, 32 )
              elif funct6 == b6( 0x28 ): r32 = a32 >> zext( sh5, 32 )
              elif funct6 == b6( 0x29 ):
                sf32 = b32( 0xFFFFFFFF ) if a_neg == b1( 1 ) else b32( 0 )
                r32 = ( a32 >> zext( sh5, 32 ) ) | ( sf32 << ( b32( 32 ) - zext( sh5, 32 ) ) ) if sh5 != b5( 0 ) else a32

            if is_cmp == b1( 1 ):
              c_b = b1( 0 )
              if   funct6 == b6( 0x18 ): c_b = eq
              elif funct6 == b6( 0x19 ): c_b = ~eq
              elif funct6 == b6( 0x1A ): c_b = u_lt
              elif funct6 == b6( 0x1B ): c_b = s_lt
              elif funct6 == b6( 0x1C ): c_b = u_lt | eq
              elif funct6 == b6( 0x1D ): c_b = s_lt | eq
              elif funct6 == b6( 0x1E ): c_b = ( ~u_lt ) & ( ~eq )
              elif funct6 == b6( 0x1F ): c_b = ( ~s_lt ) & ( ~eq )
              if act == b1( 1 ):
                bit_m   = b64( 1 ) << zext( e_idx[ 0:6 ], 64 )
                cmp_act = cmp_act | bit_m
                if c_b == b1( 1 ):
                  cmp_bits = cmp_bits | bit_m
            elif act == b1( 1 ):
              if sub == 0:
                out64 = ( out64 & b64( 0xFFFFFFFF00000000 ) ) | zext( r32, 64 )
              else:
                out64 = ( out64 & b64( 0x00000000FFFFFFFF ) ) | ( zext( r32, 64 ) << b64( 32 ) )
          if is_cmp == b1( 0 ):
            wb_e = b1( 1 )
            wb_d = out64

        elif vsew == b3( 1 ):
          # --- SEW = 16: 4 x 16-bit elements per 64-bit lane (32 elements/reg) ---
          out64 = vd_w
          for sub in range( 4 ):
            e_idx = ( zext( s.reg_idx, 10 ) << b10( 5 ) ) + b10( lane * 4 + sub )
            v0_w  = s.vrf[ concat( b5( 0 ), e_idx[ 6:9 ] ) ]
            m_bit = b1( 1 ) if vm == b1( 1 ) else trunc( v0_w >> zext( e_idx[ 0:6 ], 64 ), 1 )
            act   = (
              ( zext( e_idx, 64 ) >= s.vstart_r ) &
              ( zext( e_idx, 64 ) < s.vl_r ) &
              ( m_bit == b1( 1 ) )
            )
            sh16  = b64( sub * 16 )
            a16   = trunc( v2_w >> sh16, 16 )
            d16   = trunc( vd_w >> sh16, 16 )
            if   is_vi == b1( 1 ): b16_v = trunc( imm5_u if ( funct6 >= b6( 0x25 ) ) else imm5_s, 16 )
            elif is_vx == b1( 1 ): b16_v = s.rs1_r[ 0:16 ]
            else:                  b16_v = trunc( v1_w >> sh16, 16 )

            a_neg = a16[ 15:16 ]
            b_neg = b16_v[ 15:16 ]
            s_lt  = ( b1( 1 ) if a_neg == b1( 1 ) else b1( 0 ) ) if ( a_neg != b_neg ) else ( b1( 1 ) if a16 < b16_v else b1( 0 ) )
            u_lt  = b1( 1 ) if a16 < b16_v else b1( 0 )
            eq    = b1( 1 ) if a16 == b16_v else b1( 0 )

            r16 = d16
            if   is_vid == b1( 1 ): r16 = zext( e_idx, 16 )
            elif is_opm == b1( 1 ):
              p16  = trunc( zext( a16, 32 ) * zext( b16_v, 32 ), 16 )
              pd16 = trunc( zext( b16_v, 32 ) * zext( d16, 32 ), 16 )
              if   funct6 == b6( 0x25 ): r16 = p16
              elif funct6 == b6( 0x29 ): r16 = pd16 + a16
              elif funct6 == b6( 0x2B ): r16 = a16 - pd16
              elif funct6 == b6( 0x2D ): r16 = d16 + p16
              elif funct6 == b6( 0x2F ): r16 = d16 - p16
            else:
              sh4 = b16_v[ 0:4 ]
              if   funct6 == b6( 0x00 ): r16 = a16 + b16_v
              elif funct6 == b6( 0x02 ): r16 = a16 - b16_v
              elif funct6 == b6( 0x03 ): r16 = b16_v - a16
              elif funct6 == b6( 0x04 ): r16 = a16 if u_lt == b1( 1 ) else b16_v
              elif funct6 == b6( 0x05 ): r16 = a16 if s_lt == b1( 1 ) else b16_v
              elif funct6 == b6( 0x06 ): r16 = b16_v if u_lt == b1( 1 ) else a16
              elif funct6 == b6( 0x07 ): r16 = b16_v if s_lt == b1( 1 ) else a16
              elif funct6 == b6( 0x09 ): r16 = a16 & b16_v
              elif funct6 == b6( 0x0A ): r16 = a16 | b16_v
              elif funct6 == b6( 0x0B ): r16 = a16 ^ b16_v
              elif funct6 == b6( 0x17 ): r16 = b16_v
              elif funct6 == b6( 0x25 ): r16 = a16 << zext( sh4, 16 )
              elif funct6 == b6( 0x28 ): r16 = a16 >> zext( sh4, 16 )
              elif funct6 == b6( 0x29 ):
                sf16 = b16( 0xFFFF ) if a_neg == b1( 1 ) else b16( 0 )
                r16 = ( a16 >> zext( sh4, 16 ) ) | ( sf16 << ( b16( 16 ) - zext( sh4, 16 ) ) ) if sh4 != b4( 0 ) else a16
            if is_cmp == b1( 1 ):
              c_b = b1( 0 )
              if   funct6 == b6( 0x18 ): c_b = eq
              elif funct6 == b6( 0x19 ): c_b = ~eq
              elif funct6 == b6( 0x1A ): c_b = u_lt
              elif funct6 == b6( 0x1B ): c_b = s_lt
              elif funct6 == b6( 0x1C ): c_b = u_lt | eq
              elif funct6 == b6( 0x1D ): c_b = s_lt | eq
              elif funct6 == b6( 0x1E ): c_b = ( ~u_lt ) & ( ~eq )
              elif funct6 == b6( 0x1F ): c_b = ( ~s_lt ) & ( ~eq )
              if act == b1( 1 ):
                bit_m   = b64( 1 ) << zext( e_idx[ 0:6 ], 64 )
                cmp_act = cmp_act | bit_m
                if c_b == b1( 1 ):
                  cmp_bits = cmp_bits | bit_m
            elif act == b1( 1 ):
              m64   = b64( 0xFFFF ) << sh16
              out64 = ( out64 & ( ~m64 ) ) | ( zext( r16, 64 ) << sh16 )
          if is_cmp == b1( 0 ):
            wb_e = b1( 1 )
            wb_d = out64

        else:
          # --- SEW = 8: 8 x 8-bit elements per 64-bit lane (64 elements/reg) ---
          out64 = vd_w
          for sub in range( 8 ):
            e_idx = ( zext( s.reg_idx, 10 ) << b10( 6 ) ) + b10( lane * 8 + sub )
            v0_w  = s.vrf[ concat( b5( 0 ), e_idx[ 6:9 ] ) ]
            m_bit = b1( 1 ) if vm == b1( 1 ) else trunc( v0_w >> zext( e_idx[ 0:6 ], 64 ), 1 )
            act   = (
              ( zext( e_idx, 64 ) >= s.vstart_r ) &
              ( zext( e_idx, 64 ) < s.vl_r ) &
              ( m_bit == b1( 1 ) )
            )
            sh8   = b64( sub * 8 )
            a8    = trunc( v2_w >> sh8, 8 )
            d8    = trunc( vd_w >> sh8, 8 )
            if   is_vi == b1( 1 ): b8_v = trunc( imm5_u if ( funct6 >= b6( 0x25 ) ) else imm5_s, 8 )
            elif is_vx == b1( 1 ): b8_v = s.rs1_r[ 0:8 ]
            else:                  b8_v = trunc( v1_w >> sh8, 8 )

            a_neg = a8[ 7:8 ]
            b_neg = b8_v[ 7:8 ]
            s_lt  = ( b1( 1 ) if a_neg == b1( 1 ) else b1( 0 ) ) if ( a_neg != b_neg ) else ( b1( 1 ) if a8 < b8_v else b1( 0 ) )
            u_lt  = b1( 1 ) if a8 < b8_v else b1( 0 )
            eq    = b1( 1 ) if a8 == b8_v else b1( 0 )

            r8 = d8
            if   is_vid == b1( 1 ): r8 = trunc( e_idx, 8 )
            elif is_opm == b1( 1 ):
              p8  = trunc( zext( a8, 16 ) * zext( b8_v, 16 ), 8 )
              pd8 = trunc( zext( b8_v, 16 ) * zext( d8, 16 ), 8 )
              if   funct6 == b6( 0x25 ): r8 = p8
              elif funct6 == b6( 0x29 ): r8 = pd8 + a8
              elif funct6 == b6( 0x2B ): r8 = a8 - pd8
              elif funct6 == b6( 0x2D ): r8 = d8 + p8
              elif funct6 == b6( 0x2F ): r8 = d8 - p8
            else:
              sh3 = b8_v[ 0:3 ]
              if   funct6 == b6( 0x00 ): r8 = a8 + b8_v
              elif funct6 == b6( 0x02 ): r8 = a8 - b8_v
              elif funct6 == b6( 0x03 ): r8 = b8_v - a8
              elif funct6 == b6( 0x04 ): r8 = a8 if u_lt == b1( 1 ) else b8_v
              elif funct6 == b6( 0x05 ): r8 = a8 if s_lt == b1( 1 ) else b8_v
              elif funct6 == b6( 0x06 ): r8 = b8_v if u_lt == b1( 1 ) else a8
              elif funct6 == b6( 0x07 ): r8 = b8_v if s_lt == b1( 1 ) else a8
              elif funct6 == b6( 0x09 ): r8 = a8 & b8_v
              elif funct6 == b6( 0x0A ): r8 = a8 | b8_v
              elif funct6 == b6( 0x0B ): r8 = a8 ^ b8_v
              elif funct6 == b6( 0x17 ): r8 = b8_v
              elif funct6 == b6( 0x25 ): r8 = a8 << zext( sh3, 8 )
              elif funct6 == b6( 0x28 ): r8 = a8 >> zext( sh3, 8 )
              elif funct6 == b6( 0x29 ):
                sf8 = b8( 0xFF ) if a_neg == b1( 1 ) else b8( 0 )
                r8 = ( a8 >> zext( sh3, 8 ) ) | ( sf8 << ( b8( 8 ) - zext( sh3, 8 ) ) ) if sh3 != b3( 0 ) else a8
            if is_cmp == b1( 1 ):
              c_b = b1( 0 )
              if   funct6 == b6( 0x18 ): c_b = eq
              elif funct6 == b6( 0x19 ): c_b = ~eq
              elif funct6 == b6( 0x1A ): c_b = u_lt
              elif funct6 == b6( 0x1B ): c_b = s_lt
              elif funct6 == b6( 0x1C ): c_b = u_lt | eq
              elif funct6 == b6( 0x1D ): c_b = s_lt | eq
              elif funct6 == b6( 0x1E ): c_b = ( ~u_lt ) & ( ~eq )
              elif funct6 == b6( 0x1F ): c_b = ( ~s_lt ) & ( ~eq )
              if act == b1( 1 ):
                bit_m   = b64( 1 ) << zext( e_idx[ 0:6 ], 64 )
                cmp_act = cmp_act | bit_m
                if c_b == b1( 1 ):
                  cmp_bits = cmp_bits | bit_m
            elif act == b1( 1 ):
              m64   = b64( 0xFF ) << sh8
              out64 = ( out64 & ( ~m64 ) ) | ( zext( r8, 64 ) << sh8 )
          if is_cmp == b1( 0 ):
            wb_e = b1( 1 )
            wb_d = out64

        s.int_wb_en_w[ lane ]  @= wb_e
        s.int_wb_dat_w[ lane ] @= wb_d

      s.int_cmp_bits_w @= cmp_bits
      s.int_cmp_act_w  @= cmp_act
      s.int_is_cmp_w   @= is_cmp

    #---------------------------------------------------------------------
    # 2. Sequential RVV 1.0 Execution FSM & 512-Bit Vector Register File
    #---------------------------------------------------------------------

    @update_ff
    def up_vec_ff():
      if s.reset:
        s.state          <<= b3( VS_IDLE )
        s.inst_r         <<= b32( 0 )
        s.rs1_r          <<= b64( 0 )
        s.rs2_r          <<= b64( 0 )
        s.fs1_r          <<= b64( 0 )
        s.frm_r          <<= b3( 0 )
        s.vl_r           <<= b64( 0 )
        s.vtype_r        <<= b64( 0 )
        s.vstart_r       <<= b64( 0 )
        s.reg_idx        <<= b4( 0 )
        s.reg_cnt        <<= b4( 1 )
        s.fp_half        <<= b1( 0 )
        s.fp_started     <<= b1( 0 )
        s.fp_lane_done   <<= b8( 0 )
        for lane in range( NLANES ):
          s.fp_lane_res[ lane ] <<= b64( 0 )
          s.fp_lane_ff[ lane ]  <<= b5( 0 )
          s.cmp_set_buf[ lane ] <<= b64( 0 )
          s.cmp_act_buf[ lane ] <<= b64( 0 )
        s.acc_fflags     <<= b5( 0 )
        s.red_acc        <<= b64( 0 )
        s.red_elem       <<= b10( 0 )
        s.mem_is_st      <<= b1( 0 )
        s.mem_strided    <<= b1( 0 )
        s.mem_vm         <<= b1( 1 )
        s.mem_stride_r   <<= b64( 0 )
        s.mem_eew        <<= b4( 8 )
        s.mem_beat       <<= b10( 0 )
        s.mem_start_b    <<= b10( 0 )
        s.mem_sub_byte   <<= b3( 0 )
        s.mem_total      <<= b10( 0 )
        s.mem_va_cur     <<= b64( 0 )
        s.done_r         <<= b1( 0 )
        s.done_we_x_r    <<= b1( 0 )
        s.done_we_f_r    <<= b1( 0 )
        s.done_rd_r      <<= b5( 0 )
        s.done_val_r     <<= b64( 0 )
        s.done_vcfg_r    <<= b1( 0 )
        s.done_vl_r      <<= b64( 0 )
        s.done_vtype_r   <<= b64( 0 )
        s.done_vs_d_r    <<= b1( 0 )
        s.done_ff_we_r   <<= b1( 0 )
        s.done_ff_r      <<= b5( 0 )
        s.done_trap_r    <<= b1( 0 )
        s.done_trap_c_r  <<= b6( 0 )
        s.done_trap_tv_r <<= b64( 0 )
        s.done_vst_we_r  <<= b1( 0 )
        s.done_vst_r     <<= b64( 0 )
        for r in range( 32 ):
          for l in range( 8 ):
            s.vrf[ r * 8 + l ] <<= b64( 0 )
      else:
        # Clear single-cycle completion pulses by default
        s.done_r        <<= b1( 0 )
        s.done_we_x_r   <<= b1( 0 )
        s.done_we_f_r   <<= b1( 0 )
        s.done_vcfg_r   <<= b1( 0 )
        s.done_vs_d_r   <<= b1( 0 )
        s.done_ff_we_r  <<= b1( 0 )
        s.done_trap_r   <<= b1( 0 )
        s.done_vst_we_r <<= b1( 0 )

        if s.flush == b1( 1 ):
          s.state        <<= b3( VS_IDLE )
          s.fp_started   <<= b1( 0 )
          s.fp_lane_done <<= b8( 0 )
        elif s.state == b3( VS_IDLE ):
          if s.launch == b1( 1 ):
            op     = s.inst[ 0:7 ]
            rd     = s.inst[ 7:12 ]
            funct3 = s.inst[ 12:15 ]
            rs1    = s.inst[ 15:20 ]
            vs2    = s.inst[ 20:25 ]
            funct6 = s.inst[ 26:32 ]

            s.inst_r       <<= s.inst
            s.rs1_r        <<= s.rs1_val
            s.rs2_r        <<= s.rs2_val
            s.fs1_r        <<= s.fs1_val
            s.frm_r        <<= s.frm
            s.vl_r         <<= s.csr_vl
            s.vtype_r      <<= s.csr_vtype
            s.vstart_r     <<= s.csr_vstart
            s.reg_idx      <<= b4( 0 )
            s.fp_half      <<= b1( 0 )
            s.fp_started   <<= b1( 0 )
            s.fp_lane_done <<= b8( 0 )
            s.acc_fflags   <<= b5( 0 )
            s.mem_sub_byte <<= b3( 0 )
            for lane in range( NLANES ):
              s.cmp_set_buf[ lane ] <<= b64( 0 )
              s.cmp_act_buf[ lane ] <<= b64( 0 )

            # ----------------------------------------------------------
            # A. Vector Configuration (vsetvli / vsetivli / vsetvl) — 1 cycle!
            # ----------------------------------------------------------
            if ( op == b7( OP_VEC ) ) & ( funct3 == b3( 7 ) ):
              is_ivli = s.inst[ 30:32 ] == b2( 3 )
              is_vl   = s.inst[ 30:32 ] == b2( 2 )
              if is_ivli == b1( 1 ):
                raw_vt = zext( s.inst[ 20:30 ], 64 )
                avl    = zext( rs1, 64 )
              elif is_vl == b1( 1 ):
                raw_vt = s.rs2_val
                avl    = s.rs1_val
              else:
                raw_vt = zext( s.inst[ 20:31 ], 64 )
                avl    = s.rs1_val

              vlmul = raw_vt[ 0:3 ]
              vsew  = raw_vt[ 3:6 ]
              resv  = raw_vt[ 8:64 ]

              # Valid SEW in {8, 16, 32, 64} and LMUL != 4 (reserved)
              vt_ok = ( vsew <= b3( 3 ) ) & ( vlmul != b3( 4 ) ) & ( resv == b56( 0 ) )

              # Compute VLMAX = (VLEN=512 / SEW) * LMUL
              # Base elements per register: e8=64, e16=32, e32=16, e64=8
              if   vsew == b3( 0 ): base_e = b64( 64 )
              elif vsew == b3( 1 ): base_e = b64( 32 )
              elif vsew == b3( 2 ): base_e = b64( 16 )
              else:                 base_e = b64( 8 )

              if   vlmul == b3( 0 ): vlmax = base_e
              elif vlmul == b3( 1 ): vlmax = base_e << b64( 1 )
              elif vlmul == b3( 2 ): vlmax = base_e << b64( 2 )
              elif vlmul == b3( 3 ): vlmax = base_e << b64( 3 )
              elif vlmul == b3( 7 ): vlmax = base_e >> b64( 1 )
              elif vlmul == b3( 6 ): vlmax = base_e >> b64( 2 )
              elif vlmul == b3( 5 ): vlmax = base_e >> b64( 3 )
              else:                  vlmax = b64( 0 )

              # Compute previous VLMAX for RVV 1.0 §6.2 vsetvl* x0, x0 check
              old_vlmul = s.csr_vtype[ 0:3 ]
              old_vsew  = s.csr_vtype[ 3:6 ]
              if   old_vsew == b3( 0 ): old_be = b64( 64 )
              elif old_vsew == b3( 1 ): old_be = b64( 32 )
              elif old_vsew == b3( 2 ): old_be = b64( 16 )
              else:                     old_be = b64( 8 )
              if   old_vlmul == b3( 0 ): old_vlmax = old_be
              elif old_vlmul == b3( 1 ): old_vlmax = old_be << b64( 1 )
              elif old_vlmul == b3( 2 ): old_vlmax = old_be << b64( 2 )
              elif old_vlmul == b3( 3 ): old_vlmax = old_be << b64( 3 )
              elif old_vlmul == b3( 7 ): old_vlmax = old_be >> b64( 1 )
              elif old_vlmul == b3( 6 ): old_vlmax = old_be >> b64( 2 )
              elif old_vlmul == b3( 5 ): old_vlmax = old_be >> b64( 3 )
              else:                      old_vlmax = b64( 0 )

              if ( vt_ok == b1( 0 ) ) | ( vlmax == b64( 0 ) ):
                new_vl = b64( 0 )
                new_vt = b64( 0x8000000000000000 )   # vill = 1
              elif ( is_ivli == b1( 0 ) ) & ( rs1 == b5( 0 ) ) & ( rd == b5( 0 ) ):
                if ( s.csr_vtype[ 63:64 ] == b1( 1 ) ) | ( vlmax != old_vlmax ):
                  new_vl = b64( 0 )
                  new_vt = b64( 0x8000000000000000 )
                else:
                  new_vl = s.csr_vl
                  new_vt = raw_vt & b64( 0xFF )
              else:
                new_vt = raw_vt & b64( 0xFF )
                if ( is_ivli == b1( 0 ) ) & ( rs1 == b5( 0 ) ):
                  new_vl = vlmax
                else:
                  new_vl = vlmax if avl > vlmax else avl

              s.done_r        <<= b1( 1 )
              s.done_we_x_r   <<= b1( 1 ) if rd != b5( 0 ) else b1( 0 )
              s.done_rd_r     <<= rd
              s.done_val_r    <<= new_vl
              s.done_vcfg_r   <<= b1( 1 )
              s.done_vl_r     <<= new_vl
              s.done_vtype_r  <<= new_vt
              s.done_vs_d_r   <<= b1( 1 )
              s.done_vst_we_r <<= b1( 1 )
              s.done_vst_r    <<= b64( 0 )

            # ----------------------------------------------------------
            # B. Vector Loads & Stores (Unit-Stride / Whole-Reg / Strided)
            # ----------------------------------------------------------
            elif ( op == b7( OP_LOAD_FP ) ) | ( op == b7( OP_STORE_FP ) ):
              is_st    = b1( 1 ) if op == b7( OP_STORE_FP ) else b1( 0 )
              mop      = s.inst[ 26:28 ]
              umop     = s.inst[ 20:25 ]
              nf       = s.inst[ 29:32 ]
              vm_v     = s.inst[ 25:26 ]

              if   funct3 == b3( 0 ): eew = b4( 1 ); eew_exp = b5( 0 )
              elif funct3 == b3( 5 ): eew = b4( 2 ); eew_exp = b5( 1 )
              elif funct3 == b3( 6 ): eew = b4( 4 ); eew_exp = b5( 2 )
              else:                   eew = b4( 8 ); eew_exp = b5( 3 )

              is_whole = ( mop == b2( 0 ) ) & ( umop == b5( 8 ) )
              is_strd  = mop == b2( 2 )

              # RVV 1.0 §7.3 EMUL = (EEW / SEW) * LMUL must lie in [1/8, 8]
              # and vd/vs3 must be aligned to EMUL (or nf+1 for whole-reg).
              vlmul_m = s.csr_vtype[ 0:3 ]
              vsew_m  = s.csr_vtype[ 3:6 ]
              if   vlmul_m == b3( 0 ): lmul_p8 = b5( 8 )
              elif vlmul_m == b3( 1 ): lmul_p8 = b5( 9 )
              elif vlmul_m == b3( 2 ): lmul_p8 = b5( 10 )
              elif vlmul_m == b3( 3 ): lmul_p8 = b5( 11 )
              elif vlmul_m == b3( 7 ): lmul_p8 = b5( 7 )
              elif vlmul_m == b3( 6 ): lmul_p8 = b5( 6 )
              else:                    lmul_p8 = b5( 5 )
              emul_p8 = ( lmul_p8 + eew_exp ) - zext( vsew_m, 5 )
              emul_bad = (
                ( emul_p8 < b5( 5 ) ) | ( emul_p8 > b5( 11 ) ) |
                ( ( emul_p8 == b5( 9 )  ) & ( rd[ 0:1 ] != b1( 0 ) ) ) |
                ( ( emul_p8 == b5( 10 ) ) & ( rd[ 0:2 ] != b2( 0 ) ) ) |
                ( ( emul_p8 == b5( 11 ) ) & ( rd[ 0:3 ] != b3( 0 ) ) )
              )
              whole_bad = ( rd & zext( nf, 5 ) ) != b5( 0 )

              if (
                ( ( is_whole == b1( 0 ) ) & ( ( s.csr_vtype[ 63:64 ] == b1( 1 ) ) | emul_bad ) ) |
                ( ( is_whole == b1( 1 ) ) & whole_bad )
              ):
                # RVV 1.0 §3.4.3 / §7.3: vill == 1 or illegal EMUL/alignment traps
                s.done_r         <<= b1( 1 )
                s.done_trap_r    <<= b1( 1 )
                s.done_trap_c_r  <<= b6( CAUSE_ILLEGAL_INST )
                s.done_trap_tv_r <<= zext( s.inst, 64 )
              else:
                use_elem = is_strd | ( ( is_whole == b1( 0 ) ) & ( vm_v == b1( 0 ) ) )
                st_v     = s.rs2_val if is_strd == b1( 1 ) else zext( eew, 64 )
                vst10    = trunc( s.csr_vstart, 10 )

                if is_whole == b1( 1 ):
                  tot_b   = ( zext( nf, 10 ) + b10( 1 ) ) << b10( 6 )
                  start_b = b10( 0 )
                  va0     = s.rs1_val
                elif use_elem == b1( 1 ):
                  tot_b   = trunc( s.csr_vl, 10 )
                  start_b = vst10
                  va0     = s.rs1_val + ( s.csr_vstart * st_v )
                else:
                  if   eew == b4( 8 ):
                    tot_b   = trunc( s.csr_vl, 10 ) << b10( 3 )
                    start_b = vst10 << b10( 3 )
                  elif eew == b4( 4 ):
                    tot_b   = trunc( s.csr_vl, 10 ) << b10( 2 )
                    start_b = vst10 << b10( 2 )
                  elif eew == b4( 2 ):
                    tot_b   = trunc( s.csr_vl, 10 ) << b10( 1 )
                    start_b = vst10 << b10( 1 )
                  else:
                    tot_b   = trunc( s.csr_vl, 10 )
                    start_b = vst10
                  va0 = s.rs1_val + zext( start_b, 64 )

                if ( tot_b == b10( 0 ) ) | ( start_b >= tot_b ):
                  s.done_r        <<= b1( 1 )
                  s.done_vs_d_r   <<= ~is_st
                  s.done_vst_we_r <<= b1( 1 )
                  s.done_vst_r    <<= b64( 0 )
                else:
                  s.mem_is_st    <<= is_st
                  s.mem_strided  <<= use_elem
                  s.mem_vm       <<= b1( 1 ) if is_whole == b1( 1 ) else vm_v
                  s.mem_stride_r <<= st_v
                  s.mem_eew      <<= eew
                  s.mem_beat     <<= start_b
                  s.mem_start_b  <<= start_b
                  s.mem_sub_byte <<= b3( 0 )
                  s.mem_total    <<= tot_b
                  s.mem_va_cur   <<= va0
                  s.state        <<= b3( VS_MEM_REQ )

            # ----------------------------------------------------------
            # C. Vector Arithmetic / FP / Moves / Reductions (OP_VEC)
            # ----------------------------------------------------------
            elif s.csr_vtype[ 63:64 ] == b1( 1 ):
              # RVV 1.0 §3.4.3: vill == 1 raises Illegal Instruction
              s.done_r         <<= b1( 1 )
              s.done_trap_r    <<= b1( 1 )
              s.done_trap_c_r  <<= b6( CAUSE_ILLEGAL_INST )
              s.done_trap_tv_r <<= zext( s.inst, 64 )
            else:
              vlmul = s.csr_vtype[ 0:3 ]
              vsew  = s.csr_vtype[ 3:6 ]
              if   vlmul == b3( 1 ): rcnt = b4( 2 )
              elif vlmul == b3( 2 ): rcnt = b4( 4 )
              elif vlmul == b3( 3 ): rcnt = b4( 8 )
              else:                  rcnt = b4( 1 )
              s.reg_cnt <<= rcnt

              is_fp_op = ( funct3 == b3( 1 ) ) | ( funct3 == b3( 5 ) )
              is_red_op = (
                ( ( funct3 == b3( 1 ) ) & ( ( funct6 == b6( 0x01 ) ) | ( funct6 == b6( 0x03 ) ) ) ) |
                ( ( funct3 == b3( 2 ) ) & ( funct6 <= b6( 0x07 ) ) )
              )

              # RVV 1.0: FP ops require supported SEW (32/64 for Zve64d);
              # reductions trap illegal when vstart != 0 (§14.1).
              if ( is_fp_op & ( vsew < b3( 2 ) ) ) | ( is_red_op & ( s.csr_vstart != b64( 0 ) ) ):
                s.done_r         <<= b1( 1 )
                s.done_trap_r    <<= b1( 1 )
                s.done_trap_c_r  <<= b6( CAUSE_ILLEGAL_INST )
                s.done_trap_tv_r <<= zext( s.inst, 64 )
              # Single-cycle scalar <-> vector element 0 moves
              elif ( funct3 == b3( 2 ) ) & ( funct6 == b6( 0x10 ) ) & ( rs1 == b5( 0 ) ):
                # vmv.x.s rd, vs2 (sign-extend element 0 to XLEN)
                w0 = s.vrf[ concat( vs2, b3( 0 ) ) ]
                if   vsew == b3( 0 ): res_x = sext( w0[ 0:8 ], 64 )
                elif vsew == b3( 1 ): res_x = sext( w0[ 0:16 ], 64 )
                elif vsew == b3( 2 ): res_x = sext( w0[ 0:32 ], 64 )
                else:                 res_x = w0
                s.done_r      <<= b1( 1 )
                s.done_we_x_r <<= b1( 1 ) if rd != b5( 0 ) else b1( 0 )
                s.done_rd_r   <<= rd
                s.done_val_r  <<= res_x
              elif ( funct3 == b3( 6 ) ) & ( funct6 == b6( 0x10 ) ) & ( vs2 == b5( 0 ) ):
                # vmv.s.x vd, rs1 (write element 0 if vstart < vl)
                if s.csr_vstart < s.csr_vl:
                  old0 = s.vrf[ concat( rd, b3( 0 ) ) ]
                  if   vsew == b3( 0 ): nw0 = ( old0 & b64( 0xFFFFFFFFFFFFFF00 ) ) | ( s.rs1_val & b64( 0xFF ) )
                  elif vsew == b3( 1 ): nw0 = ( old0 & b64( 0xFFFFFFFFFFFF0000 ) ) | ( s.rs1_val & b64( 0xFFFF ) )
                  elif vsew == b3( 2 ): nw0 = ( old0 & b64( 0xFFFFFFFF00000000 ) ) | ( s.rs1_val & b64( 0xFFFFFFFF ) )
                  else:                 nw0 = s.rs1_val
                  s.vrf[ concat( rd, b3( 0 ) ) ] <<= nw0
                s.done_r        <<= b1( 1 )
                s.done_vs_d_r   <<= b1( 1 )
                s.done_vst_we_r <<= b1( 1 )
                s.done_vst_r    <<= b64( 0 )
              elif ( funct3 == b3( 1 ) ) & ( funct6 == b6( 0x10 ) ) & ( rs1 == b5( 0 ) ):
                # vfmv.f.s fd, vs2 (NaN-box binary32 if SEW=32)
                w0 = s.vrf[ concat( vs2, b3( 0 ) ) ]
                res_f = w0 if vsew == b3( 3 ) else ( b64( NAN_BOX_PREFIX ) | zext( w0[ 0:32 ], 64 ) )
                s.done_r      <<= b1( 1 )
                s.done_we_f_r <<= b1( 1 )
                s.done_rd_r   <<= rd
                s.done_val_r  <<= res_f
              elif ( funct3 == b3( 5 ) ) & ( funct6 == b6( 0x10 ) ) & ( vs2 == b5( 0 ) ):
                # vfmv.s.f vd, fs1 (write element 0 if vstart < vl)
                if s.csr_vstart < s.csr_vl:
                  old0 = s.vrf[ concat( rd, b3( 0 ) ) ]
                  nw0  = s.fs1_val if vsew == b3( 3 ) else ( ( old0 & b64( 0xFFFFFFFF00000000 ) ) | ( s.fs1_val & b64( 0xFFFFFFFF ) ) )
                  s.vrf[ concat( rd, b3( 0 ) ) ] <<= nw0
                s.done_r        <<= b1( 1 )
                s.done_vs_d_r   <<= b1( 1 )
                s.done_vst_we_r <<= b1( 1 )
                s.done_vst_r    <<= b64( 0 )
              elif ( funct3 == b3( 5 ) ) & ( funct6 == b6( 0x17 ) ) & ( vs2 == b5( 0 ) ):
                # vfmv.v.f vd, fs1 (splat scalar FP across active elements in 1 cycle/reg -> VS_INT_EXEC)
                s.state <<= b3( VS_INT_EXEC )
              elif ( funct3 == b3( 1 ) ) & ( ( funct6 == b6( 0x01 ) ) | ( funct6 == b6( 0x03 ) ) ):
                # FP reduction: vfredusum.vs / vfredosum.vs
                init_f = s.vrf[ concat( rs1, b3( 0 ) ) ]
                if vsew != b3( 3 ):
                  init_f = b64( NAN_BOX_PREFIX ) | zext( init_f[ 0:32 ], 64 )
                if s.csr_vl == b64( 0 ):
                  s.done_r      <<= b1( 1 )
                  s.done_vs_d_r <<= b1( 1 )
                else:
                  s.red_acc  <<= init_f
                  s.red_elem <<= b10( 0 )
                  s.state    <<= b3( VS_RED_EXEC )
              elif ( funct3 == b3( 2 ) ) & ( funct6 <= b6( 0x07 ) ):
                # Integer reductions: vredsum/and/or/xor/minu/min/maxu/max.vs
                init_i = s.vrf[ concat( rs1, b3( 0 ) ) ]
                if s.csr_vl == b64( 0 ):
                  s.done_r      <<= b1( 1 )
                  s.done_vs_d_r <<= b1( 1 )
                else:
                  s.red_acc  <<= init_i
                  s.red_elem <<= b10( 0 )
                  s.state    <<= b3( VS_RED_EXEC )
              elif ( funct3 == b3( 1 ) ) | ( funct3 == b3( 5 ) ):
                # 8-lane IEEE-754 Floating-Point SIMD (OPFVV / OPFVF)
                if s.csr_vl == b64( 0 ):
                  s.done_r      <<= b1( 1 )
                  s.done_vs_d_r <<= b1( 1 )
                else:
                  s.state <<= b3( VS_FP_EXEC )
              else:
                # 8-lane Integer SIMD / Compare / Move (OPIVV / OPIVX / OPIVI / OPMVV / OPMVX)
                if s.csr_vl == b64( 0 ):
                  s.done_r      <<= b1( 1 )
                  s.done_vs_d_r <<= b1( 1 )
                else:
                  s.state <<= b3( VS_INT_EXEC )

        # --------------------------------------------------------------
        # State: VS_INT_EXEC — 8 Parallel 64-Bit Integer SIMD Lanes
        # (1 cycle for LMUL=1, up to 8 cycles for LMUL=8!)
        # --------------------------------------------------------------
        elif s.state == b3( VS_INT_EXEC ):
          vd_b = s.inst_r[ 7:12 ]
          vsew = s.vtype_r[ 3:6 ]
          r_vd = vd_b + zext( s.reg_idx, 5 )

          for lane in range( NLANES ):
            if s.int_wb_en_w[ lane ] == b1( 1 ):
              s.vrf[ concat( r_vd, b3( lane ) ) ] <<= s.int_wb_dat_w[ lane ]

          if s.int_is_cmp_w == b1( 1 ):
            # Buffer mask-compare updates across LMUL>1 and commit atomically
            # on the final register pass so vd==v0 never clobbers unread mask
            # bits and masked-off / tail bits remain undisturbed (RVV 1.0 §3.4.3).
            if   vsew == b3( 0 ): cmp_lane = s.reg_idx[ 0:3 ]
            elif vsew == b3( 1 ): cmp_lane = concat( b1( 0 ), s.reg_idx[ 1:3 ] )
            elif vsew == b3( 2 ): cmp_lane = concat( b2( 0 ), s.reg_idx[ 2:3 ] )
            else:                 cmp_lane = b3( 0 )

            if ( s.reg_idx + b4( 1 ) ) >= s.reg_cnt:
              for lane in range( NLANES ):
                l3    = b3( lane )
                act_w = s.cmp_act_buf[ lane ] | ( s.int_cmp_act_w if l3 == cmp_lane else b64( 0 ) )
                set_w = s.cmp_set_buf[ lane ] | ( s.int_cmp_bits_w if l3 == cmp_lane else b64( 0 ) )
                if act_w != b64( 0 ):
                  old_w = s.vrf[ concat( vd_b, l3 ) ]
                  s.vrf[ concat( vd_b, l3 ) ] <<= ( old_w & ( ~act_w ) ) | ( set_w & act_w )
            else:
              s.cmp_act_buf[ cmp_lane ] <<= s.cmp_act_buf[ cmp_lane ] | s.int_cmp_act_w
              s.cmp_set_buf[ cmp_lane ] <<= s.cmp_set_buf[ cmp_lane ] | s.int_cmp_bits_w

          if ( s.reg_idx + b4( 1 ) ) >= s.reg_cnt:
            s.state         <<= b3( VS_IDLE )
            s.done_r        <<= b1( 1 )
            s.done_vs_d_r   <<= b1( 1 )
            s.done_vst_we_r <<= b1( 1 )
            s.done_vst_r    <<= b64( 0 )
          else:
            s.reg_idx <<= s.reg_idx + b4( 1 )

        # --------------------------------------------------------------
        # State: VS_FP_EXEC — 8 Parallel IEEE-754 FPU SIMD Lanes
        # (Per-lane completion latches prevent mixed-latency deadlock!)
        # --------------------------------------------------------------
        elif s.state == b3( VS_FP_EXEC ):
          vd_b   = s.inst_r[ 7:12 ]
          vm     = s.inst_r[ 25:26 ]
          vsew   = s.vtype_r[ 3:6 ]
          is_dbl = b1( 1 ) if vsew == b3( 3 ) else b1( 0 )
          ri5    = zext( s.reg_idx, 5 )
          r_vd   = vd_b + ri5

          if s.fp_all_done == b1( 0 ):
            s.fp_started <<= b1( 1 )
            new_ld = s.fp_lane_done
            for lane in range( NLANES ):
              if s.vfpu_rdy[ lane ] == b1( 1 ):
                new_ld = new_ld | ( b8( 1 ) << b8( lane ) )
                s.fp_lane_res[ lane ] <<= s.vfpu_out[ lane ]
                s.fp_lane_ff[ lane ]  <<= s.vfpu_ff[ lane ]
            s.fp_lane_done <<= new_ld
          else:
            s.fp_started   <<= b1( 0 )
            s.fp_lane_done <<= b8( 0 )
            ff_or = s.acc_fflags

            if is_dbl == b1( 1 ):
              for lane in range( NLANES ):
                l3    = b3( lane )
                e_idx = ( zext( s.reg_idx, 10 ) << b10( 3 ) ) + b10( lane )
                v0_w  = s.vrf[ concat( b5( 0 ), e_idx[ 6:9 ] ) ]
                m_bit = b1( 1 ) if vm == b1( 1 ) else trunc( v0_w >> zext( e_idx[ 0:6 ], 64 ), 1 )
                act   = (
                  ( zext( e_idx, 64 ) >= s.vstart_r ) &
                  ( zext( e_idx, 64 ) < s.vl_r ) &
                  ( m_bit == b1( 1 ) )
                )
                l_res = s.vfpu_out[ lane ] if s.vfpu_rdy[ lane ] == b1( 1 ) else s.fp_lane_res[ lane ]
                l_ff  = s.vfpu_ff[ lane ]  if s.vfpu_rdy[ lane ] == b1( 1 ) else s.fp_lane_ff[ lane ]
                if act == b1( 1 ):
                  s.vrf[ concat( r_vd, l3 ) ] <<= l_res
                  ff_or = ff_or | l_ff
              s.acc_fflags <<= ff_or
              if ( s.reg_idx + b4( 1 ) ) >= s.reg_cnt:
                s.state         <<= b3( VS_IDLE )
                s.done_r        <<= b1( 1 )
                s.done_vs_d_r   <<= b1( 1 )
                s.done_ff_we_r  <<= b1( 1 ) if ff_or != b5( 0 ) else b1( 0 )
                s.done_ff_r     <<= ff_or
                s.done_vst_we_r <<= b1( 1 )
                s.done_vst_r    <<= b64( 0 )
              else:
                s.reg_idx <<= s.reg_idx + b4( 1 )
            else:
              # SEW=32: write 8 x 32-bit results into 4 x 64-bit register lanes
              for pair in range( 4 ):
                rl3   = b3( pair ) if s.fp_half == b1( 0 ) else b3( pair + 4 )
                old64 = s.vrf[ concat( r_vd, rl3 ) ]
                new64 = old64

                e_lo  = ( zext( s.reg_idx, 10 ) << b10( 4 ) ) + ( b10( 8 ) if s.fp_half == b1( 1 ) else b10( 0 ) ) + b10( pair * 2 )
                e_hi  = e_lo + b10( 1 )
                v0_lo_w = s.vrf[ concat( b5( 0 ), e_lo[ 6:9 ] ) ]
                v0_hi_w = s.vrf[ concat( b5( 0 ), e_hi[ 6:9 ] ) ]
                m_lo  = b1( 1 ) if vm == b1( 1 ) else trunc( v0_lo_w >> zext( e_lo[ 0:6 ], 64 ), 1 )
                m_hi  = b1( 1 ) if vm == b1( 1 ) else trunc( v0_hi_w >> zext( e_hi[ 0:6 ], 64 ), 1 )
                a_lo  = (
                  ( zext( e_lo, 64 ) >= s.vstart_r ) &
                  ( zext( e_lo, 64 ) < s.vl_r ) &
                  ( m_lo == b1( 1 ) )
                )
                a_hi  = (
                  ( zext( e_hi, 64 ) >= s.vstart_r ) &
                  ( zext( e_hi, 64 ) < s.vl_r ) &
                  ( m_hi == b1( 1 ) )
                )
                r_lo  = s.vfpu_out[ pair * 2 ]     if s.vfpu_rdy[ pair * 2 ]     == b1( 1 ) else s.fp_lane_res[ pair * 2 ]
                r_hi  = s.vfpu_out[ pair * 2 + 1 ] if s.vfpu_rdy[ pair * 2 + 1 ] == b1( 1 ) else s.fp_lane_res[ pair * 2 + 1 ]
                f_lo  = s.vfpu_ff[ pair * 2 ]      if s.vfpu_rdy[ pair * 2 ]     == b1( 1 ) else s.fp_lane_ff[ pair * 2 ]
                f_hi  = s.vfpu_ff[ pair * 2 + 1 ]  if s.vfpu_rdy[ pair * 2 + 1 ] == b1( 1 ) else s.fp_lane_ff[ pair * 2 + 1 ]
                if a_lo == b1( 1 ):
                  new64 = ( new64 & b64( 0xFFFFFFFF00000000 ) ) | zext( r_lo[ 0:32 ], 64 )
                  ff_or = ff_or | f_lo
                if a_hi == b1( 1 ):
                  new64 = ( new64 & b64( 0x00000000FFFFFFFF ) ) | ( zext( r_hi[ 0:32 ], 64 ) << b64( 32 ) )
                  ff_or = ff_or | f_hi
                s.vrf[ concat( r_vd, rl3 ) ] <<= new64

              s.acc_fflags <<= ff_or
              if s.fp_half == b1( 0 ):
                s.fp_half <<= b1( 1 )
              else:
                s.fp_half <<= b1( 0 )
                if ( s.reg_idx + b4( 1 ) ) >= s.reg_cnt:
                  s.state         <<= b3( VS_IDLE )
                  s.done_r        <<= b1( 1 )
                  s.done_vs_d_r   <<= b1( 1 )
                  s.done_ff_we_r  <<= b1( 1 ) if ff_or != b5( 0 ) else b1( 0 )
                  s.done_ff_r     <<= ff_or
                  s.done_vst_we_r <<= b1( 1 )
                  s.done_vst_r    <<= b64( 0 )
                else:
                  s.reg_idx <<= s.reg_idx + b4( 1 )

        # --------------------------------------------------------------
        # State: VS_RED_EXEC — Exact Ordered/Unordered Vector Reductions
        # --------------------------------------------------------------
        elif s.state == b3( VS_RED_EXEC ):
          funct6 = s.inst_r[ 26:32 ]
          funct3 = s.inst_r[ 12:15 ]
          vs2_b  = s.inst_r[ 20:25 ]
          vd_b   = s.inst_r[ 7:12 ]
          vm     = s.inst_r[ 25:26 ]
          vsew   = s.vtype_r[ 3:6 ]

          re     = s.red_elem
          v0_w   = s.vrf[ concat( b5( 0 ), re[ 6:9 ] ) ]
          m_bit  = b1( 1 ) if vm == b1( 1 ) else trunc( v0_w >> zext( re[ 0:6 ], 64 ), 1 )
          nxt_e  = re + b10( 1 )
          last_e = zext( nxt_e, 64 ) >= s.vl_r

          if funct3 == b3( 1 ):
            # FP reduction via vfpu[0]
            new_acc = s.vfpu_out[ 0 ] if m_bit == b1( 1 ) else s.red_acc
            ff_or   = s.acc_fflags | ( s.vfpu_ff[ 0 ] if m_bit == b1( 1 ) else b5( 0 ) )
            s.red_acc    <<= new_acc
            s.acc_fflags <<= ff_or
            if last_e == b1( 1 ):
              old0 = s.vrf[ concat( vd_b, b3( 0 ) ) ]
              nw0  = new_acc if vsew == b3( 3 ) else ( ( old0 & b64( 0xFFFFFFFF00000000 ) ) | zext( new_acc[ 0:32 ], 64 ) )
              s.vrf[ concat( vd_b, b3( 0 ) ) ] <<= nw0
              s.state         <<= b3( VS_IDLE )
              s.done_r        <<= b1( 1 )
              s.done_vs_d_r   <<= b1( 1 )
              s.done_ff_we_r  <<= b1( 1 ) if ff_or != b5( 0 ) else b1( 0 )
              s.done_ff_r     <<= ff_or
              s.done_vst_we_r <<= b1( 1 )
              s.done_vst_r    <<= b64( 0 )
            else:
              s.red_elem <<= nxt_e
          else:
            # Integer reduction (SEW=8/16/32/64)
            if vsew == b3( 3 ):
              r_reg = vs2_b + zext( re[ 3:6 ], 5 )
              el    = s.vrf[ concat( r_reg, re[ 0:3 ] ) ]
              acc   = s.red_acc
            elif vsew == b3( 2 ):
              r_reg = vs2_b + zext( re[ 4:7 ], 5 )
              w64   = s.vrf[ concat( r_reg, re[ 1:4 ] ) ]
              el    = sext( w64[ 32:64 ] if re[ 0:1 ] == b1( 1 ) else w64[ 0:32 ], 64 )
              acc   = sext( s.red_acc[ 0:32 ], 64 )
            elif vsew == b3( 1 ):
              r_reg = vs2_b + zext( re[ 5:8 ], 5 )
              w64   = s.vrf[ concat( r_reg, re[ 2:5 ] ) ]
              sh64  = zext( re[ 0:2 ], 64 ) << b64( 4 )
              el16  = trunc( w64 >> sh64, 16 )
              el    = sext( el16, 64 )
              acc   = sext( s.red_acc[ 0:16 ], 64 )
            else:
              r_reg = vs2_b + zext( re[ 6:9 ], 5 )
              w64   = s.vrf[ concat( r_reg, re[ 3:6 ] ) ]
              sh64  = zext( re[ 0:3 ], 64 ) << b64( 3 )
              el8   = trunc( w64 >> sh64, 8 )
              el    = sext( el8, 64 )
              acc   = sext( s.red_acc[ 0:8 ], 64 )

            a_n  = acc[ 63:64 ]
            e_n  = el[ 63:64 ]
            s_lt = ( b1( 1 ) if e_n == b1( 1 ) else b1( 0 ) ) if ( e_n != a_n ) else ( b1( 1 ) if el < acc else b1( 0 ) )
            u_lt = b1( 1 ) if el < acc else b1( 0 )

            n_acc = acc
            if m_bit == b1( 1 ):
              if   funct6 == b6( 0x00 ): n_acc = acc + el
              elif funct6 == b6( 0x01 ): n_acc = acc & el
              elif funct6 == b6( 0x02 ): n_acc = acc | el
              elif funct6 == b6( 0x03 ): n_acc = acc ^ el
              elif funct6 == b6( 0x04 ): n_acc = el if u_lt == b1( 1 ) else acc
              elif funct6 == b6( 0x05 ): n_acc = el if s_lt == b1( 1 ) else acc
              elif funct6 == b6( 0x06 ): n_acc = acc if u_lt == b1( 1 ) else el
              elif funct6 == b6( 0x07 ): n_acc = acc if s_lt == b1( 1 ) else el

            s.red_acc <<= n_acc
            if last_e == b1( 1 ):
              old0 = s.vrf[ concat( vd_b, b3( 0 ) ) ]
              if   vsew == b3( 3 ): nw0 = n_acc
              elif vsew == b3( 2 ): nw0 = ( old0 & b64( 0xFFFFFFFF00000000 ) ) | zext( n_acc[ 0:32 ], 64 )
              elif vsew == b3( 1 ): nw0 = ( old0 & b64( 0xFFFFFFFFFFFF0000 ) ) | zext( n_acc[ 0:16 ], 64 )
              else:                 nw0 = ( old0 & b64( 0xFFFFFFFFFFFFFF00 ) ) | zext( n_acc[ 0:8 ], 64 )
              s.vrf[ concat( vd_b, b3( 0 ) ) ] <<= nw0
              s.state         <<= b3( VS_IDLE )
              s.done_r        <<= b1( 1 )
              s.done_vs_d_r   <<= b1( 1 )
              s.done_vst_we_r <<= b1( 1 )
              s.done_vst_r    <<= b64( 0 )
            else:
              s.red_elem <<= nxt_e

        # --------------------------------------------------------------
        # States: VS_MEM_REQ / VS_MEM_WAIT — Streaming Vector Loads/Stores
        # --------------------------------------------------------------
        elif s.state == b3( VS_MEM_REQ ):
          if s.mem_req_val == b1( 0 ):
            # Masked-off element (vm=0 & v0[beat]==0): skip without bus access or fault!
            nxt_b  = s.mem_beat + b10( 1 )
            nxt_va = s.mem_va_cur + s.mem_stride_r
            s.mem_sub_byte <<= b3( 0 )
            if nxt_b >= s.mem_total:
              s.state         <<= b3( VS_IDLE )
              s.done_r        <<= b1( 1 )
              s.done_vs_d_r   <<= ~s.mem_is_st
              s.done_vst_we_r <<= b1( 1 )
              s.done_vst_r    <<= b64( 0 )
            else:
              s.mem_beat   <<= nxt_b
              s.mem_va_cur <<= nxt_va
          elif s.mem_req_rdy == b1( 1 ):
            s.state <<= b3( VS_MEM_WAIT )

        elif s.state == b3( VS_MEM_WAIT ):
          if s.mem_resp_val == b1( 1 ):
            if s.mem_resp_exc == b1( 1 ):
              # Precise Sv39 page/access fault: record ELEMENT index in vstart (RVV 1.0 §3.7)
              if s.mem_strided == b1( 1 ):
                vst_elem = zext( s.mem_beat, 64 )
              elif s.mem_eew == b4( 8 ):
                vst_elem = zext( s.mem_beat >> b10( 3 ), 64 )
              elif s.mem_eew == b4( 4 ):
                vst_elem = zext( s.mem_beat >> b10( 2 ), 64 )
              elif s.mem_eew == b4( 2 ):
                vst_elem = zext( s.mem_beat >> b10( 1 ), 64 )
              else:
                vst_elem = zext( s.mem_beat, 64 )
              wrote_vrf = ( ~s.mem_is_st ) & (
                ( s.mem_beat > s.mem_start_b ) | ( s.mem_sub_byte != b3( 0 ) )
              )
              s.mem_sub_byte   <<= b3( 0 )
              s.state          <<= b3( VS_IDLE )
              s.done_r         <<= b1( 1 )
              s.done_trap_r    <<= b1( 1 )
              s.done_trap_c_r  <<= s.mem_resp_ec
              s.done_trap_tv_r <<= s.mem_resp_etv
              s.done_vst_we_r  <<= b1( 1 )
              s.done_vst_r     <<= vst_elem
              s.done_vs_d_r    <<= b1( 1 ) if ( wrote_vrf | ( vst_elem != s.vstart_r ) ) else b1( 0 )
            else:
              vd_b = s.inst_r[ 7:12 ]
              stay_elem = b1( 0 )
              if s.mem_strided == b1( 1 ):
                elem_unaligned = (
                  ( ( s.mem_eew == b4( 8 ) ) & ( s.mem_va_cur[ 0:3 ] != b3( 0 ) ) ) |
                  ( ( s.mem_eew == b4( 4 ) ) & ( s.mem_va_cur[ 0:2 ] != b2( 0 ) ) ) |
                  ( ( s.mem_eew == b4( 2 ) ) & ( s.mem_va_cur[ 0:1 ] != b1( 0 ) ) )
                )
                eb = s.mem_beat
                if elem_unaligned == b1( 1 ):
                  if s.mem_is_st == b1( 0 ):
                    if   s.mem_eew == b4( 8 ): bpos = ( eb << b10( 3 ) ) + zext( s.mem_sub_byte, 10 )
                    elif s.mem_eew == b4( 4 ): bpos = ( eb << b10( 2 ) ) + zext( s.mem_sub_byte, 10 )
                    else:                      bpos = ( eb << b10( 1 ) ) + zext( s.mem_sub_byte, 10 )
                    r_d   = vd_b + zext( bpos[ 6:9 ], 5 )
                    ln    = bpos[ 3:6 ]
                    old   = s.vrf[ concat( r_d, ln ) ]
                    sh64  = zext( bpos[ 0:3 ], 64 ) << b64( 3 )
                    msk64 = b64( 0xFF ) << sh64
                    s.vrf[ concat( r_d, ln ) ] <<= ( old & ( ~msk64 ) ) | ( ( s.mem_resp_data & b64( 0xFF ) ) << sh64 )
                  if ( zext( s.mem_sub_byte, 4 ) + b4( 1 ) ) < s.mem_eew:
                    s.mem_sub_byte <<= s.mem_sub_byte + b3( 1 )
                    stay_elem = b1( 1 )
                  else:
                    s.mem_sub_byte <<= b3( 0 )
                else:
                  if s.mem_is_st == b1( 0 ):
                    if s.mem_eew == b4( 8 ):
                      r_d = vd_b + zext( eb[ 3:6 ], 5 )
                      s.vrf[ concat( r_d, eb[ 0:3 ] ) ] <<= s.mem_resp_data
                    elif s.mem_eew == b4( 4 ):
                      r_d = vd_b + zext( eb[ 4:7 ], 5 )
                      ln  = eb[ 1:4 ]
                      old = s.vrf[ concat( r_d, ln ) ]
                      if eb[ 0:1 ] == b1( 0 ):
                        s.vrf[ concat( r_d, ln ) ] <<= ( old & b64( 0xFFFFFFFF00000000 ) ) | zext( s.mem_resp_data[ 0:32 ], 64 )
                      else:
                        s.vrf[ concat( r_d, ln ) ] <<= ( old & b64( 0x00000000FFFFFFFF ) ) | ( zext( s.mem_resp_data[ 0:32 ], 64 ) << b64( 32 ) )
                    elif s.mem_eew == b4( 2 ):
                      r_d = vd_b + zext( eb[ 5:8 ], 5 )
                      ln  = eb[ 2:5 ]
                      old = s.vrf[ concat( r_d, ln ) ]
                      sh64  = zext( eb[ 0:2 ], 64 ) << b64( 4 )
                      msk64 = b64( 0xFFFF ) << sh64
                      s.vrf[ concat( r_d, ln ) ] <<= ( old & ( ~msk64 ) ) | ( ( s.mem_resp_data & b64( 0xFFFF ) ) << sh64 )
                    else:
                      r_d = vd_b + zext( eb[ 6:9 ], 5 )
                      ln  = eb[ 3:6 ]
                      old = s.vrf[ concat( r_d, ln ) ]
                      sh64  = zext( eb[ 0:3 ], 64 ) << b64( 3 )
                      msk64 = b64( 0xFF ) << sh64
                      s.vrf[ concat( r_d, ln ) ] <<= ( old & ( ~msk64 ) ) | ( ( s.mem_resp_data & b64( 0xFF ) ) << sh64 )
                nxt_b  = s.mem_beat + b10( 1 )
                nxt_va = s.mem_va_cur + s.mem_stride_r
              else:
                step = zext( s.mem_req_size, 10 )
                if s.mem_is_st == b1( 0 ):
                  b_reg = vd_b + zext( s.mem_beat[ 6:9 ], 5 )
                  b_ln  = s.mem_beat[ 3:6 ]
                  if s.mem_req_size == b4( 8 ):
                    s.vrf[ concat( b_reg, b_ln ) ] <<= s.mem_resp_data
                  elif s.mem_req_size == b4( 4 ):
                    old = s.vrf[ concat( b_reg, b_ln ) ]
                    if s.mem_beat[ 2:3 ] == b1( 0 ):
                      s.vrf[ concat( b_reg, b_ln ) ] <<= ( old & b64( 0xFFFFFFFF00000000 ) ) | zext( s.mem_resp_data[ 0:32 ], 64 )
                    else:
                      s.vrf[ concat( b_reg, b_ln ) ] <<= ( old & b64( 0x00000000FFFFFFFF ) ) | ( zext( s.mem_resp_data[ 0:32 ], 64 ) << b64( 32 ) )
                  else:
                    old = s.vrf[ concat( b_reg, b_ln ) ]
                    sh64  = zext( s.mem_beat[ 0:3 ], 64 ) << b64( 3 )
                    msk64 = b64( 0xFF ) << sh64
                    s.vrf[ concat( b_reg, b_ln ) ] <<= ( old & ( ~msk64 ) ) | ( ( s.mem_resp_data & b64( 0xFF ) ) << sh64 )
                nxt_b  = s.mem_beat + step
                nxt_va = s.mem_va_cur + zext( step, 64 )

              if stay_elem == b1( 1 ):
                s.state <<= b3( VS_MEM_REQ )
              elif nxt_b >= s.mem_total:
                s.state         <<= b3( VS_IDLE )
                s.done_r        <<= b1( 1 )
                s.done_vs_d_r   <<= ~s.mem_is_st
                s.done_vst_we_r <<= b1( 1 )
                s.done_vst_r    <<= b64( 0 )
              else:
                s.mem_beat   <<= nxt_b
                s.mem_va_cur <<= nxt_va
                s.state      <<= b3( VS_MEM_REQ )
