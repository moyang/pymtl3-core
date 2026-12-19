"""
==========================================================================
disasm.py
==========================================================================
Pure-Python RV64GC (RV64IMAFDC + Zicsr + Zifencei + Privileged v1.12 +
Batten test CSRs) disassembler for ECE 4750 / Batten-style `line_trace()`.

Provides:
  - `expand_rvc(inst16)`: expands a 16-bit RV64C parcel to its canonical
    32-bit RV64GC encoding.
  - `disassemble_inst(bits)`: full compact assembly string for Decode /
    FSM line traces (e.g., `add x6, x5, x2`, `csrw proc2mngr, x11`).
  - `disassemble_inst_tiny(bits)`: fixed 4-character mnemonic for
    downstream pipeline stages (`ld  `, `add `, `addi`, `mul `, `bne `).

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

from typing import Dict

from .rv64_asm import CSR_MAP

#-------------------------------------------------------------------------
# Reverse CSR Name Table (prefer Batten & standard privileged names)
#-------------------------------------------------------------------------

_CSR_NAMES: Dict[ int, str ] = {
  0x001: "fflags",
  0x002: "frm",
  0x003: "fcsr",
  0x100: "sstatus",
  0x104: "sie",
  0x105: "stvec",
  0x106: "scounteren",
  0x140: "sscratch",
  0x141: "sepc",
  0x142: "scause",
  0x143: "stval",
  0x144: "sip",
  0x180: "satp",
  0x300: "mstatus",
  0x301: "misa",
  0x302: "medeleg",
  0x303: "mideleg",
  0x304: "mie",
  0x305: "mtvec",
  0x306: "mcounteren",
  0x340: "mscratch",
  0x341: "mepc",
  0x342: "mcause",
  0x343: "mtval",
  0x344: "mip",
  0x7c0: "proc2mngr",
  0x7c1: "stats_en",
  0xb00: "mcycle",
  0xb02: "minstret",
  0xc00: "cycle",
  0xc01: "time",
  0xc02: "instret",
  0xf11: "mvendorid",
  0xf12: "marchid",
  0xf13: "mimpid",
  0xf14: "mhartid",
  0xfc0: "mngr2proc",
  0xfc1: "numcores",
}

for _name, _addr in CSR_MAP.items():
  _CSR_NAMES.setdefault( _addr, _name )

#-------------------------------------------------------------------------
# Bit Helpers
#-------------------------------------------------------------------------

def _sext( val: int, width: int ) -> int:
  sign = 1 << ( width - 1 )
  mask = ( 1 << width ) - 1
  v    = val & mask
  return v - ( 1 << width ) if ( v & sign ) else v

def _csr_name( addr: int ) -> str:
  return _CSR_NAMES.get( addr & 0xfff, f"0x{addr & 0xfff:03x}" )

#-------------------------------------------------------------------------
# expand_rvc
#-------------------------------------------------------------------------
# Expands a 16-bit RV64C parcel into its canonical 32-bit RV64GC encoding
# (matching `RvcDecompressorRTL`); returns 0 for illegal encodings.

def expand_rvc( inst16: int ) -> int:
  c    = inst16 & 0xffff
  quad = c & 0x3
  if quad == 3:
    return inst16 & 0xffffffff

  f3       = ( c >> 13 ) & 0x7
  rd_p     = 8 + ( ( c >> 2 ) & 0x7 )
  rs1_p    = 8 + ( ( c >> 7 ) & 0x7 )
  rs2_p    = rd_p
  rd_full  = ( c >> 7 ) & 0x1f
  rs2_full = ( c >> 2 ) & 0x1f

  if quad == 0:
    if f3 == 0:
      nzuimm = (
        ( ( ( c >> 7 ) & 0xf ) << 6 ) |
        ( ( ( c >> 11 ) & 0x3 ) << 4 ) |
        ( ( ( c >> 5 ) & 0x1 ) << 3 ) |
        ( ( ( c >> 6 ) & 0x1 ) << 2 )
      )
      if nzuimm == 0:
        return 0
      return ( nzuimm << 20 ) | ( 2 << 15 ) | ( rd_p << 7 ) | 0x13
    if f3 in ( 1, 3, 5, 7 ):
      uimm = (
        ( ( ( c >> 5 ) & 0x3 ) << 6 ) |
        ( ( ( c >> 10 ) & 0x7 ) << 3 )
      )
      if f3 == 1:
        return (
          ( uimm << 20 ) | ( rs1_p << 15 ) | ( 3 << 12 ) |
          ( rd_p << 7 ) | 0x07
        )
      if f3 == 3:
        return (
          ( uimm << 20 ) | ( rs1_p << 15 ) | ( 3 << 12 ) |
          ( rd_p << 7 ) | 0x03
        )
      op = 0x27 if f3 == 5 else 0x23
      return (
        ( ( uimm >> 5 ) << 25 ) | ( rs2_p << 20 ) | ( rs1_p << 15 ) |
        ( 3 << 12 ) | ( ( uimm & 0x1f ) << 7 ) | op
      )
    if f3 in ( 2, 6 ):
      uimm = (
        ( ( ( c >> 5 ) & 0x1 ) << 6 ) |
        ( ( ( c >> 10 ) & 0x7 ) << 3 ) |
        ( ( ( c >> 6 ) & 0x1 ) << 2 )
      )
      if f3 == 2:
        return (
          ( uimm << 20 ) | ( rs1_p << 15 ) | ( 2 << 12 ) |
          ( rd_p << 7 ) | 0x03
        )
      return (
        ( ( uimm >> 5 ) << 25 ) | ( rs2_p << 20 ) | ( rs1_p << 15 ) |
        ( 2 << 12 ) | ( ( uimm & 0x1f ) << 7 ) | 0x23
      )
    return 0

  if quad == 1:
    imm6  = ( ( ( c >> 12 ) & 1 ) << 5 ) | ( ( c >> 2 ) & 0x1f )
    imm12 = _sext( imm6, 6 ) & 0xfff
    if f3 == 0:
      return ( imm12 << 20 ) | ( rd_full << 15 ) | ( rd_full << 7 ) | 0x13
    if f3 == 1:
      if rd_full == 0:
        return 0
      return ( imm12 << 20 ) | ( rd_full << 15 ) | ( rd_full << 7 ) | 0x1b
    if f3 == 2:
      return ( imm12 << 20 ) | ( rd_full << 7 ) | 0x13
    if f3 == 3:
      if imm6 == 0:
        return 0
      if rd_full == 2:
        nz = (
          ( ( ( c >> 12 ) & 1 ) << 9 ) | ( ( ( c >> 3 ) & 3 ) << 7 ) |
          ( ( ( c >> 5 ) & 1 ) << 6 ) | ( ( ( c >> 2 ) & 1 ) << 5 ) |
          ( ( ( c >> 6 ) & 1 ) << 4 )
        )
        nz12 = _sext( nz, 10 ) & 0xfff
        return ( nz12 << 20 ) | ( 2 << 15 ) | ( 2 << 7 ) | 0x13
      u20 = _sext( imm6, 6 ) & 0xfffff
      return ( u20 << 12 ) | ( rd_full << 7 ) | 0x37
    if f3 == 4:
      sub = ( c >> 10 ) & 0x3
      if sub == 0:
        return (
          ( imm6 << 20 ) | ( rs1_p << 15 ) | ( 5 << 12 ) |
          ( rs1_p << 7 ) | 0x13
        )
      if sub == 1:
        return (
          ( ( 0x10 << 6 ) | imm6 ) << 20 |
          ( rs1_p << 15 ) | ( 5 << 12 ) | ( rs1_p << 7 ) | 0x13
        )
      if sub == 2:
        return (
          ( imm12 << 20 ) | ( rs1_p << 15 ) | ( 7 << 12 ) |
          ( rs1_p << 7 ) | 0x13
        )
      b12  = ( c >> 12 ) & 1
      op2  = ( c >> 5 ) & 3
      if b12 == 0:
        tbl = {
          0: ( 0x20, 0 ), 1: ( 0x00, 4 ),
          2: ( 0x00, 6 ), 3: ( 0x00, 7 ),
        }
        f7, rf3 = tbl[ op2 ]
        return (
          ( f7 << 25 ) | ( rs2_p << 20 ) | ( rs1_p << 15 ) |
          ( rf3 << 12 ) | ( rs1_p << 7 ) | 0x33
        )
      if op2 == 0:
        return (
          ( 0x20 << 25 ) | ( rs2_p << 20 ) | ( rs1_p << 15 ) |
          ( rs1_p << 7 ) | 0x3b
        )
      if op2 == 1:
        return ( rs2_p << 20 ) | ( rs1_p << 15 ) | ( rs1_p << 7 ) | 0x3b
      return 0
    if f3 == 5:
      off = (
        ( ( ( c >> 12 ) & 1 ) << 11 ) | ( ( ( c >> 8 ) & 1 ) << 10 ) |
        ( ( ( c >> 9 ) & 3 ) << 8 ) | ( ( ( c >> 6 ) & 1 ) << 7 ) |
        ( ( ( c >> 7 ) & 1 ) << 6 ) | ( ( ( c >> 2 ) & 1 ) << 5 ) |
        ( ( ( c >> 11 ) & 1 ) << 4 ) | ( ( ( c >> 3 ) & 7 ) << 1 )
      )
      j = _sext( off, 12 )
      return (
        ( ( ( j >> 20 ) & 1 ) << 31 ) | ( ( ( j >> 1 ) & 0x3ff ) << 21 ) |
        ( ( ( j >> 11 ) & 1 ) << 20 ) | ( ( ( j >> 12 ) & 0xff ) << 12 ) |
        0x6f
      )
    if f3 in ( 6, 7 ):
      off = (
        ( ( ( c >> 12 ) & 1 ) << 8 ) | ( ( ( c >> 5 ) & 3 ) << 6 ) |
        ( ( ( c >> 2 ) & 1 ) << 5 ) | ( ( ( c >> 10 ) & 3 ) << 3 ) |
        ( ( ( c >> 3 ) & 3 ) << 1 )
      )
      b  = _sext( off, 9 )
      bf = 0 if f3 == 6 else 1
      return (
        ( ( ( b >> 12 ) & 1 ) << 31 ) | ( ( ( b >> 5 ) & 0x3f ) << 25 ) |
        ( rs1_p << 15 ) | ( bf << 12 ) |
        ( ( ( b >> 1 ) & 0xf ) << 8 ) | ( ( ( b >> 11 ) & 1 ) << 7 ) | 0x63
      )
    return 0

  # Quadrant 2
  sh6 = ( ( ( c >> 12 ) & 1 ) << 5 ) | ( ( c >> 2 ) & 0x1f )
  if f3 == 0:
    return (
      ( sh6 << 20 ) | ( rd_full << 15 ) | ( 1 << 12 ) |
      ( rd_full << 7 ) | 0x13
    )
  if f3 in ( 1, 3 ):
    uimm = (
      ( ( ( c >> 2 ) & 0x7 ) << 6 ) | ( ( ( c >> 12 ) & 1 ) << 5 ) |
      ( ( ( c >> 5 ) & 0x3 ) << 3 )
    )
    op = 0x07 if f3 == 1 else 0x03
    if f3 == 3 and rd_full == 0:
      return 0
    return ( uimm << 20 ) | ( 2 << 15 ) | ( 3 << 12 ) | ( rd_full << 7 ) | op
  if f3 == 2:
    if rd_full == 0:
      return 0
    uimm = (
      ( ( ( c >> 2 ) & 0x3 ) << 6 ) | ( ( ( c >> 12 ) & 1 ) << 5 ) |
      ( ( ( c >> 4 ) & 0x7 ) << 2 )
    )
    return ( uimm << 20 ) | ( 2 << 15 ) | ( 2 << 12 ) | ( rd_full << 7 ) | 0x03
  if f3 == 4:
    b12 = ( c >> 12 ) & 1
    if b12 == 0:
      if rs2_full == 0:
        if rd_full == 0:
          return 0
        return ( rd_full << 15 ) | 0x67
      return ( rs2_full << 20 ) | ( rd_full << 7 ) | 0x33
    if rd_full == 0 and rs2_full == 0:
      return 0x00100073
    if rs2_full == 0:
      return ( rd_full << 15 ) | ( 1 << 7 ) | 0x67
    return ( rs2_full << 20 ) | ( rd_full << 15 ) | ( rd_full << 7 ) | 0x33
  if f3 in ( 5, 7 ):
    uimm = ( ( ( c >> 7 ) & 0x7 ) << 6 ) | ( ( ( c >> 10 ) & 0x7 ) << 3 )
    op   = 0x27 if f3 == 5 else 0x23
    return (
      ( ( uimm >> 5 ) << 25 ) | ( rs2_full << 20 ) | ( 2 << 15 ) |
      ( 3 << 12 ) | ( ( uimm & 0x1f ) << 7 ) | op
    )
  if f3 == 6:
    uimm = ( ( ( c >> 7 ) & 0x3 ) << 6 ) | ( ( ( c >> 9 ) & 0xf ) << 2 )
    return (
      ( ( uimm >> 5 ) << 25 ) | ( rs2_full << 20 ) | ( 2 << 15 ) |
      ( 2 << 12 ) | ( ( uimm & 0x1f ) << 7 ) | 0x23
    )
  return 0

#-------------------------------------------------------------------------
# Decode Helper Tables
#-------------------------------------------------------------------------

_OP_REG_NAMES = {
  ( 0x00, 0 ): "add",    ( 0x20, 0 ): "sub",   ( 0x00, 1 ): "sll",
  ( 0x00, 2 ): "slt",    ( 0x00, 3 ): "sltu",  ( 0x00, 4 ): "xor",
  ( 0x00, 5 ): "srl",    ( 0x20, 5 ): "sra",   ( 0x00, 6 ): "or",
  ( 0x00, 7 ): "and",
  ( 0x01, 0 ): "mul",    ( 0x01, 1 ): "mulh",  ( 0x01, 2 ): "mulhsu",
  ( 0x01, 3 ): "mulhu",  ( 0x01, 4 ): "div",   ( 0x01, 5 ): "divu",
  ( 0x01, 6 ): "rem",    ( 0x01, 7 ): "remu",
}

_OP_REG32_NAMES = {
  ( 0x00, 0 ): "addw",   ( 0x20, 0 ): "subw",  ( 0x00, 1 ): "sllw",
  ( 0x00, 5 ): "srlw",   ( 0x20, 5 ): "sraw",
  ( 0x01, 0 ): "mulw",   ( 0x01, 4 ): "divw",  ( 0x01, 5 ): "divuw",
  ( 0x01, 6 ): "remw",   ( 0x01, 7 ): "remuw",
}

_LOAD_NAMES = {
  0: "lb", 1: "lh", 2: "lw", 3: "ld", 4: "lbu", 5: "lhu", 6: "lwu",
}

_STORE_NAMES = { 0: "sb", 1: "sh", 2: "sw", 3: "sd" }

_BR_NAMES = { 0: "beq", 1: "bne", 4: "blt", 5: "bge", 6: "bltu", 7: "bgeu" }

_AMO_NAMES = {
  0x00: "amoadd",  0x01: "amoswap", 0x02: "lr",      0x03: "sc",
  0x04: "amoxor",  0x08: "amoor",   0x0c: "amoand",
  0x10: "amomin",  0x14: "amomax",  0x18: "amominu", 0x1c: "amomaxu",
}

_AMO_TINY = {
  0x00: "amo+", 0x01: "amos", 0x02: "lr  ", 0x03: "sc  ",
  0x04: "amox", 0x08: "amo|", 0x0c: "amo&",
  0x10: "amo<", 0x14: "amo>", 0x18: "am<u", 0x1c: "am>u",
}

#-------------------------------------------------------------------------
# Core Decoder -> (full_str, tiny_4char)
#-------------------------------------------------------------------------

def _decode_pair( bits: int ):
  w = int( bits ) & 0xffffffff
  if ( w & 0x3 ) != 0x3:
    w = expand_rvc( w & 0xffff )
  if w == 0:
    return ( "ill", "ill!" )

  op  = w & 0x7f
  rd  = ( w >> 7 ) & 0x1f
  f3  = ( w >> 12 ) & 0x7
  rs1 = ( w >> 15 ) & 0x1f
  rs2 = ( w >> 20 ) & 0x1f
  f7  = ( w >> 25 ) & 0x7f

  imm_i = _sext( w >> 20, 12 )
  imm_s = _sext( ( ( w >> 25 ) << 5 ) | rd, 12 )
  imm_b = _sext(
    ( ( ( w >> 31 ) & 1 ) << 12 ) | ( ( ( w >> 7 ) & 1 ) << 11 ) |
    ( ( ( w >> 25 ) & 0x3f ) << 5 ) | ( ( ( w >> 8 ) & 0xf ) << 1 ),
    13,
  )
  imm_u = ( w >> 12 ) & 0xfffff
  imm_j = _sext(
    ( ( ( w >> 31 ) & 1 ) << 20 ) | ( ( ( w >> 12 ) & 0xff ) << 12 ) |
    ( ( ( w >> 20 ) & 1 ) << 11 ) | ( ( ( w >> 21 ) & 0x3ff ) << 1 ),
    21,
  )

  if w == 0x00000013:
    return ( "nop", "nop " )

  if op == 0x37:
    return ( f"lui x{rd}, 0x{imm_u:x}", "lui " )
  if op == 0x17:
    return ( f"auipc x{rd}, 0x{imm_u:x}", "auip" )
  if op == 0x6f:
    if rd == 0:
      return ( f"j {imm_j:+d}", "j   " )
    return ( f"jal x{rd}, {imm_j:+d}", "jal " )
  if op == 0x67:
    if rd == 0 and rs1 == 1 and imm_i == 0:
      return ( "ret", "ret " )
    return ( f"jalr x{rd}, {imm_i}(x{rs1})", "jalr" )
  if op == 0x63:
    mn = _BR_NAMES.get( f3, "br?" )
    return ( f"{mn} x{rs1}, x{rs2}, {imm_b:+d}", mn.ljust( 4 )[ :4 ] )
  if op == 0x03:
    mn = _LOAD_NAMES.get( f3, "ld?" )
    return ( f"{mn} x{rd}, {imm_i}(x{rs1})", mn.ljust( 4 )[ :4 ] )
  if op == 0x07:
    mn = "flw" if f3 == 2 else ( "fld" if f3 == 3 else "fl?" )
    return ( f"{mn} f{rd}, {imm_i}(x{rs1})", mn.ljust( 4 )[ :4 ] )
  if op == 0x23:
    mn = _STORE_NAMES.get( f3, "st?" )
    return ( f"{mn} x{rs2}, {imm_s}(x{rs1})", mn.ljust( 4 )[ :4 ] )
  if op == 0x27:
    mn = "fsw" if f3 == 2 else ( "fsd" if f3 == 3 else "fs?" )
    return ( f"{mn} f{rs2}, {imm_s}(x{rs1})", mn.ljust( 4 )[ :4 ] )

  if op == 0x13:
    sh6 = ( w >> 20 ) & 0x3f
    if f3 == 0:
      return ( f"addi x{rd}, x{rs1}, {imm_i}", "addi" )
    if f3 == 1:
      return ( f"slli x{rd}, x{rs1}, {sh6}", "slli" )
    if f3 == 2:
      return ( f"slti x{rd}, x{rs1}, {imm_i}", "slti" )
    if f3 == 3:
      return ( f"sltiu x{rd}, x{rs1}, {imm_i}", "sltu" )
    if f3 == 4:
      return ( f"xori x{rd}, x{rs1}, {imm_i}", "xori" )
    if f3 == 5:
      mn = "srai" if ( w >> 30 ) & 1 else "srli"
      return ( f"{mn} x{rd}, x{rs1}, {sh6}", mn )
    if f3 == 6:
      return ( f"ori x{rd}, x{rs1}, {imm_i}", "ori " )
    if f3 == 7:
      return ( f"andi x{rd}, x{rs1}, {imm_i}", "andi" )

  if op == 0x1b:
    sh5 = ( w >> 20 ) & 0x1f
    if f3 == 0:
      return ( f"addiw x{rd}, x{rs1}, {imm_i}", "addw" )
    if f3 == 1:
      return ( f"slliw x{rd}, x{rs1}, {sh5}", "sllw" )
    if f3 == 5:
      mn = "sraiw" if ( w >> 30 ) & 1 else "srliw"
      tn = "sraw"  if ( w >> 30 ) & 1 else "srlw"
      return ( f"{mn} x{rd}, x{rs1}, {sh5}", tn )

  if op == 0x33:
    mn = _OP_REG_NAMES.get( ( f7, f3 ), "alu?" )
    return ( f"{mn} x{rd}, x{rs1}, x{rs2}", mn.ljust( 4 )[ :4 ] )

  if op == 0x3b:
    mn = _OP_REG32_NAMES.get( ( f7, f3 ), "alw?" )
    return ( f"{mn} x{rd}, x{rs1}, x{rs2}", mn.ljust( 4 )[ :4 ] )

  if op == 0x0f:
    if f3 == 1:
      return ( "fence.i", "fnci" )
    return ( "fence", "fenc" )

  if op == 0x2f:
    f5  = f7 >> 2
    sfx = ".w" if f3 == 2 else ".d"
    mn  = _AMO_NAMES.get( f5, "amo?" ) + sfx
    tn  = _AMO_TINY.get( f5, "amo?" )
    if f5 == 0x02:
      return ( f"{mn} x{rd}, (x{rs1})", tn )
    return ( f"{mn} x{rd}, x{rs2}, (x{rs1})", tn )

  if op in ( 0x43, 0x47, 0x4b, 0x4f ):
    fma_map = {
      0x43: "fmadd", 0x47: "fmsub", 0x4b: "fnmsub", 0x4f: "fnmadd",
    }
    base = fma_map[ op ]
    sfx  = ".d" if ( f7 & 3 ) == 1 else ".s"
    rs3  = f7 >> 2
    return ( f"{base}{sfx} f{rd}, f{rs1}, f{rs2}, f{rs3}", "fma " )

  if op == 0x53:
    sfx = ".d" if ( f7 & 1 ) == 1 else ".s"
    hi  = f7 >> 2
    if hi == 0x00:
      return ( f"fadd{sfx} f{rd}, f{rs1}, f{rs2}", "fadd" )
    if hi == 0x01:
      return ( f"fsub{sfx} f{rd}, f{rs1}, f{rs2}", "fsub" )
    if hi == 0x02:
      return ( f"fmul{sfx} f{rd}, f{rs1}, f{rs2}", "fmul" )
    if hi == 0x03:
      return ( f"fdiv{sfx} f{rd}, f{rs1}, f{rs2}", "fdiv" )
    if hi == 0x0b:
      return ( f"fsqrt{sfx} f{rd}, f{rs1}", "fsqr" )
    if hi == 0x04:
      sg = { 0: "fsgnj", 1: "fsgnjn", 2: "fsgnjx" }.get( f3, "fsgn" )
      return ( f"{sg}{sfx} f{rd}, f{rs1}, f{rs2}", "fsgn" )
    if hi == 0x05:
      mn = "fmin" if f3 == 0 else "fmax"
      return ( f"{mn}{sfx} f{rd}, f{rs1}, f{rs2}", mn )
    if hi == 0x08:
      mn = "fcvt.d.s" if ( f7 & 1 ) else "fcvt.s.d"
      return ( f"{mn} f{rd}, f{rs1}", "fcvt" )
    if hi == 0x14:
      cm = { 0: "fle", 1: "flt", 2: "feq" }.get( f3, "fcmp" )
      return ( f"{cm}{sfx} x{rd}, f{rs1}, f{rs2}", cm.ljust( 4 )[ :4 ] )
    if hi == 0x18:
      it = { 0: "w", 1: "wu", 2: "l", 3: "lu" }.get( rs2, "?" )
      return ( f"fcvt.{it}{sfx} x{rd}, f{rs1}", "fcvt" )
    if hi == 0x1a:
      it = { 0: "w", 1: "wu", 2: "l", 3: "lu" }.get( rs2, "?" )
      return ( f"fcvt{sfx}.{it} f{rd}, x{rs1}", "fcvt" )
    if hi == 0x1c:
      if f3 == 1:
        return ( f"fclass{sfx} x{rd}, f{rs1}", "fcls" )
      mn = "fmv.x.d" if ( f7 & 1 ) else "fmv.x.w"
      return ( f"{mn} x{rd}, f{rs1}", "fmv " )
    if hi == 0x1e:
      mn = "fmv.d.x" if ( f7 & 1 ) else "fmv.w.x"
      return ( f"{mn} f{rd}, x{rs1}", "fmv " )
    return ( f"fp(0x{w:08x})", "fp? " )

  if op == 0x73:
    if f3 == 0:
      if w == 0x00000073:
        return ( "ecall",  "ecal" )
      if w == 0x00100073:
        return ( "ebreak", "ebrk" )
      if w == 0x30200073:
        return ( "mret",   "mret" )
      if w == 0x10200073:
        return ( "sret",   "sret" )
      if w == 0x10500073:
        return ( "wfi",    "wfi " )
      if f7 == 0x09:
        return ( f"sfence.vma x{rs1}, x{rs2}", "sfnc" )
      return ( f"sys(0x{w:08x})", "sys " )
    cname = _csr_name( ( w >> 20 ) & 0xfff )
    if f3 == 1 and rd == 0:
      return ( f"csrw {cname}, x{rs1}", "csrw" )
    if f3 == 2 and rs1 == 0:
      return ( f"csrr x{rd}, {cname}", "csrr" )
    if f3 == 5 and rd == 0:
      return ( f"csrwi {cname}, {rs1}", "csrw" )
    cmn = {
      1: "csrrw", 2: "csrrs", 3: "csrrc",
      5: "csrrwi", 6: "csrrsi", 7: "csrrci",
    }.get( f3, "csr?" )
    if f3 >= 5:
      return ( f"{cmn} x{rd}, {cname}, {rs1}", cmn[ :4 ] )
    return ( f"{cmn} x{rd}, {cname}, x{rs1}", cmn[ :4 ] )

  return ( f"0x{w:08x}", "????" )

#-------------------------------------------------------------------------
# disassemble_inst
#-------------------------------------------------------------------------
# Return compact assembly string for a 16-bit RV64C or 32-bit RV64GC word.

def disassemble_inst( bits: int ) -> str:
  return _decode_pair( bits )[ 0 ]

#-------------------------------------------------------------------------
# disassemble_inst_tiny
#-------------------------------------------------------------------------
# Return exact 4-character ECE 4750 tiny mnemonic for line traces.

def disassemble_inst_tiny( bits: int ) -> str:
  return _decode_pair( bits )[ 1 ]
