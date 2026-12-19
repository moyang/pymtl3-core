"""
==========================================================================
rv64_asm.py
==========================================================================
Self-contained pure-Python RV64GC assembler with classic Batten / ECE 4750
inline manager stream annotations (`< input` for `.mngr2proc`, `> expected`
for `.proc2mngr`).

Produces a `pymtl3.stdlib.proc.SparseMemoryImage` with `.text`, `.data`,
`.mngr2proc` (64-bit LE), and `.proc2mngr` (64-bit LE) sections — requiring
no external assembler or linker.

Author : Yanghui Ou
  Date : Dec 19, 2026
"""

import re
import struct
from typing import Dict, List, Optional, Tuple, Union

from pymtl3.stdlib.proc.SparseMemoryImage import SparseMemoryImage

from ..rtl.defs import (
  CSR_CYCLE,
  CSR_FCSR,
  CSR_FFLAGS,
  CSR_FRM,
  CSR_INSTRET,
  CSR_MCAUSE,
  CSR_MCYCLE,
  CSR_MEDELEG,
  CSR_MEPC,
  CSR_MHARTID,
  CSR_MIDELEG,
  CSR_MIE,
  CSR_MINSTRET,
  CSR_MIP,
  CSR_MISA,
  CSR_MNGR2PROC,
  CSR_MSCRATCH,
  CSR_MSTATUS,
  CSR_MTVAL,
  CSR_MTVEC,
  CSR_NUMCORES,
  CSR_PROC2MNGR,
  CSR_SATP,
  CSR_SCAUSE,
  CSR_SEPC,
  CSR_SIE,
  CSR_SIP,
  CSR_SSCRATCH,
  CSR_SSTATUS,
  CSR_STATS_EN,
  CSR_STVAL,
  CSR_STVEC,
  CSR_TIME,
)

#-------------------------------------------------------------------------
# Register & CSR Maps
#-------------------------------------------------------------------------

XREG_MAP: Dict[ str, int ] = { f"x{i}": i for i in range( 32 ) }
XREG_MAP.update( {
  "zero": 0,  "ra": 1,  "sp": 2,  "gp": 3,  "tp": 4,
  "t0"  : 5,  "t1": 6,  "t2": 7,
  "s0"  : 8,  "fp": 8,  "s1": 9,
  "a0"  : 10, "a1": 11, "a2": 12, "a3": 13,
  "a4"  : 14, "a5": 15, "a6": 16, "a7": 17,
  "s2"  : 18, "s3": 19, "s4": 20, "s5": 21,
  "s6"  : 22, "s7": 23, "s8": 24, "s9": 25,
  "s10" : 26, "s11": 27,
  "t3"  : 28, "t4": 29, "t5": 30, "t6": 31,
} )

FREG_MAP: Dict[ str, int ] = { f"f{i}": i for i in range( 32 ) }
FREG_MAP.update( {
  "ft0" : 0,  "ft1" : 1,  "ft2" : 2,  "ft3" : 3,
  "ft4" : 4,  "ft5" : 5,  "ft6" : 6,  "ft7" : 7,
  "fs0" : 8,  "fs1" : 9,
  "fa0" : 10, "fa1" : 11, "fa2" : 12, "fa3" : 13,
  "fa4" : 14, "fa5" : 15, "fa6" : 16, "fa7" : 17,
  "fs2" : 18, "fs3" : 19, "fs4" : 20, "fs5" : 21,
  "fs6" : 22, "fs7" : 23, "fs8" : 24, "fs9" : 25,
  "fs10": 26, "fs11": 27,
  "ft8" : 28, "ft9" : 29, "ft10": 30, "ft11": 31,
} )

CSR_MAP: Dict[ str, int ] = {
  "proc2mngr": CSR_PROC2MNGR,
  "stats_en" : CSR_STATS_EN,
  "mngr2proc": CSR_MNGR2PROC,
  "numcores" : CSR_NUMCORES,
  "coreid"   : CSR_MHARTID,
  "mhartid"  : CSR_MHARTID,
  "fflags"   : CSR_FFLAGS,
  "frm"      : CSR_FRM,
  "fcsr"     : CSR_FCSR,
  "sstatus"  : CSR_SSTATUS,
  "sie"      : CSR_SIE,
  "stvec"    : CSR_STVEC,
  "sscratch" : CSR_SSCRATCH,
  "sepc"     : CSR_SEPC,
  "scause"   : CSR_SCAUSE,
  "stval"    : CSR_STVAL,
  "sip"      : CSR_SIP,
  "satp"     : CSR_SATP,
  "mstatus"  : CSR_MSTATUS,
  "misa"     : CSR_MISA,
  "medeleg"  : CSR_MEDELEG,
  "mideleg"  : CSR_MIDELEG,
  "mie"      : CSR_MIE,
  "mtvec"    : CSR_MTVEC,
  "mscratch" : CSR_MSCRATCH,
  "mepc"     : CSR_MEPC,
  "mcause"   : CSR_MCAUSE,
  "mtval"    : CSR_MTVAL,
  "mip"      : CSR_MIP,
  "mcycle"   : CSR_MCYCLE,
  "minstret" : CSR_MINSTRET,
  "cycle"    : CSR_CYCLE,
  "time"     : CSR_TIME,
  "instret"  : CSR_INSTRET,
}

RM_MAP: Dict[ str, int ] = {
  "rne": 0, "rtz": 1, "rdn": 2, "rup": 3, "rmm": 4, "dyn": 7,
}

#-------------------------------------------------------------------------
# Low-level Encoders
#-------------------------------------------------------------------------

def _enc_r( opcode, rd, funct3, rs1, rs2, funct7 ):
  return (
    ( ( funct7 & 0x7f ) << 25 ) | ( ( rs2 & 0x1f ) << 20 ) |
    ( ( rs1 & 0x1f ) << 15 ) | ( ( funct3 & 0x7 ) << 12 ) |
    ( ( rd & 0x1f ) << 7 ) | ( opcode & 0x7f )
  )

def _enc_r4( opcode, rd, rm, rs1, rs2, rs3, fmt ):
  return (
    ( ( rs3 & 0x1f ) << 27 ) | ( ( fmt & 0x3 ) << 25 ) |
    ( ( rs2 & 0x1f ) << 20 ) | ( ( rs1 & 0x1f ) << 15 ) |
    ( ( rm & 0x7 ) << 12 ) | ( ( rd & 0x1f ) << 7 ) | ( opcode & 0x7f )
  )

def _enc_i( opcode, rd, funct3, rs1, imm ):
  return (
    ( ( imm & 0xfff ) << 20 ) | ( ( rs1 & 0x1f ) << 15 ) |
    ( ( funct3 & 0x7 ) << 12 ) | ( ( rd & 0x1f ) << 7 ) |
    ( opcode & 0x7f )
  )

def _enc_s( opcode, funct3, rs1, rs2, imm ):
  return (
    ( ( ( imm >> 5 ) & 0x7f ) << 25 ) | ( ( rs2 & 0x1f ) << 20 ) |
    ( ( rs1 & 0x1f ) << 15 ) | ( ( funct3 & 0x7 ) << 12 ) |
    ( ( imm & 0x1f ) << 7 ) | ( opcode & 0x7f )
  )

def _enc_b( opcode, funct3, rs1, rs2, imm ):
  b12   = ( imm >> 12 ) & 0x1
  b10_5 = ( imm >>  5 ) & 0x3f
  b4_1  = ( imm >>  1 ) & 0xf
  b11   = ( imm >> 11 ) & 0x1
  return (
    ( b12 << 31 ) | ( b10_5 << 25 ) | ( ( rs2 & 0x1f ) << 20 ) |
    ( ( rs1 & 0x1f ) << 15 ) | ( ( funct3 & 0x7 ) << 12 ) |
    ( b4_1 << 8 ) | ( b11 << 7 ) | ( opcode & 0x7f )
  )

def _enc_u( opcode, rd, imm20 ):
  return (
    ( ( imm20 & 0xfffff ) << 12 ) |
    ( ( rd & 0x1f ) << 7 ) | ( opcode & 0x7f )
  )

def _enc_j( opcode, rd, imm ):
  b20    = ( imm >> 20 ) & 0x1
  b10_1  = ( imm >>  1 ) & 0x3ff
  b11    = ( imm >> 11 ) & 0x1
  b19_12 = ( imm >> 12 ) & 0xff
  return (
    ( b20 << 31 ) | ( b10_1 << 21 ) | ( b11 << 20 ) |
    ( b19_12 << 12 ) | ( ( rd & 0x1f ) << 7 ) | ( opcode & 0x7f )
  )

#-------------------------------------------------------------------------
# Instruction Tables
#-------------------------------------------------------------------------

_R_OPS = {
  "add"   : ( 0x33, 0, 0x00 ), "sub"   : ( 0x33, 0, 0x20 ),
  "sll"   : ( 0x33, 1, 0x00 ), "slt"   : ( 0x33, 2, 0x00 ),
  "sltu"  : ( 0x33, 3, 0x00 ), "xor"   : ( 0x33, 4, 0x00 ),
  "srl"   : ( 0x33, 5, 0x00 ), "sra"   : ( 0x33, 5, 0x20 ),
  "or"    : ( 0x33, 6, 0x00 ), "and"   : ( 0x33, 7, 0x00 ),
  "addw"  : ( 0x3b, 0, 0x00 ), "subw"  : ( 0x3b, 0, 0x20 ),
  "sllw"  : ( 0x3b, 1, 0x00 ), "srlw"  : ( 0x3b, 5, 0x00 ),
  "sraw"  : ( 0x3b, 5, 0x20 ),
  "mul"   : ( 0x33, 0, 0x01 ), "mulh"  : ( 0x33, 1, 0x01 ),
  "mulhsu": ( 0x33, 2, 0x01 ), "mulhu" : ( 0x33, 3, 0x01 ),
  "div"   : ( 0x33, 4, 0x01 ), "divu"  : ( 0x33, 5, 0x01 ),
  "rem"   : ( 0x33, 6, 0x01 ), "remu"  : ( 0x33, 7, 0x01 ),
  "mulw"  : ( 0x3b, 0, 0x01 ), "divw"  : ( 0x3b, 4, 0x01 ),
  "divuw" : ( 0x3b, 5, 0x01 ), "remw"  : ( 0x3b, 6, 0x01 ),
  "remuw" : ( 0x3b, 7, 0x01 ),
}

_I_ALU_OPS = {
  "addi" : ( 0x13, 0 ), "slti" : ( 0x13, 2 ), "sltiu": ( 0x13, 3 ),
  "xori" : ( 0x13, 4 ), "ori"  : ( 0x13, 6 ), "andi" : ( 0x13, 7 ),
  "addiw": ( 0x1b, 0 ),
}

_I_SHIFT_OPS = {
  "slli" : ( 0x13, 1, 0x00, 6 ), "srli" : ( 0x13, 5, 0x00, 6 ),
  "srai" : ( 0x13, 5, 0x10, 6 ), "slliw": ( 0x1b, 1, 0x00, 5 ),
  "srliw": ( 0x1b, 5, 0x00, 5 ), "sraiw": ( 0x1b, 5, 0x20, 5 ),
}

_LOAD_OPS = {
  "lb" : ( 0x03, 0, False ), "lh" : ( 0x03, 1, False ),
  "lw" : ( 0x03, 2, False ), "ld" : ( 0x03, 3, False ),
  "lbu": ( 0x03, 4, False ), "lhu": ( 0x03, 5, False ),
  "lwu": ( 0x03, 6, False ), "flw": ( 0x07, 2, True  ),
  "fld": ( 0x07, 3, True  ),
}

_STORE_OPS = {
  "sb" : ( 0x23, 0, False ), "sh" : ( 0x23, 1, False ),
  "sw" : ( 0x23, 2, False ), "sd" : ( 0x23, 3, False ),
  "fsw": ( 0x27, 2, True  ), "fsd": ( 0x27, 3, True  ),
}

_BR_OPS = {
  "beq" : 0, "bne" : 1, "blt" : 4,
  "bge" : 5, "bltu": 6, "bgeu": 7,
}

_CSR_OPS = {
  "csrrw" : ( 1, False ), "csrrs" : ( 2, False ), "csrrc" : ( 3, False ),
  "csrrwi": ( 5, True  ), "csrrsi": ( 6, True  ), "csrrci": ( 7, True  ),
}

_AMO_F5 = {
  "amoadd" : 0x00, "amoswap": 0x01, "lr"     : 0x02, "sc"     : 0x03,
  "amoxor" : 0x04, "amoor"  : 0x08, "amoand" : 0x0c,
  "amomin" : 0x10, "amomax" : 0x14, "amominu": 0x18, "amomaxu": 0x1c,
}

_FP_BIN_OPS = {
  "fadd.s": ( 0x00, None ), "fsub.s": ( 0x04, None ),
  "fmul.s": ( 0x08, None ), "fdiv.s": ( 0x0c, None ),
  "fadd.d": ( 0x01, None ), "fsub.d": ( 0x05, None ),
  "fmul.d": ( 0x09, None ), "fdiv.d": ( 0x0d, None ),
  "fsgnj.s" : ( 0x10, 0 ), "fsgnjn.s": ( 0x10, 1 ), "fsgnjx.s": ( 0x10, 2 ),
  "fsgnj.d" : ( 0x11, 0 ), "fsgnjn.d": ( 0x11, 1 ), "fsgnjx.d": ( 0x11, 2 ),
  "fmin.s"  : ( 0x14, 0 ), "fmax.s"  : ( 0x14, 1 ),
  "fmin.d"  : ( 0x15, 0 ), "fmax.d"  : ( 0x15, 1 ),
}

_FP_CMP_OPS = {
  "fle.s": ( 0x50, 0 ), "flt.s": ( 0x50, 1 ), "feq.s": ( 0x50, 2 ),
  "fle.d": ( 0x51, 0 ), "flt.d": ( 0x51, 1 ), "feq.d": ( 0x51, 2 ),
}

_FP_FMA_OPS = {
  "fmadd.s" : ( 0x43, 0 ), "fmsub.s" : ( 0x47, 0 ),
  "fnmsub.s": ( 0x4b, 0 ), "fnmadd.s": ( 0x4f, 0 ),
  "fmadd.d" : ( 0x43, 1 ), "fmsub.d" : ( 0x47, 1 ),
  "fnmsub.d": ( 0x4b, 1 ), "fnmadd.d": ( 0x4f, 1 ),
}

_FP_UNARY_OPS = {
  # mnem: (funct7, rs2_code, fixed_rm_or_None, rd_is_fp, rs1_is_fp)
  "fsqrt.s"  : ( 0x2c, 0, None, True,  True  ),
  "fsqrt.d"  : ( 0x2d, 0, None, True,  True  ),
  "fcvt.s.d" : ( 0x20, 1, None, True,  True  ),
  "fcvt.d.s" : ( 0x21, 0, None, True,  True  ),
  "fcvt.w.s" : ( 0x60, 0, None, False, True  ),
  "fcvt.wu.s": ( 0x60, 1, None, False, True  ),
  "fcvt.l.s" : ( 0x60, 2, None, False, True  ),
  "fcvt.lu.s": ( 0x60, 3, None, False, True  ),
  "fcvt.w.d" : ( 0x61, 0, None, False, True  ),
  "fcvt.wu.d": ( 0x61, 1, None, False, True  ),
  "fcvt.l.d" : ( 0x61, 2, None, False, True  ),
  "fcvt.lu.d": ( 0x61, 3, None, False, True  ),
  "fcvt.s.w" : ( 0x68, 0, None, True,  False ),
  "fcvt.s.wu": ( 0x68, 1, None, True,  False ),
  "fcvt.s.l" : ( 0x68, 2, None, True,  False ),
  "fcvt.s.lu": ( 0x68, 3, None, True,  False ),
  "fcvt.d.w" : ( 0x69, 0, None, True,  False ),
  "fcvt.d.wu": ( 0x69, 1, None, True,  False ),
  "fcvt.d.l" : ( 0x69, 2, None, True,  False ),
  "fcvt.d.lu": ( 0x69, 3, None, True,  False ),
  "fmv.x.w"  : ( 0x70, 0, 0,    False, True  ),
  "fclass.s" : ( 0x70, 0, 1,    False, True  ),
  "fmv.x.d"  : ( 0x71, 0, 0,    False, True  ),
  "fclass.d" : ( 0x71, 0, 1,    False, True  ),
  "fmv.w.x"  : ( 0x78, 0, 0,    True,  False ),
  "fmv.d.x"  : ( 0x79, 0, 0,    True,  False ),
}

_RVC_MNEMS = {
  "c.nop", "c.addi", "c.addiw", "c.li", "c.add", "c.mv",
  "c.sub", "c.and", "c.or", "c.xor", "c.j", "c.jr", "c.jalr",
  "c.beqz", "c.bnez", "c.ld", "c.sd", "c.lw", "c.sw",
}

_MEM_RE = re.compile( r"^([^()]+)\(([^()]+)\)$" )

#-------------------------------------------------------------------------
# Parsing Helpers
#-------------------------------------------------------------------------

def _parse_int(
  tok: str, symbols: Optional[ Dict[ str, int ] ] = None
) -> int:
  t = tok.strip()
  if symbols is not None and t in symbols:
    return symbols[ t ]
  return int( t, 0 )

def _parse_xreg( tok: str ) -> int:
  k = tok.strip().lower()
  if k not in XREG_MAP:
    raise ValueError( f"Unknown integer register: {tok!r}" )
  return XREG_MAP[ k ]

def _parse_freg( tok: str ) -> int:
  k = tok.strip().lower()
  if k not in FREG_MAP:
    raise ValueError( f"Unknown floating-point register: {tok!r}" )
  return FREG_MAP[ k ]

def _parse_csr( tok: str ) -> int:
  k = tok.strip().lower()
  if k in CSR_MAP:
    return CSR_MAP[ k ]
  return int( k, 0 ) & 0xfff

def _parse_mem_op( tok: str, symbols: Dict[ str, int ] ) -> Tuple[ int, int ]:
  m = _MEM_RE.match( tok.strip() )
  if not m:
    raise ValueError( f"Invalid memory operand {tok!r}; expected imm(reg)" )
  imm = _parse_int( m.group( 1 ), symbols )
  reg = _parse_xreg( m.group( 2 ) )
  return imm, reg

def _split_operands( rest: str ) -> List[ str ]:
  if not rest.strip():
    return []
  return [ p.strip() for p in rest.split( "," ) if p.strip() ]

def _strip_comment_and_mngr(
  line: str,
) -> Tuple[ str, Optional[ int ], Optional[ int ] ]:
  code = line.split( "#", 1 )[ 0 ].strip()
  if not code:
    return "", None, None

  mngr_in  = None
  mngr_out = None

  # Match trailing `< val` or `> val` Batten test annotations
  if "<" in code:
    lhs, rhs = code.rsplit( "<", 1 )
    code     = lhs.strip()
    mngr_in  = int( rhs.strip(), 0 ) & 0xFFFFFFFFFFFFFFFF
  elif ">" in code:
    lhs, rhs = code.rsplit( ">", 1 )
    code     = lhs.strip()
    mngr_out = int( rhs.strip(), 0 ) & 0xFFFFFFFFFFFFFFFF

  return code, mngr_in, mngr_out

def _expand_pseudo(
  mnem: str, ops: List[ str ]
) -> List[ Tuple[ str, List[ str ] ] ]:
  if mnem == "nop":
    return [ ( "addi", [ "x0", "x0", "0" ] ) ]
  if mnem == "mv":
    return [ ( "addi", [ ops[ 0 ], ops[ 1 ], "0" ] ) ]
  if mnem == "not":
    return [ ( "xori", [ ops[ 0 ], ops[ 1 ], "-1" ] ) ]
  if mnem == "neg":
    return [ ( "sub", [ ops[ 0 ], "x0", ops[ 1 ] ] ) ]
  if mnem == "negw":
    return [ ( "subw", [ ops[ 0 ], "x0", ops[ 1 ] ] ) ]
  if mnem == "sext.w":
    return [ ( "addiw", [ ops[ 0 ], ops[ 1 ], "0" ] ) ]
  if mnem == "seqz":
    return [ ( "sltiu", [ ops[ 0 ], ops[ 1 ], "1" ] ) ]
  if mnem == "snez":
    return [ ( "sltu", [ ops[ 0 ], "x0", ops[ 1 ] ] ) ]
  if mnem == "j":
    return [ ( "jal", [ "x0", ops[ 0 ] ] ) ]
  if mnem == "jr":
    return [ ( "jalr", [ "x0", ops[ 0 ], "0" ] ) ]
  if mnem == "ret":
    return [ ( "jalr", [ "x0", "ra", "0" ] ) ]
  if mnem == "beqz":
    return [ ( "beq", [ ops[ 0 ], "x0", ops[ 1 ] ] ) ]
  if mnem == "bnez":
    return [ ( "bne", [ ops[ 0 ], "x0", ops[ 1 ] ] ) ]
  if mnem == "blez":
    return [ ( "bge", [ "x0", ops[ 0 ], ops[ 1 ] ] ) ]
  if mnem == "bgez":
    return [ ( "bge", [ ops[ 0 ], "x0", ops[ 1 ] ] ) ]
  if mnem == "bltz":
    return [ ( "blt", [ ops[ 0 ], "x0", ops[ 1 ] ] ) ]
  if mnem == "bgtz":
    return [ ( "blt", [ "x0", ops[ 0 ], ops[ 1 ] ] ) ]
  if mnem == "bgt":
    return [ ( "blt", [ ops[ 1 ], ops[ 0 ], ops[ 2 ] ] ) ]
  if mnem == "ble":
    return [ ( "bge", [ ops[ 1 ], ops[ 0 ], ops[ 2 ] ] ) ]
  if mnem == "bgtu":
    return [ ( "bltu", [ ops[ 1 ], ops[ 0 ], ops[ 2 ] ] ) ]
  if mnem == "bleu":
    return [ ( "bgeu", [ ops[ 1 ], ops[ 0 ], ops[ 2 ] ] ) ]
  if mnem == "csrr":
    return [ ( "csrrs", [ ops[ 0 ], ops[ 1 ], "x0" ] ) ]
  if mnem == "csrw":
    return [ ( "csrrw", [ "x0", ops[ 0 ], ops[ 1 ] ] ) ]
  if mnem == "csrs":
    return [ ( "csrrs", [ "x0", ops[ 0 ], ops[ 1 ] ] ) ]
  if mnem == "csrc":
    return [ ( "csrrc", [ "x0", ops[ 0 ], ops[ 1 ] ] ) ]
  if mnem == "csrwi":
    return [ ( "csrrwi", [ "x0", ops[ 0 ], ops[ 1 ] ] ) ]
  if mnem == "csrsi":
    return [ ( "csrrsi", [ "x0", ops[ 0 ], ops[ 1 ] ] ) ]
  if mnem == "csrci":
    return [ ( "csrrci", [ "x0", ops[ 0 ], ops[ 1 ] ] ) ]
  if mnem == "jal" and len( ops ) == 1:
    return [ ( "jal", [ "ra", ops[ 0 ] ] ) ]
  if mnem == "jalr" and len( ops ) == 1:
    return [ ( "jalr", [ "ra", ops[ 0 ], "0" ] ) ]
  if mnem == "li":
    rd, val_s = ops[ 0 ], ops[ 1 ]
    try:
      val = int( val_s, 0 )
    except ValueError:
      return [ ( "__la", [ rd, val_s ] ) ]
    if -2048 <= val <= 2047:
      return [ ( "addi", [ rd, "x0", str( val ) ] ) ]
    # 32-bit signed immediate via lui + addi
    lo = val & 0xfff
    if lo >= 0x800:
      lo -= 0x1000
    hi = ( ( val - lo ) >> 12 ) & 0xfffff
    return [
      ( "lui",  [ rd, str( hi ) ] ),
      ( "addi", [ rd, rd, str( lo ) ] ),
    ]
  if mnem == "la":
    return [ ( "__la", [ ops[ 0 ], ops[ 1 ] ] ) ]
  return [ ( mnem, ops ) ]

def _inst_size( mnem: str ) -> int:
  if mnem == "__la":
    return 8
  if mnem in _RVC_MNEMS:
    return 2
  return 4

#-------------------------------------------------------------------------
# RV64C (16-bit) Encoder
#-------------------------------------------------------------------------

def _prime_reg( reg: int ) -> int:
  if not ( 8 <= reg <= 15 ):
    raise ValueError( f"RVC compressed reg must be x8..x15, got x{reg}" )
  return reg - 8

def _encode_rvc(
  mnem: str, ops: List[ str ], pc: int, symbols: Dict[ str, int ]
) -> int:
  if mnem == "c.nop":
    return 0x0001
  if mnem == "c.li":
    rd  = _parse_xreg( ops[ 0 ] )
    imm = _parse_int( ops[ 1 ], symbols )
    return (
      ( 2 << 13 ) | ( ( ( imm >> 5 ) & 1 ) << 12 ) |
      ( rd << 7 ) | ( ( imm & 0x1f ) << 2 ) | 1
    )
  if mnem in ( "c.addi", "c.addiw" ):
    rd  = _parse_xreg( ops[ 0 ] )
    imm = _parse_int( ops[ 1 ], symbols )
    f3  = 0 if mnem == "c.addi" else 1
    return (
      ( f3 << 13 ) | ( ( ( imm >> 5 ) & 1 ) << 12 ) |
      ( rd << 7 ) | ( ( imm & 0x1f ) << 2 ) | 1
    )
  if mnem == "c.mv":
    rd  = _parse_xreg( ops[ 0 ] )
    rs2 = _parse_xreg( ops[ 1 ] )
    return ( 4 << 13 ) | ( rd << 7 ) | ( rs2 << 2 ) | 2
  if mnem == "c.add":
    rd  = _parse_xreg( ops[ 0 ] )
    rs2 = _parse_xreg( ops[ 1 ] )
    return ( 4 << 13 ) | ( 1 << 12 ) | ( rd << 7 ) | ( rs2 << 2 ) | 2
  if mnem in ( "c.sub", "c.xor", "c.or", "c.and" ):
    rd_p  = _prime_reg( _parse_xreg( ops[ 0 ] ) )
    rs2_p = _prime_reg( _parse_xreg( ops[ 1 ] ) )
    f2    = { "c.sub": 0, "c.xor": 1, "c.or": 2, "c.and": 3 }[ mnem ]
    return (
      ( 4 << 13 ) | ( 3 << 10 ) | ( rd_p << 7 ) | ( f2 << 5 ) |
      ( rs2_p << 2 ) | 1
    )
  if mnem == "c.jr":
    rs1 = _parse_xreg( ops[ 0 ] )
    return ( 4 << 13 ) | ( rs1 << 7 ) | 2
  if mnem == "c.jalr":
    rs1 = _parse_xreg( ops[ 0 ] )
    return ( 4 << 13 ) | ( 1 << 12 ) | ( rs1 << 7 ) | 2
  if mnem == "c.j":
    off = (
      _parse_int( ops[ 0 ], symbols ) - pc
      if ops[ 0 ] in symbols else _parse_int( ops[ 0 ] )
    )
    b11  = ( off >> 11 ) & 1
    b4   = ( off >>  4 ) & 1
    b9_8 = ( off >>  8 ) & 3
    b10  = ( off >> 10 ) & 1
    b6   = ( off >>  6 ) & 1
    b7   = ( off >>  7 ) & 1
    b3_1 = ( off >>  1 ) & 7
    b5   = ( off >>  5 ) & 1
    j_bits = (
      ( b11 << 10 ) | ( b4 << 9 ) | ( b9_8 << 7 ) | ( b10 << 6 ) |
      ( b6 << 5 ) | ( b7 << 4 ) | ( b3_1 << 1 ) | b5
    )
    return ( 5 << 13 ) | ( j_bits << 2 ) | 1
  if mnem in ( "c.beqz", "c.bnez" ):
    rs1_p = _prime_reg( _parse_xreg( ops[ 0 ] ) )
    off   = (
      _parse_int( ops[ 1 ], symbols ) - pc
      if ops[ 1 ] in symbols else _parse_int( ops[ 1 ] )
    )
    f3    = 6 if mnem == "c.beqz" else 7
    b8    = ( off >> 8 ) & 1
    b4_3  = ( off >> 3 ) & 3
    b7_6  = ( off >> 6 ) & 3
    b2_1  = ( off >> 1 ) & 3
    b5    = ( off >> 5 ) & 1
    return (
      ( f3 << 13 ) | ( b8 << 12 ) | ( b4_3 << 10 ) | ( rs1_p << 7 ) |
      ( b7_6 << 5 ) | ( b2_1 << 3 ) | ( b5 << 2 ) | 1
    )
  if mnem in ( "c.lw", "c.sw" ):
    r_p      = _prime_reg( _parse_xreg( ops[ 0 ] ) )
    imm, rs1 = _parse_mem_op( ops[ 1 ], symbols )
    rs1_p    = _prime_reg( rs1 )
    f3       = 2 if mnem == "c.lw" else 6
    b5_3     = ( imm >> 3 ) & 7
    b2       = ( imm >> 2 ) & 1
    b6       = ( imm >> 6 ) & 1
    return (
      ( f3 << 13 ) | ( b5_3 << 10 ) | ( rs1_p << 7 ) |
      ( b2 << 6 ) | ( b6 << 5 ) | ( r_p << 2 )
    )
  if mnem in ( "c.ld", "c.sd" ):
    r_p      = _prime_reg( _parse_xreg( ops[ 0 ] ) )
    imm, rs1 = _parse_mem_op( ops[ 1 ], symbols )
    rs1_p    = _prime_reg( rs1 )
    f3       = 3 if mnem == "c.ld" else 7
    b5_3     = ( imm >> 3 ) & 7
    b7_6     = ( imm >> 6 ) & 3
    return (
      ( f3 << 13 ) | ( b5_3 << 10 ) | ( rs1_p << 7 ) |
      ( b7_6 << 5 ) | ( r_p << 2 )
    )
  raise ValueError( f"Unsupported RVC instruction: {mnem}" )

#-------------------------------------------------------------------------
# RV64GC (32-bit) Encoder
#-------------------------------------------------------------------------

def _encode_inst(
  mnem: str, ops: List[ str ], pc: int, symbols: Dict[ str, int ]
) -> bytes:
  if mnem == "__la":
    rd     = _parse_xreg( ops[ 0 ] )
    target = _parse_int( ops[ 1 ], symbols )
    off    = target - pc
    lo     = off & 0xfff
    if lo >= 0x800:
      lo -= 0x1000
    hi = ( ( off - lo ) >> 12 ) & 0xfffff
    w0 = _enc_u( 0x17, rd, hi )
    w1 = _enc_i( 0x13, rd, 0, rd, lo )
    return struct.pack( "<II", w0, w1 )

  if mnem in _RVC_MNEMS:
    return struct.pack( "<H", _encode_rvc( mnem, ops, pc, symbols ) )

  if mnem in _R_OPS:
    op, f3, f7 = _R_OPS[ mnem ]
    w = _enc_r( op, _parse_xreg( ops[ 0 ] ), f3,
                _parse_xreg( ops[ 1 ] ), _parse_xreg( ops[ 2 ] ), f7 )
    return struct.pack( "<I", w )

  if mnem in _I_ALU_OPS:
    op, f3 = _I_ALU_OPS[ mnem ]
    w = _enc_i( op, _parse_xreg( ops[ 0 ] ), f3,
                _parse_xreg( ops[ 1 ] ), _parse_int( ops[ 2 ], symbols ) )
    return struct.pack( "<I", w )

  if mnem in _I_SHIFT_OPS:
    op, f3, hi_bits, sh_w = _I_SHIFT_OPS[ mnem ]
    sh  = _parse_int( ops[ 2 ], symbols ) & ( ( 1 << sh_w ) - 1 )
    imm = ( hi_bits << sh_w ) | sh
    w   = _enc_i(
      op, _parse_xreg( ops[ 0 ] ), f3, _parse_xreg( ops[ 1 ] ), imm
    )
    return struct.pack( "<I", w )

  if mnem == "lui":
    w = _enc_u(
      0x37, _parse_xreg( ops[ 0 ] ), _parse_int( ops[ 1 ], symbols )
    )
    return struct.pack( "<I", w )

  if mnem == "auipc":
    w = _enc_u(
      0x17, _parse_xreg( ops[ 0 ] ), _parse_int( ops[ 1 ], symbols )
    )
    return struct.pack( "<I", w )

  if mnem in _LOAD_OPS:
    op, f3, is_fp = _LOAD_OPS[ mnem ]
    rd = _parse_freg( ops[ 0 ] ) if is_fp else _parse_xreg( ops[ 0 ] )
    imm, rs1 = _parse_mem_op( ops[ 1 ], symbols )
    return struct.pack( "<I", _enc_i( op, rd, f3, rs1, imm ) )

  if mnem in _STORE_OPS:
    op, f3, is_fp = _STORE_OPS[ mnem ]
    rs2 = _parse_freg( ops[ 0 ] ) if is_fp else _parse_xreg( ops[ 0 ] )
    imm, rs1 = _parse_mem_op( ops[ 1 ], symbols )
    return struct.pack( "<I", _enc_s( op, f3, rs1, rs2, imm ) )

  if mnem in _BR_OPS:
    f3  = _BR_OPS[ mnem ]
    rs1 = _parse_xreg( ops[ 0 ] )
    rs2 = _parse_xreg( ops[ 1 ] )
    off = (
      _parse_int( ops[ 2 ], symbols ) - pc
      if ops[ 2 ] in symbols else _parse_int( ops[ 2 ] )
    )
    return struct.pack( "<I", _enc_b( 0x63, f3, rs1, rs2, off ) )

  if mnem == "jal":
    rd  = _parse_xreg( ops[ 0 ] )
    off = (
      _parse_int( ops[ 1 ], symbols ) - pc
      if ops[ 1 ] in symbols else _parse_int( ops[ 1 ] )
    )
    return struct.pack( "<I", _enc_j( 0x6f, rd, off ) )

  if mnem == "jalr":
    rd = _parse_xreg( ops[ 0 ] )
    if len( ops ) == 2 and "(" in ops[ 1 ]:
      imm, rs1 = _parse_mem_op( ops[ 1 ], symbols )
    else:
      rs1 = _parse_xreg( ops[ 1 ] )
      imm = _parse_int( ops[ 2 ], symbols ) if len( ops ) > 2 else 0
    return struct.pack( "<I", _enc_i( 0x67, rd, 0, rs1, imm ) )

  if mnem in _CSR_OPS:
    f3, is_imm = _CSR_OPS[ mnem ]
    rd  = _parse_xreg( ops[ 0 ] )
    csr = _parse_csr( ops[ 1 ] )
    src = (
      _parse_int( ops[ 2 ], symbols ) & 0x1f
      if is_imm else _parse_xreg( ops[ 2 ] )
    )
    return struct.pack( "<I", _enc_i( 0x73, rd, f3, src, csr ) )

  if mnem == "fence":
    return struct.pack( "<I", 0x0ff0000f )
  if mnem == "fence.i":
    return struct.pack( "<I", 0x0000100f )
  if mnem == "ecall":
    return struct.pack( "<I", 0x00000073 )
  if mnem == "ebreak":
    return struct.pack( "<I", 0x00100073 )
  if mnem == "mret":
    return struct.pack( "<I", 0x30200073 )
  if mnem == "sret":
    return struct.pack( "<I", 0x10200073 )
  if mnem == "wfi":
    return struct.pack( "<I", 0x10500073 )
  if mnem == "sfence.vma":
    rs1 = _parse_xreg( ops[ 0 ] ) if len( ops ) >= 1 else 0
    rs2 = _parse_xreg( ops[ 1 ] ) if len( ops ) >= 2 else 0
    return struct.pack( "<I", _enc_r( 0x73, 0, 0, rs1, rs2, 0x09 ) )

  # RV64A: lr/sc/amo with optional .aq/.rl/.aqrl
  parts = mnem.split( "." )
  if len( parts ) >= 2 and parts[ 0 ] in _AMO_F5:
    base_op = parts[ 0 ]
    width_s = parts[ 1 ]
    f3      = 2 if width_s == "w" else 3
    aq      = 1 if any( p in ( "aq", "aqrl" ) for p in parts[ 2: ] ) else 0
    rl      = 1 if any( p in ( "rl", "aqrl" ) for p in parts[ 2: ] ) else 0
    f7      = ( _AMO_F5[ base_op ] << 2 ) | ( aq << 1 ) | rl
    rd      = _parse_xreg( ops[ 0 ] )
    if base_op == "lr":
      rs2      = 0
      addr_tok = ops[ 1 ]
    else:
      rs2      = _parse_xreg( ops[ 1 ] )
      addr_tok = ops[ 2 ]
    rs1 = _parse_xreg( addr_tok.strip().strip( "()" ) )
    return struct.pack( "<I", _enc_r( 0x2f, rd, f3, rs1, rs2, f7 ) )

  # RV64F / RV64D
  if mnem in _FP_BIN_OPS:
    f7, fixed_rm = _FP_BIN_OPS[ mnem ]
    rd  = _parse_freg( ops[ 0 ] )
    rs1 = _parse_freg( ops[ 1 ] )
    rs2 = _parse_freg( ops[ 2 ] )
    rm  = (
      fixed_rm if fixed_rm is not None
      else ( RM_MAP[ ops[ 3 ].lower() ] if len( ops ) > 3 else 7 )
    )
    return struct.pack( "<I", _enc_r( 0x53, rd, rm, rs1, rs2, f7 ) )

  if mnem in _FP_CMP_OPS:
    f7, f3 = _FP_CMP_OPS[ mnem ]
    w = _enc_r( 0x53, _parse_xreg( ops[ 0 ] ), f3,
                _parse_freg( ops[ 1 ] ), _parse_freg( ops[ 2 ] ), f7 )
    return struct.pack( "<I", w )

  if mnem in _FP_FMA_OPS:
    op, fmt = _FP_FMA_OPS[ mnem ]
    rd  = _parse_freg( ops[ 0 ] )
    rs1 = _parse_freg( ops[ 1 ] )
    rs2 = _parse_freg( ops[ 2 ] )
    rs3 = _parse_freg( ops[ 3 ] )
    rm  = RM_MAP[ ops[ 4 ].lower() ] if len( ops ) > 4 else 7
    return struct.pack( "<I", _enc_r4( op, rd, rm, rs1, rs2, rs3, fmt ) )

  if mnem in _FP_UNARY_OPS:
    f7, rs2_c, fixed_rm, rd_fp, rs1_fp = _FP_UNARY_OPS[ mnem ]
    rd  = _parse_freg( ops[ 0 ] ) if rd_fp  else _parse_xreg( ops[ 0 ] )
    rs1 = _parse_freg( ops[ 1 ] ) if rs1_fp else _parse_xreg( ops[ 1 ] )
    rm  = (
      fixed_rm if fixed_rm is not None
      else ( RM_MAP[ ops[ 2 ].lower() ] if len( ops ) > 2 else 7 )
    )
    return struct.pack( "<I", _enc_r( 0x53, rd, rm, rs1, rs2_c, f7 ) )

  raise ValueError( f"Unsupported RV64GC instruction: {mnem!r} {ops!r}" )

#-------------------------------------------------------------------------
# assemble
#-------------------------------------------------------------------------
# Assemble RV64GC assembly string (or list of strings) with `<`/`>`
# Batten test annotations into a `SparseMemoryImage`.

def assemble(
  asm_code  : Union[ str, List[ str ] ],
  text_addr : int = 0x00000200,
  data_addr : int = 0x00002000,
) -> SparseMemoryImage:
  chunks = [ asm_code ] if isinstance( asm_code, str ) else list( asm_code )
  raw_lines: List[ str ] = []
  for c in chunks:
    raw_lines.extend( c.splitlines() )

  # Pass 1: parse directives, labels, instructions, and mngr annotations
  section    = ".text"
  addr       = { ".text": text_addr, ".data": data_addr }
  symbols    : Dict[ str, int ] = {}
  text_items : List[ Tuple[ int, str, List[ str ] ] ] = []
  data_items : List[ Tuple[ int, str, List[ str ] ] ] = []
  mngr2proc  : List[ int ] = []
  proc2mngr  : List[ int ] = []

  for raw in raw_lines:
    code, m_in, m_out = _strip_comment_and_mngr( raw )
    if m_in is not None:
      mngr2proc.append( m_in )
    if m_out is not None:
      proc2mngr.append( m_out )
    if not code:
      continue

    # Extract leading labels (support `label: inst ...`)
    while ":" in code:
      lbl_part, rest = code.split( ":", 1 )
      lbl = lbl_part.strip()
      if " " in lbl or "\t" in lbl:
        break
      symbols[ lbl ] = addr[ section ]
      code = rest.strip()
    if not code:
      continue

    parts = code.split( None, 1 )
    head  = parts[ 0 ].lower()
    rest  = parts[ 1 ] if len( parts ) > 1 else ""

    if head == ".text":
      section = ".text"
      continue
    if head == ".data":
      section = ".data"
      continue
    if head == ".align":
      align = 1 << int( rest.strip(), 0 )
      rem   = addr[ section ] % align
      if rem:
        pad = align - rem
        if section == ".data":
          data_items.append( ( addr[ section ], ".pad", [ str( pad ) ] ) )
        else:
          text_items.append( ( addr[ section ], ".pad", [ str( pad ) ] ) )
        addr[ section ] += pad
      continue
    if head in ( ".dword", ".quad", ".word", ".hword", ".half", ".byte" ):
      vals = _split_operands( rest )
      unit = {
        ".dword": 8, ".quad": 8, ".word": 4,
        ".hword": 2, ".half": 2, ".byte": 1,
      }[ head ]
      target = data_items if section == ".data" else text_items
      target.append( ( addr[ section ], head, vals ) )
      addr[ section ] += unit * len( vals )
      continue

    ops = _split_operands( rest )
    for emnem, eops in _expand_pseudo( head, ops ):
      text_items.append( ( addr[ ".text" ], emnem, eops ) )
      addr[ ".text" ] += _inst_size( emnem )

  # Pass 2: encode bytes
  def _pack_data( buf: bytearray, item: str, ops: List[ str ] ) -> None:
    if item == ".pad":
      buf.extend( bytes( int( ops[ 0 ] ) ) )
    elif item in ( ".dword", ".quad" ):
      for v in ops:
        val = _parse_int( v, symbols ) & 0xFFFFFFFFFFFFFFFF
        buf.extend( struct.pack( "<Q", val ) )
    elif item == ".word":
      for v in ops:
        val = _parse_int( v, symbols ) & 0xFFFFFFFF
        buf.extend( struct.pack( "<I", val ) )
    elif item in ( ".hword", ".half" ):
      for v in ops:
        val = _parse_int( v, symbols ) & 0xFFFF
        buf.extend( struct.pack( "<H", val ) )
    elif item == ".byte":
      for v in ops:
        val = _parse_int( v, symbols ) & 0xFF
        buf.extend( struct.pack( "<B", val ) )

  text_bytes = bytearray()
  for pc, item, ops in text_items:
    if item.startswith( "." ):
      _pack_data( text_bytes, item, ops )
    else:
      text_bytes.extend( _encode_inst( item, ops, pc, symbols ) )

  data_bytes = bytearray()
  for _a, item, ops in data_items:
    _pack_data( data_bytes, item, ops )

  img = SparseMemoryImage()
  if text_bytes:
    img.add_section( ".text", text_addr, text_bytes )
  if data_bytes:
    img.add_section( ".data", data_addr, data_bytes )
  if mngr2proc:
    m_bytes = bytearray().join( struct.pack( "<Q", v ) for v in mngr2proc )
    img.add_section( ".mngr2proc", 0, m_bytes )
  if proc2mngr:
    p_bytes = bytearray().join( struct.pack( "<Q", v ) for v in proc2mngr )
    img.add_section( ".proc2mngr", 0, p_bytes )
  for name, sym_addr in symbols.items():
    img.add_symbol( name, sym_addr )

  return img
