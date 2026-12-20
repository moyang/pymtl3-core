"""
==========================================================================
inst_utils.py
==========================================================================
Helper templates for generating Batten-style RV64GC assembly tests with
`<` (`.mngr2proc`) and `>` (`.proc2mngr`) annotations.

Author : Yanghui Ou
  Date : Dec 20, 2026
"""

from typing import Iterable, List

#-------------------------------------------------------------------------
# gen_nops
#-------------------------------------------------------------------------

def gen_nops( num_nops: int ) -> str:
  if num_nops > 0:
    return "nop\n" + ( "    nop\n" * ( num_nops - 1 ) )
  return ""

#-------------------------------------------------------------------------
# gen_mngr_in / gen_mngr_out
#-------------------------------------------------------------------------
# Emit standalone `< val` / `> val` stream entries for looping kernels
# that read `mngr2proc` or write `proc2mngr` multiple times dynamically.

def gen_mngr_in( vals: Iterable[ int ] ) -> str:
  return "\n".join(
    f"    < {int( v ) & 0xFFFFFFFFFFFFFFFF:#x}" for v in vals
  )

def gen_mngr_out( vals: Iterable[ int ] ) -> str:
  return "\n".join(
    f"    > {int( v ) & 0xFFFFFFFFFFFFFFFF:#x}" for v in vals
  )

#-------------------------------------------------------------------------
# gen_rr_src01_template
#-------------------------------------------------------------------------

def gen_rr_src01_template(
  num_nops_src0: int, num_nops_src1: int, num_nops_dest: int,
  reg_src0: str, reg_src1: str,
  inst: str, src0: int, src1: int, result: int,
  reg_dest: str = "x3",
) -> str:
  nops_src0 = gen_nops( num_nops_src0 )
  nops_src1 = gen_nops( num_nops_src1 )
  nops_dest = gen_nops( num_nops_dest )
  return f"""
    csrr {reg_src0}, mngr2proc < {src0 & 0xFFFFFFFFFFFFFFFF:#x}
    {nops_src0}
    csrr {reg_src1}, mngr2proc < {src1 & 0xFFFFFFFFFFFFFFFF:#x}
    {nops_src1}
    {inst} {reg_dest}, {reg_src0}, {reg_src1}
    {nops_dest}
    csrw proc2mngr, {reg_dest} > {result & 0xFFFFFFFFFFFFFFFF:#x}
  """

#-------------------------------------------------------------------------
# gen_rr_dest_dep_test / src0 / src1 / value
#-------------------------------------------------------------------------

def gen_rr_dest_dep_test(
  num_nops: int, inst: str, src0: int, src1: int, result: int
) -> str:
  return gen_rr_src01_template(
    0, 0, num_nops, "x1", "x2", inst, src0, src1, result
  )

def gen_rr_src0_dep_test(
  num_nops: int, inst: str, src0: int, src1: int, result: int
) -> str:
  return gen_rr_src01_template(
    num_nops, 0, 0, "x1", "x2", inst, src0, src1, result
  )

def gen_rr_src1_dep_test(
  num_nops: int, inst: str, src0: int, src1: int, result: int
) -> str:
  return gen_rr_src01_template(
    0, num_nops, 0, "x1", "x2", inst, src0, src1, result
  )

def gen_rr_value_test(
  inst: str, src0: int, src1: int, result: int
) -> str:
  return gen_rr_src01_template(
    0, 0, 0, "x1", "x2", inst, src0, src1, result
  )

#-------------------------------------------------------------------------
# Register-aliasing and x0 invariant templates
#-------------------------------------------------------------------------

def gen_rr_src0_eq_src1_test( inst: str, src: int, result: int ) -> str:
  return f"""
    csrr x1, mngr2proc < {src & 0xFFFFFFFFFFFFFFFF:#x}
    {inst} x3, x1, x1
    csrw proc2mngr, x3 > {result & 0xFFFFFFFFFFFFFFFF:#x}
  """

def gen_rr_src0_eq_dest_test(
  inst: str, src0: int, src1: int, result: int
) -> str:
  return gen_rr_src01_template(
    0, 0, 0, "x1", "x2", inst, src0, src1, result, reg_dest="x1"
  )

def gen_rr_src1_eq_dest_test(
  inst: str, src0: int, src1: int, result: int
) -> str:
  return gen_rr_src01_template(
    0, 0, 0, "x1", "x2", inst, src0, src1, result, reg_dest="x2"
  )

def gen_rr_all_same_test( inst: str, src: int, result: int ) -> str:
  return f"""
    csrr x1, mngr2proc < {src & 0xFFFFFFFFFFFFFFFF:#x}
    {inst} x1, x1, x1
    csrw proc2mngr, x1 > {result & 0xFFFFFFFFFFFFFFFF:#x}
  """

def gen_rr_x0_dest_test( inst: str, src0: int, src1: int ) -> str:
  return f"""
    csrr x1, mngr2proc < {src0 & 0xFFFFFFFFFFFFFFFF:#x}
    csrr x2, mngr2proc < {src1 & 0xFFFFFFFFFFFFFFFF:#x}
    {inst} x0, x1, x2
    addi x3, x0, 0
    csrw proc2mngr, x0 > 0
    csrw proc2mngr, x3 > 0
  """

#-------------------------------------------------------------------------
# Immediate instruction templates
#-------------------------------------------------------------------------

def gen_imm_value_test(
  inst: str, src0: int, imm: int, result: int, num_nops: int = 0
) -> str:
  nops = gen_nops( num_nops )
  return f"""
    csrr x1, mngr2proc < {src0 & 0xFFFFFFFFFFFFFFFF:#x}
    {nops}
    {inst} x3, x1, {imm}
    {nops}
    csrw proc2mngr, x3 > {result & 0xFFFFFFFFFFFFFFFF:#x}
  """

def gen_imm_src_eq_dest_test(
  inst: str, src0: int, imm: int, result: int
) -> str:
  return f"""
    csrr x1, mngr2proc < {src0 & 0xFFFFFFFFFFFFFFFF:#x}
    {inst} x1, x1, {imm}
    csrw proc2mngr, x1 > {result & 0xFFFFFFFFFFFFFFFF:#x}
  """

#-------------------------------------------------------------------------
# Branch 2-source template (taken and not-taken verification)
#-------------------------------------------------------------------------

def gen_br2_value_test(
  uid: int,
  inst: str,
  src0: int,
  src1: int,
  taken: bool,
  num_nops_src0: int = 0,
  num_nops_src1: int = 0,
) -> str:
  n0  = gen_nops( num_nops_src0 )
  n1  = gen_nops( num_nops_src1 )
  lbl = f"L_br2_{uid}"
  exp = 1 if taken else 2
  return f"""
    csrr x1, mngr2proc < {src0 & 0xFFFFFFFFFFFFFFFF:#x}
    {n0}
    csrr x2, mngr2proc < {src1 & 0xFFFFFFFFFFFFFFFF:#x}
    {n1}
    addi x3, x0, 1
    {inst} x1, x2, {lbl}
    addi x3, x3, 1
  {lbl}:
    csrw proc2mngr, x3 > {exp}
  """

#-------------------------------------------------------------------------
# gen_dword_data / gen_word_data
#-------------------------------------------------------------------------

def gen_dword_data( data_list: List[ int ] ) -> str:
  lines = [ ".data", ".align 3" ]
  for d in data_list:
    lines.append( f".dword {d & 0xFFFFFFFFFFFFFFFF:#x}" )
  return "\n".join( lines ) + "\n"

def gen_word_data( data_list: List[ int ] ) -> str:
  lines = [ ".data", ".align 2" ]
  for d in data_list:
    lines.append( f".word {d & 0xFFFFFFFF:#x}" )
  return "\n".join( lines ) + "\n"
