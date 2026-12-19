"""
==========================================================================
tests/conftest.py
==========================================================================
Shared pytest fixtures and RV64GC bare-metal C/assembly toolchain helpers
(using LLVM clang + ld.lld when available).

Author : Moyang Wang (moyangwang@gmail.com)
  Date : Dec 19, 2026
"""

import os
import shutil
import struct
import subprocess
import tempfile
from typing import Optional

import pytest

#-------------------------------------------------------------------------
# Toolchain Discovery Helpers
#-------------------------------------------------------------------------

# Locate a `clang` binary capable of targeting `riscv64-unknown-elf`.
def find_rv64_clang() -> Optional[ str ]:
  for cand in ( "/opt/homebrew/opt/llvm/bin/clang", shutil.which( "clang" ) ):
    if cand and os.path.isfile( cand ):
      r = subprocess.run(
        [
          cand, "--target=riscv64-unknown-elf", "-march=rv64gc",
          "-mabi=lp64d", "-S", "-x", "c", "-", "-o", "/dev/null",
        ],
        input="int f(void){return 0;}\n",
        capture_output=True,
        text=True,
      )
      if r.returncode == 0:
        return cand
  return None

# Locate an `ld.lld` linker supporting RISC-V ELF output.
def find_lld() -> Optional[ str ]:
  cands = [
    shutil.which( "ld.lld" ),
    "/opt/homebrew/opt/lld/bin/ld.lld",
    "/opt/homebrew/opt/llvm/bin/ld.lld",
  ]
  cellar = "/opt/homebrew/Cellar"
  if os.path.isdir( cellar ):
    for d in sorted( os.listdir( cellar ), reverse=True ):
      if d.startswith( "lld" ):
        vers = sorted( os.listdir( os.path.join( cellar, d ) ), reverse=True )
        for ver in vers:
          cands.append( os.path.join( cellar, d, ver, "bin", "ld.lld" ) )
  for c in cands:
    if c and os.path.isfile( c ):
      return c
  return None

# Locate an `llvm-objcopy` binary.
def find_llvm_objcopy() -> Optional[ str ]:
  cands = (
    "/opt/homebrew/opt/llvm/bin/llvm-objcopy",
    shutil.which( "llvm-objcopy" ),
  )
  for cand in cands:
    if cand and os.path.isfile( cand ):
      return cand
  return None

#-------------------------------------------------------------------------
# Bare-Metal RV64GC Compilation Helpers
#-------------------------------------------------------------------------

# Assemble RV64GC assembly source to a flat raw binary at *base_addr*.
def compile_rv64_asm_to_bin(
  asm_src: str,
  base_addr: int = 0x80000000,
  march: str = "rv64gc",
) -> bytes:
  clang   = find_rv64_clang()
  lld     = find_lld()
  objcopy = find_llvm_objcopy()
  if not ( clang and lld and objcopy ):
    pytest.skip( "LLVM clang/ld.lld/llvm-objcopy for riscv64 unavailable" )

  with tempfile.TemporaryDirectory( prefix="rv64_asm_" ) as tmp:
    src_s = os.path.join( tmp, "test.S" )
    obj_o = os.path.join( tmp, "test.o" )
    ld_sc = os.path.join( tmp, "link.ld" )
    elf_f = os.path.join( tmp, "test.elf" )
    bin_f = os.path.join( tmp, "test.bin" )

    with open( src_s, "w", encoding="utf-8" ) as f:
      f.write( asm_src )

    with open( ld_sc, "w", encoding="utf-8" ) as f:
      f.write(
        f"""
ENTRY(_start)
SECTIONS {{
  . = {base_addr:#x};
  .text : {{ *(.text.init) *(.text*) }}
  .rodata : {{ *(.rodata*) }}
  .data : {{ *(.data*) }}
  .bss : {{ *(.bss*) *(COMMON) }}
}}
"""
      )

    r1 = subprocess.run(
      [
        clang, "--target=riscv64-unknown-elf", f"-march={march}",
        "-mabi=lp64d", "-c", src_s, "-o", obj_o,
      ],
      capture_output=True,
      text=True,
    )
    if r1.returncode != 0:
      raise RuntimeError( f"clang assembly failed:\n{r1.stderr}" )

    r2 = subprocess.run(
      [ lld, "-T", ld_sc, "-o", elf_f, obj_o ],
      capture_output=True,
      text=True,
    )
    if r2.returncode != 0:
      raise RuntimeError( f"ld.lld link failed:\n{r2.stderr}" )

    r3 = subprocess.run(
      [ objcopy, "-O", "binary", elf_f, bin_f ],
      capture_output=True,
      text=True,
    )
    if r3.returncode != 0:
      raise RuntimeError( f"llvm-objcopy failed:\n{r3.stderr}" )

    with open( bin_f, "rb" ) as f:
      return f.read()

# Compile RV64GC startup assembly + C source into a flat raw binary.
def compile_rv64_c_and_asm_to_bin(
  asm_src: str,
  c_src: str,
  base_addr: int = 0x80000000,
  march: str = "rv64gc",
  opt: str = "-O2",
) -> bytes:
  clang   = find_rv64_clang()
  lld     = find_lld()
  objcopy = find_llvm_objcopy()
  if not ( clang and lld and objcopy ):
    pytest.skip( "LLVM clang/ld.lld/llvm-objcopy for riscv64 unavailable" )

  with tempfile.TemporaryDirectory( prefix="rv64_c_" ) as tmp:
    src_s = os.path.join( tmp, "start.S" )
    src_c = os.path.join( tmp, "main.c" )
    obj_s = os.path.join( tmp, "start.o" )
    obj_c = os.path.join( tmp, "main.o" )
    ld_sc = os.path.join( tmp, "link.ld" )
    elf_f = os.path.join( tmp, "prog.elf" )
    bin_f = os.path.join( tmp, "prog.bin" )

    with open( src_s, "w", encoding="utf-8" ) as f:
      f.write( asm_src )
    with open( src_c, "w", encoding="utf-8" ) as f:
      f.write( c_src )
    with open( ld_sc, "w", encoding="utf-8" ) as f:
      f.write(
        f"""
ENTRY(_start)
SECTIONS {{
  . = {base_addr:#x};
  .text : {{ *(.text.init) *(.text*) }}
  .rodata : {{ *(.rodata*) }}
  .data : {{ *(.data*) }}
  .bss : {{ *(.bss*) *(COMMON) }}
}}
"""
      )

    c_flags = [
      opt, "-ffreestanding", "-fno-builtin",
      "-nostdlib", "-mcmodel=medany",
    ]
    for src, obj, extra in (
      ( src_s, obj_s, [] ),
      ( src_c, obj_c, c_flags ),
    ):
      r = subprocess.run(
        [
          clang, "--target=riscv64-unknown-elf", f"-march={march}",
          "-mabi=lp64d", *extra, "-c", src, "-o", obj,
        ],
        capture_output=True,
        text=True,
      )
      if r.returncode != 0:
        raise RuntimeError( f"clang failed on {src}:\n{r.stderr}" )

    r2 = subprocess.run(
      [ lld, "-T", ld_sc, "-o", elf_f, obj_s, obj_c ],
      capture_output=True,
      text=True,
    )
    if r2.returncode != 0:
      raise RuntimeError( f"ld.lld failed:\n{r2.stderr}" )

    r3 = subprocess.run(
      [ objcopy, "-O", "binary", elf_f, bin_f ],
      capture_output=True,
      text=True,
    )
    if r3.returncode != 0:
      raise RuntimeError( f"llvm-objcopy failed:\n{r3.stderr}" )

    with open( bin_f, "rb" ) as f:
      return f.read()

#-------------------------------------------------------------------------
# IEEE-754 Bit-Conversion Helpers
#-------------------------------------------------------------------------

def f64_to_u64( x: float ) -> int:
  return struct.unpack( "<Q", struct.pack( "<d", x ) )[ 0 ]

def u64_to_f64( u: int ) -> float:
  raw = struct.pack( "<Q", u & 0xFFFFFFFFFFFFFFFF )
  return struct.unpack( "<d", raw )[ 0 ]

def f32_to_nanbox( x: float ) -> int:
  bits = struct.unpack( "<I", struct.pack( "<f", x ) )[ 0 ]
  return 0xFFFFFFFF00000000 | bits

def nanbox_to_f32( u: int ) -> float:
  assert ( u >> 32 ) == 0xFFFFFFFF, f"Not NaN-boxed: {u:#x}"
  return struct.unpack( "<f", struct.pack( "<I", u & 0xFFFFFFFF ) )[ 0 ]
