"""
========================================================================
tests/conftest.py
========================================================================
Shared pytest fixtures and RV64GC bare-metal C/assembly toolchain helpers
(using LLVM clang + ld.lld when available).

Author : Moyang Wang (moyangwang@gmail.com)
"""

import os
import shutil
import struct
import subprocess
import tempfile
from typing import Optional

import pytest

from pymtl3_core.cores import get_core_spec, list_cores


def pytest_addoption(parser):
  parser.addoption(
      "--core",
      action="store",
      default="all",
      help="Registered CPU core to test ('all' or a registered name such as 'fsm').",
  )
  parser.addoption(
      "--linetrace",
      action="store_true",
      default=False,
      help="Enable ECE 4750 cycle-by-cycle line tracing in ProcTestHarness.",
  )


@pytest.fixture
def cmdline_opts(cmdline_opts, request):
  """Extend PyMTL3's `cmdline_opts` with `linetrace` on `-s` or `--linetrace`."""
  opts = dict(cmdline_opts)
  opts["linetrace"] = bool(
      request.config.getoption("--linetrace")
      or request.config.option.capture == "no"
  )
  return opts


def pytest_generate_tests(metafunc):
  if "core_name" in metafunc.fixturenames:
    opt = metafunc.config.getoption("--core")
    if opt == "all":
      cores = list(list_cores())
    else:
      get_core_spec(opt)  # validate early with clear error
      cores = [opt]
    metafunc.parametrize("core_name", cores)


def find_rv64_clang() -> Optional[str]:
  """Locate a `clang` binary capable of targeting `riscv64-unknown-elf`."""
  for cand in ("/opt/homebrew/opt/llvm/bin/clang", shutil.which("clang")):
    if cand and os.path.isfile(cand):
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


def find_lld() -> Optional[str]:
  """Locate an `ld.lld` linker supporting RISC-V ELF output."""
  cands = [
      shutil.which("ld.lld"),
      "/opt/homebrew/opt/lld/bin/ld.lld",
      "/opt/homebrew/opt/llvm/bin/ld.lld",
  ]
  cellar = "/opt/homebrew/Cellar"
  if os.path.isdir(cellar):
    for d in sorted(os.listdir(cellar), reverse=True):
      if d.startswith("lld"):
        for ver in sorted(os.listdir(os.path.join(cellar, d)), reverse=True):
          cands.append(os.path.join(cellar, d, ver, "bin", "ld.lld"))
  for c in cands:
    if c and os.path.isfile(c):
      return c
  return None


def find_llvm_objcopy() -> Optional[str]:
  for cand in ("/opt/homebrew/opt/llvm/bin/llvm-objcopy", shutil.which("llvm-objcopy")):
    if cand and os.path.isfile(cand):
      return cand
  return None


def compile_rv64_asm_to_bin(asm_src: str, base_addr: int = 0x80000000, march: str = "rv64gc") -> bytes:
  """Assemble RV64GC assembly source to a flat raw binary linked at *base_addr*."""
  clang = find_rv64_clang()
  lld = find_lld()
  objcopy = find_llvm_objcopy()
  if not (clang and lld and objcopy):
    pytest.skip("LLVM clang/ld.lld/llvm-objcopy with riscv64 target not available")

  with tempfile.TemporaryDirectory(prefix="rv64_asm_") as tmp:
    src_s = os.path.join(tmp, "test.S")
    obj_o = os.path.join(tmp, "test.o")
    ld_sc = os.path.join(tmp, "link.ld")
    elf_f = os.path.join(tmp, "test.elf")
    bin_f = os.path.join(tmp, "test.bin")

    with open(src_s, "w", encoding="utf-8") as f:
      f.write(asm_src)

    with open(ld_sc, "w", encoding="utf-8") as f:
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
      raise RuntimeError(f"clang assembly failed:\n{r1.stderr}")

    r2 = subprocess.run(
        [lld, "-T", ld_sc, "-o", elf_f, obj_o],
        capture_output=True,
        text=True,
    )
    if r2.returncode != 0:
      raise RuntimeError(f"ld.lld link failed:\n{r2.stderr}")

    r3 = subprocess.run(
        [objcopy, "-O", "binary", elf_f, bin_f],
        capture_output=True,
        text=True,
    )
    if r3.returncode != 0:
      raise RuntimeError(f"llvm-objcopy failed:\n{r3.stderr}")

    with open(bin_f, "rb") as f:
      return f.read()


def compile_rv64_c_and_asm_to_bin(
    asm_src: str,
    c_src: str,
    base_addr: int = 0x80000000,
    march: str = "rv64gc",
    opt: str = "-O2",
) -> bytes:
  """Compile RV64GC startup assembly + C source into a flat raw binary."""
  clang = find_rv64_clang()
  lld = find_lld()
  objcopy = find_llvm_objcopy()
  if not (clang and lld and objcopy):
    pytest.skip("LLVM clang/ld.lld/llvm-objcopy with riscv64 target not available")

  with tempfile.TemporaryDirectory(prefix="rv64_c_") as tmp:
    src_s = os.path.join(tmp, "start.S")
    src_c = os.path.join(tmp, "main.c")
    obj_s = os.path.join(tmp, "start.o")
    obj_c = os.path.join(tmp, "main.o")
    ld_sc = os.path.join(tmp, "link.ld")
    elf_f = os.path.join(tmp, "prog.elf")
    bin_f = os.path.join(tmp, "prog.bin")

    with open(src_s, "w", encoding="utf-8") as f:
      f.write(asm_src)
    with open(src_c, "w", encoding="utf-8") as f:
      f.write(c_src)
    with open(ld_sc, "w", encoding="utf-8") as f:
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

    for src, obj, extra in (
        (src_s, obj_s, []),
        (src_c, obj_c, [opt, "-ffreestanding", "-fno-builtin", "-nostdlib", "-mcmodel=medany"]),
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
        raise RuntimeError(f"clang failed on {src}:\n{r.stderr}")

    r2 = subprocess.run([lld, "-T", ld_sc, "-o", elf_f, obj_s, obj_c], capture_output=True, text=True)
    if r2.returncode != 0:
      raise RuntimeError(f"ld.lld failed:\n{r2.stderr}")

    r3 = subprocess.run([objcopy, "-O", "binary", elf_f, bin_f], capture_output=True, text=True)
    if r3.returncode != 0:
      raise RuntimeError(f"llvm-objcopy failed:\n{r3.stderr}")

    with open(bin_f, "rb") as f:
      return f.read()


def f64_to_u64(x: float) -> int:
  return struct.unpack("<Q", struct.pack("<d", x))[0]


def u64_to_f64(u: int) -> float:
  return struct.unpack("<d", struct.pack("<Q", u & 0xFFFFFFFFFFFFFFFF))[0]


def f32_to_nanbox(x: float) -> int:
  return 0xFFFFFFFF00000000 | struct.unpack("<I", struct.pack("<f", x))[0]


def nanbox_to_f32(u: int) -> float:
  assert (u >> 32) == 0xFFFFFFFF, f"Not NaN-boxed: {u:#x}"
  return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]
