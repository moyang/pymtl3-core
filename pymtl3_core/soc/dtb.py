"""
========================================================================
dtb.py
========================================================================
Clean-room pure-Python Flattened Device Tree (FDT v17) binary compiler
for the PyMTL3 RV64GC Linux SoC.

Generates a Devicetree Specification v0.4 compliant `.dtb` binary blob
without requiring an external `dtc` executable.

Author : Moyang Wang (moyangwang@gmail.com)
"""

import struct
from typing import Dict, List, Optional, Sequence, Tuple

from .memory_map import (
    CLINT_BASE,
    CLINT_SIZE,
    DEFAULT_DRAM_SIZE,
    DEFAULT_TIMEBASE_FREQ,
    DRAM_BASE,
    PLIC_BASE,
    PLIC_SIZE,
    SYSCON_BASE,
    SYSCON_SIZE,
    UART_BASE,
    UART_IRQ_ID,
    UART_SIZE,
)

# FDT v17 Header & Token Constants (Devicetree Specification §5)
FDT_MAGIC        = 0xD00DFEED
FDT_VERSION      = 17
FDT_LAST_COMP    = 16
FDT_BEGIN_NODE   = 0x00000001
FDT_END_NODE     = 0x00000002
FDT_PROP         = 0x00000003
FDT_NOP          = 0x00000004
FDT_END          = 0x00000009

DEFAULT_DTB_ISA = "rv64imafdc"
DEFAULT_DTB_ISA_EXTENSIONS: Tuple[str, ...] = (
    "i", "m", "a", "f", "d", "c", "zicsr", "zifencei",
)
RVV_DTB_ISA = "rv64imafdcv_zicsr_zifencei_zve64d"
RVV_DTB_ISA_EXTENSIONS: Tuple[str, ...] = (
    "i", "m", "a", "f", "d", "c", "v", "zicsr", "zifencei", "zve64d",
)


def resolve_dtb_isa(
    isa: Optional[str] = None,
    isa_extensions: Optional[Sequence[str]] = None,
    advertise_rvv: bool = False,
) -> Tuple[str, List[str]]:
  """Resolve `(riscv,isa, riscv,isa-extensions)` DTB properties.

  Defaults to `"rv64imafdc"` with `["i", "m", "a", "f", "d", "c", "zicsr",
  "zifencei"]` so unmodified Linux kernels boot conservatively unless RVV
  advertisement (`advertise_rvv=True`) or an explicit ISA string / extension
  list is requested.
  """
  if isa is None:
    isa_str = RVV_DTB_ISA if advertise_rvv else DEFAULT_DTB_ISA
  else:
    isa_str = isa.strip().lower()
    if not isa_str:
      raise ValueError("DTB ISA string must be non-empty")

  if isa_extensions is None:
    base_letters = isa_str.split("_")[0][4:] if isa_str.startswith("rv64") else ""
    if advertise_rvv or "v" in base_letters or "zve64d" in isa_str:
      exts = list(RVV_DTB_ISA_EXTENSIONS)
    else:
      exts = list(DEFAULT_DTB_ISA_EXTENSIONS)
  else:
    seen = set()
    exts = []
    for ext in isa_extensions:
      key = ext.strip().lower()
      if key and key not in seen:
        seen.add(key)
        exts.append(key)
    if advertise_rvv:
      for rvv_ext in ("v", "zve64d"):
        if rvv_ext not in seen:
          seen.add(rvv_ext)
          exts.append(rvv_ext)
    if not exts:
      raise ValueError("DTB isa_extensions must be non-empty")

  return isa_str, exts


def _align4(buf: bytearray) -> None:
  rem = len(buf) & 3
  if rem:
    buf.extend(b"\x00" * (4 - rem))


def _u32(val: int) -> bytes:
  return struct.pack(">I", val & 0xFFFFFFFF)


def _u64(val: int) -> bytes:
  return struct.pack(">Q", val & 0xFFFFFFFFFFFFFFFF)


def _u32_list(vals: List[int]) -> bytes:
  return b"".join(_u32(v) for v in vals)


def _str_prop(text: str) -> bytes:
  return text.encode("utf-8") + b"\x00"


def _strlist_prop(items: List[str]) -> bytes:
  return b"".join(item.encode("utf-8") + b"\x00" for item in items)


class FdtNode:
  """In-memory Devicetree node."""

  def __init__(self, name: str):
    self.name = name
    self.props: List[Tuple[str, bytes]] = []
    self.children: List["FdtNode"] = []

  def add_prop(self, name: str, data: bytes = b"") -> "FdtNode":
    self.props.append((name, data))
    return self

  def add_u32(self, name: str, val: int) -> "FdtNode":
    return self.add_prop(name, _u32(val))

  def add_u64(self, name: str, val: int) -> "FdtNode":
    return self.add_prop(name, _u64(val))

  def add_u32_list(self, name: str, vals: List[int]) -> "FdtNode":
    return self.add_prop(name, _u32_list(vals))

  def add_str(self, name: str, val: str) -> "FdtNode":
    return self.add_prop(name, _str_prop(val))

  def add_strlist(self, name: str, vals: List[str]) -> "FdtNode":
    return self.add_prop(name, _strlist_prop(vals))

  def add_child(self, child: "FdtNode") -> "FdtNode":
    self.children.append(child)
    return child


def compile_fdt(root: FdtNode) -> bytes:
  """Compile an `FdtNode` tree into an FDT v17 binary blob."""
  strings = bytearray()
  string_offsets: Dict[str, int] = {}

  def intern_string(s: str) -> int:
    if s not in string_offsets:
      string_offsets[s] = len(strings)
      strings.extend(s.encode("ascii") + b"\x00")
    return string_offsets[s]

  struct_blk = bytearray()

  def emit_node(node: FdtNode) -> None:
    struct_blk.extend(_u32(FDT_BEGIN_NODE))
    struct_blk.extend(node.name.encode("ascii") + b"\x00")
    _align4(struct_blk)
    for pname, pdata in node.props:
      nameoff = intern_string(pname)
      struct_blk.extend(_u32(FDT_PROP))
      struct_blk.extend(_u32(len(pdata)))
      struct_blk.extend(_u32(nameoff))
      struct_blk.extend(pdata)
      _align4(struct_blk)
    for child in node.children:
      emit_node(child)
    struct_blk.extend(_u32(FDT_END_NODE))

  emit_node(root)
  struct_blk.extend(_u32(FDT_END))

  # FDT header is 40 bytes; align mem_rsvmap to 8 bytes (offset 48)
  hdr_size = 40
  off_mem_rsvmap = 48
  # Empty memory reservation block: 16 zero bytes (address=0, size=0)
  mem_rsvmap = b"\x00" * 16
  off_dt_struct = off_mem_rsvmap + len(mem_rsvmap)
  off_dt_strings = off_dt_struct + len(struct_blk)
  total_size = off_dt_strings + len(strings)

  # Pad total size to 8-byte boundary
  pad = (8 - (total_size & 7)) & 7
  total_size += pad

  header = struct.pack(
      ">IIIIIIIIII",
      FDT_MAGIC,
      total_size,
      off_dt_struct,
      off_dt_strings,
      off_mem_rsvmap,
      FDT_VERSION,
      FDT_LAST_COMP,
      0,                  # boot_cpuid_phys
      len(strings),       # size_dt_strings
      len(struct_blk),    # size_dt_struct
  )

  blob = bytearray()
  blob.extend(header)
  blob.extend(b"\x00" * (off_mem_rsvmap - hdr_size))
  blob.extend(mem_rsvmap)
  blob.extend(struct_blk)
  blob.extend(strings)
  blob.extend(b"\x00" * pad)
  return bytes(blob)


def build_virt_dtb(
    ram_base: int = DRAM_BASE,
    ram_size: int = DEFAULT_DRAM_SIZE,
    bootargs: str = "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init",
    initrd_start: Optional[int] = None,
    initrd_end: Optional[int] = None,
    timebase_freq: int = DEFAULT_TIMEBASE_FREQ,
    isa: Optional[str] = None,
    isa_extensions: Optional[Sequence[str]] = None,
    advertise_rvv: bool = False,
) -> bytes:
  """Build a QEMU `virt`-compatible RV64GC/RV64GCV Sv39 Flattened Device Tree blob."""
  PHANDLE_CPU0_INTC = 1
  PHANDLE_PLIC      = 2
  PHANDLE_TEST      = 3

  isa_str, isa_ext_list = resolve_dtb_isa(
      isa=isa,
      isa_extensions=isa_extensions,
      advertise_rvv=advertise_rvv,
  )

  root = FdtNode("")
  root.add_u32("#address-cells", 2)
  root.add_u32("#size-cells", 2)
  root.add_str("compatible", "riscv-virtio")
  root.add_str("model", "PyMTL3 RV64GC Linux SoC")

  # /chosen
  chosen = FdtNode("chosen")
  chosen.add_str("bootargs", bootargs)
  chosen.add_str("stdout-path", f"/soc/serial@{UART_BASE:x}")
  if initrd_start is not None and initrd_end is not None and initrd_end > initrd_start:
    chosen.add_u64("linux,initrd-start", initrd_start)
    chosen.add_u64("linux,initrd-end", initrd_end)
  root.add_child(chosen)

  # /cpus
  cpus = FdtNode("cpus")
  cpus.add_u32("#address-cells", 1)
  cpus.add_u32("#size-cells", 0)
  cpus.add_u32("timebase-frequency", timebase_freq)

  cpu0 = FdtNode("cpu@0")
  cpu0.add_str("device_type", "cpu")
  cpu0.add_u32("reg", 0)
  cpu0.add_str("status", "okay")
  cpu0.add_str("compatible", "riscv")
  cpu0.add_str("riscv,isa", isa_str)
  cpu0.add_str("riscv,isa-base", "rv64i")
  cpu0.add_strlist("riscv,isa-extensions", isa_ext_list)
  cpu0.add_str("mmu-type", "riscv,sv39")

  cpu0_intc = FdtNode("interrupt-controller")
  cpu0_intc.add_u32("#interrupt-cells", 1)
  cpu0_intc.add_prop("interrupt-controller", b"")
  cpu0_intc.add_str("compatible", "riscv,cpu-intc")
  cpu0_intc.add_u32("phandle", PHANDLE_CPU0_INTC)
  cpu0.add_child(cpu0_intc)
  cpus.add_child(cpu0)
  root.add_child(cpus)

  # /memory@80000000
  mem = FdtNode(f"memory@{ram_base:x}")
  mem.add_str("device_type", "memory")
  mem.add_prop("reg", _u64(ram_base) + _u64(ram_size))
  root.add_child(mem)

  # /soc
  soc = FdtNode("soc")
  soc.add_u32("#address-cells", 2)
  soc.add_u32("#size-cells", 2)
  soc.add_str("compatible", "simple-bus")
  soc.add_prop("ranges", b"")

  # SiFive Test Finisher (/soc/test@100000) for OpenSBI SRST poweroff/reboot
  test_dev = FdtNode(f"test@{SYSCON_BASE:x}")
  test_dev.add_strlist("compatible", ["sifive,test1", "sifive,test0", "syscon"])
  test_dev.add_prop("reg", _u64(SYSCON_BASE) + _u64(SYSCON_SIZE))
  test_dev.add_u32("phandle", PHANDLE_TEST)
  soc.add_child(test_dev)

  # CLINT (/soc/clint@2000000)
  clint = FdtNode(f"clint@{CLINT_BASE:x}")
  clint.add_strlist("compatible", ["sifive,clint0", "riscv,clint0"])
  clint.add_prop("reg", _u64(CLINT_BASE) + _u64(CLINT_SIZE))
  clint.add_u32_list(
      "interrupts-extended",
      [PHANDLE_CPU0_INTC, 3, PHANDLE_CPU0_INTC, 7],
  )
  soc.add_child(clint)

  # SiFive PLIC (/soc/plic@c000000)
  plic = FdtNode(f"plic@{PLIC_BASE:x}")
  plic.add_strlist("compatible", ["sifive,plic-1.0.0", "riscv,plic0"])
  plic.add_prop("reg", _u64(PLIC_BASE) + _u64(PLIC_SIZE))
  plic.add_u32("#interrupt-cells", 1)
  plic.add_prop("interrupt-controller", b"")
  plic.add_u32("riscv,ndev", 31)
  plic.add_u32_list(
      "interrupts-extended",
      [PHANDLE_CPU0_INTC, 11, PHANDLE_CPU0_INTC, 9],
  )
  plic.add_u32("phandle", PHANDLE_PLIC)
  soc.add_child(plic)

  # NS16550A UART (/soc/serial@10000000)
  uart = FdtNode(f"serial@{UART_BASE:x}")
  uart.add_str("compatible", "ns16550a")
  uart.add_prop("reg", _u64(UART_BASE) + _u64(UART_SIZE))
  uart.add_u32("clock-frequency", 3_686_400)
  uart.add_u32("interrupt-parent", PHANDLE_PLIC)
  uart.add_u32("interrupts", UART_IRQ_ID)
  soc.add_child(uart)

  root.add_child(soc)

  # Root syscon-poweroff and syscon-reboot helpers
  poweroff = FdtNode("poweroff")
  poweroff.add_str("compatible", "syscon-poweroff")
  poweroff.add_u32("regmap", PHANDLE_TEST)
  poweroff.add_u32("offset", 0)
  poweroff.add_u32("value", 0x5555)
  root.add_child(poweroff)

  reboot = FdtNode("reboot")
  reboot.add_str("compatible", "syscon-reboot")
  reboot.add_u32("regmap", PHANDLE_TEST)
  reboot.add_u32("offset", 0)
  reboot.add_u32("value", 0x7777)
  root.add_child(reboot)

  return compile_fdt(root)
