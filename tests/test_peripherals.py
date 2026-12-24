"""
========================================================================
tests/test_peripherals.py
========================================================================
Unit tests for SoC peripherals: CLINT, SiFive PLIC, NS16550A UART,
BootROM reset vector, and pure-Python FDT v17 DTB compiler.

Author : Moyang Wang (moyangwang@gmail.com)
"""

import struct

from pymtl3_core.soc import (
    BOOTROM_BASE,
    CLINT_BASE,
    DTB_ADDR,
    FdtNode,
    LinuxBus,
    OPENSBI_LOAD_ADDR,
    PLIC_BASE,
    SYSCON_BASE,
    SYSCON_PASS,
    UART_BASE,
    UART_IRQ_ID,
    build_bootrom,
    build_virt_dtb,
    compile_fdt,
)
from pymtl3_core.soc.clint import Clint
from pymtl3_core.soc.dtb import FDT_END, FDT_MAGIC, FDT_VERSION
from pymtl3_core.soc.plic import Plic
from pymtl3_core.soc.uart import Uart16550


def test_clint_timer_and_msip():
  clint = Clint(mtime_div=4)
  assert clint.mtime == 0
  assert clint.mtip_irq == 0
  assert clint.msip_irq == 0

  # Set mtimecmp = 2
  clint.write(0x4000, 8, 2)
  assert clint.read(0x4000, 8) == 2

  for _ in range(7):
    clint.tick()
  assert clint.mtime == 1
  assert clint.mtip_irq == 0

  clint.tick()
  assert clint.mtime == 2
  assert clint.mtip_irq == 1

  # Clearing timer by pushing mtimecmp forward
  clint.write(0x4000, 8, 100)
  assert clint.mtip_irq == 0

  # Software interrupt (MSIP)
  clint.write(0x0000, 4, 1)
  assert clint.msip_irq == 1
  clint.write(0x0000, 4, 0)
  assert clint.msip_irq == 0


def test_plic_priority_and_claim_complete():
  plic = Plic()
  # Configure IRQ 10 (prio 3) and IRQ 5 (prio 5) enabled for S-mode (ctx 1)
  plic.write(4 * 10, 4, 3)
  plic.write(4 * 5, 4, 5)
  plic.write(0x002080, 4, (1 << 10) | (1 << 5))
  plic.write(0x201000, 4, 0)  # S-mode threshold = 0

  plic.set_irq_level(10, True)
  plic.set_irq_level(5, True)
  assert plic.seip == 1
  assert plic.meip == 0

  # Higher priority IRQ 5 must be claimed first
  assert plic.read(0x201004, 4) == 5
  # IRQ 10 is still pending -> seip remains 1
  assert plic.seip == 1
  assert plic.read(0x201004, 4) == 10
  # Both claimed -> seip drops to 0
  assert plic.seip == 0

  # Complete IRQ 10 after lowering source line -> stays clear
  plic.set_irq_level(10, False)
  plic.set_irq_level(5, False)
  plic.write(0x201004, 4, 10)
  plic.write(0x201004, 4, 5)
  assert plic.seip == 0


def test_uart16550_tx_rx_and_irq():
  captured = []
  uart = Uart16550(tx_callback=captured.append)

  # DLAB divisor latch round-trip
  uart.write(3, 1, 0x80)
  uart.write(0, 1, 0x12)
  uart.write(1, 1, 0x34)
  assert uart.read(0, 1) == 0x12
  assert uart.read(1, 1) == 0x34
  uart.write(3, 1, 0x03)  # DLAB=0, 8N1

  # TX
  uart.write(0, 1, ord("H"))
  uart.write(0, 1, ord("i"))
  assert uart.get_tx_text() == "Hi"
  assert captured == [ord("H"), ord("i")]

  # Enable RX interrupt + push byte -> IRQ fires, reading RBR clears it
  uart.write(1, 1, 0x01)
  assert uart.irq_level is False
  uart.push_rx(b"A")
  assert uart.irq_level is True
  assert (uart.read(5, 1) & 0x01) == 1
  assert (uart.read(2, 1) & 0x0F) == 0x04  # RDA
  assert uart.read(0, 1) == ord("A")
  assert uart.irq_level is False

  # Loopback mode (MCR[4] = 1): TX echoes internally into RX without emitting to host
  uart.write(4, 1, 0x10)
  uart.write(0, 1, ord("L"))
  assert uart.get_tx_text() == "Hi"  # not emitted to host TX log
  assert (uart.read(5, 1) & 0x01) == 1
  assert uart.read(0, 1) == ord("L")
  assert (uart.read(6, 1) & 0xF0) == 0x00  # MSR reflects MCR[3:0] in loopback
  uart.write(4, 1, 0x00)


def test_fdt_dtb_and_bootrom_structure():
  dtb = build_virt_dtb(
      ram_base=0x80000000,
      ram_size=64 * 1024 * 1024,
      bootargs="console=ttyS0",
      initrd_start=0x82000000,
      initrd_end=0x82100000,
  )
  (
      magic, totalsize, off_struct, off_strings, off_rsvmap,
      version, last_comp, boot_cpu, size_strings, size_struct,
  ) = struct.unpack_from(">IIIIIIIIII", dtb, 0)

  assert magic == FDT_MAGIC
  assert version == FDT_VERSION
  assert last_comp == 16
  assert totalsize == len(dtb)
  assert off_rsvmap == 48
  assert off_struct == 64
  assert off_strings == off_struct + size_struct
  # Verify FDT_END token at end of struct block
  end_tok = struct.unpack_from(">I", dtb, off_struct + size_struct - 4)[0]
  assert end_tok == FDT_END
  # Verify key compatible strings exist in blob
  for needle in (b"riscv,sv39", b"sifive,clint0", b"sifive,plic-1.0.0", b"ns16550a", b"sifive,test1"):
    assert needle in dtb

  # Verify BootROM embeds jump address and DTB at exact offsets
  rom = build_bootrom(jump_addr=OPENSBI_LOAD_ADDR, dtb_bytes=dtb)
  assert struct.unpack_from("<Q", rom, 0x20)[0] == OPENSBI_LOAD_ADDR
  assert rom[0x40 : 0x40 + 4] == struct.pack(">I", FDT_MAGIC)

  # Verify LinuxBus syscon poweroff
  bus = LinuxBus(dram_size=1024 * 1024)
  assert bus.poweroff_requested is False
  bus.write(SYSCON_BASE, 4, SYSCON_PASS)
  assert bus.poweroff_requested is True
  assert bus.exit_code == 0


def test_fdt_dtb_isa_and_rvv_advertisement():
  # Default DTB advertises conservative rv64imafdc without vector extensions
  dtb_default = build_virt_dtb()
  assert b"rv64imafdc\x00" in dtb_default
  assert b"zve64d\x00" not in dtb_default

  # Opt-in RVV advertisement emits v and zve64d in riscv,isa & riscv,isa-extensions
  dtb_rvv = build_virt_dtb(advertise_rvv=True)
  assert b"rv64imafdcv_zicsr_zifencei_zve64d\x00" in dtb_rvv
  assert b"\x00v\x00" in dtb_rvv
  assert b"zve64d\x00" in dtb_rvv

  # Explicit ISA & extension list normalization (case-insensitive, deduplicated)
  dtb_custom = build_virt_dtb(
      isa="RV64IMAFDC_Zve64d",
      isa_extensions=("I", "M", "A", "F", "D", "C", "Zicsr", "Zifencei", "Zve64d", "i"),
  )
  assert b"rv64imafdc_zve64d\x00" in dtb_custom
  assert b"zve64d\x00" in dtb_custom
