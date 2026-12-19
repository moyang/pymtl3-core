"""
========================================================================
memory_map.py
========================================================================
QEMU `virt`-compatible physical memory map, interrupt numbers, and
BootROM generator for the PyMTL3 RV64GC Linux System-on-Chip (SoC).

Author : Moyang Wang (moyangwang@gmail.com)
"""

import struct

# ------------------------------------------------------------------------
# Physical Memory Map (QEMU virt compatible)
# ------------------------------------------------------------------------
BOOTROM_BASE = 0x0000_1000
BOOTROM_SIZE = 0x0001_0000  # 64 KiB (reset vector + embedded DTB)
DTB_OFFSET   = 0x0040       # DTB starts at 0x0000_1040 inside BootROM
DTB_ADDR     = BOOTROM_BASE + DTB_OFFSET

SYSCON_BASE  = 0x0010_0000  # SiFive Test Finisher (sifive,test1)
SYSCON_SIZE  = 0x0000_1000
SYSCON_FAIL  = 0x3333
SYSCON_PASS  = 0x5555       # Clean poweroff / shutdown
SYSCON_RESET = 0x7777       # Reboot

CLINT_BASE   = 0x0200_0000  # Core-Local Interruptor
CLINT_SIZE   = 0x0001_0000
CLINT_MSIP_OFFSET     = 0x0000
CLINT_MTIMECMP_OFFSET = 0x4000
CLINT_MTIME_OFFSET    = 0xBFF8

PLIC_BASE    = 0x0C00_0000  # Platform-Level Interrupt Controller
PLIC_SIZE    = 0x0400_0000

UART_BASE    = 0x1000_0000  # NS16550A Serial Console
UART_SIZE    = 0x0000_0100
UART_IRQ_ID  = 10

DRAM_BASE    = 0x8000_0000  # Main System RAM
DEFAULT_DRAM_SIZE = 128 * 1024 * 1024  # 128 MiB

# Standard Firmware / Kernel Load Addresses inside DRAM
OPENSBI_LOAD_ADDR = DRAM_BASE                  # 0x8000_0000
KERNEL_LOAD_ADDR  = DRAM_BASE + 0x0020_0000    # 0x8020_0000
INITRD_LOAD_ADDR  = DRAM_BASE + 0x0400_0000    # 0x8400_0000

# Default CLINT timer base frequency (10 MHz, matching QEMU virt)
DEFAULT_TIMEBASE_FREQ = 10_000_000


def build_bootrom(jump_addr: int = OPENSBI_LOAD_ADDR, dtb_bytes: bytes = b"") -> bytes:
  """Build the 64 KiB BootROM image with reset vector and embedded DTB.

  Reset vector at 0x0000_1000:
    0x1000: auipc t0, 0           # t0 = 0x1000
    0x1004: addi  a1, t0, 0x40    # a1 = DTB physical address (0x1040)
    0x1008: csrr  a0, mhartid     # a0 = hart ID (0)
    0x100c: ld    t0, 0x20(t0)    # t0 = jump_addr stored at 0x1020
    0x1010: jr    t0              # jump to firmware / OpenSBI
    0x1020: .dword jump_addr
    0x1040: <FDT/DTB binary>
  """
  if DTB_OFFSET + len(dtb_bytes) > BOOTROM_SIZE:
    raise ValueError(
        f"DTB size ({len(dtb_bytes)} bytes) exceeds BootROM capacity "
        f"({BOOTROM_SIZE - DTB_OFFSET} bytes)"
    )

  rom = bytearray(BOOTROM_SIZE)

  # Assemble the 5 standard RV64I reset instructions
  insts = [
      0x00000297,  # auipc t0(x5), 0
      0x04028593,  # addi  a1(x11), t0(x5), 0x40
      0xF1402573,  # csrrs a0(x10), mhartid(0xF14), x0
      0x0202B283,  # ld    t0(x5), 0x20(t0(x5))
      0x00028067,  # jalr  x0, 0(t0(x5))
  ]
  for i, insn in enumerate(insts):
    struct.pack_into("<I", rom, i * 4, insn)

  # 64-bit entry address at offset 0x20
  struct.pack_into("<Q", rom, 0x20, jump_addr & 0xFFFFFFFFFFFFFFFF)

  # Embedded Flattened Device Tree at offset 0x40
  if dtb_bytes:
    rom[DTB_OFFSET : DTB_OFFSET + len(dtb_bytes)] = dtb_bytes

  return bytes(rom)
