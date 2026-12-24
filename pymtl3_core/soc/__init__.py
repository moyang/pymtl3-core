"""
========================================================================
pymtl3_core/soc/__init__.py
========================================================================
QEMU `virt`-compatible System-on-Chip peripherals, FDT/DTB compiler,
and cycle-level PyMTL3 SoC wrapper.

Author : Moyang Wang (moyangwang@gmail.com)
"""

from .clint import Clint
from .dtb import (
    DEFAULT_DTB_ISA,
    DEFAULT_DTB_ISA_EXTENSIONS,
    RVV_DTB_ISA,
    RVV_DTB_ISA_EXTENSIONS,
    FdtNode,
    build_virt_dtb,
    compile_fdt,
    resolve_dtb_isa,
)
from .memory_map import (
    BOOTROM_BASE,
    BOOTROM_SIZE,
    CLINT_BASE,
    CLINT_SIZE,
    DEFAULT_DRAM_SIZE,
    DEFAULT_TIMEBASE_FREQ,
    DRAM_BASE,
    DTB_ADDR,
    INITRD_LOAD_ADDR,
    KERNEL_LOAD_ADDR,
    OPENSBI_LOAD_ADDR,
    PLIC_BASE,
    PLIC_SIZE,
    SYSCON_BASE,
    SYSCON_FAIL,
    SYSCON_PASS,
    SYSCON_RESET,
    SYSCON_SIZE,
    UART_BASE,
    UART_IRQ_ID,
    UART_SIZE,
    build_bootrom,
)
from .plic import Plic
from .soc_cl import LinuxBus, LinuxSoCCL, LinuxSoCSystem
from .uart import Uart16550

__all__ = [
    "BOOTROM_BASE",
    "BOOTROM_SIZE",
    "CLINT_BASE",
    "CLINT_SIZE",
    "Clint",
    "DEFAULT_DRAM_SIZE",
    "DEFAULT_TIMEBASE_FREQ",
    "DRAM_BASE",
    "DTB_ADDR",
    "FdtNode",
    "INITRD_LOAD_ADDR",
    "KERNEL_LOAD_ADDR",
    "LinuxBus",
    "LinuxSoCCL",
    "LinuxSoCSystem",
    "OPENSBI_LOAD_ADDR",
    "PLIC_BASE",
    "PLIC_SIZE",
    "Plic",
    "SYSCON_BASE",
    "SYSCON_FAIL",
    "SYSCON_PASS",
    "SYSCON_RESET",
    "SYSCON_SIZE",
    "UART_BASE",
    "UART_IRQ_ID",
    "UART_SIZE",
    "Uart16550",
    "build_bootrom",
    "DEFAULT_DTB_ISA",
    "DEFAULT_DTB_ISA_EXTENSIONS",
    "RVV_DTB_ISA",
    "RVV_DTB_ISA_EXTENSIONS",
    "build_virt_dtb",
    "resolve_dtb_isa",
    "compile_fdt",
]
