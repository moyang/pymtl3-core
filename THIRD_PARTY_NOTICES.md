# Third-Party Notices and Open-Source Attributions

This project (`pymtl3-rv64gc-core-linux`) is original work licensed under the
BSD 3-Clause License (see `LICENSE`), built on top of and interoperating with
several open-source projects and specifications. All third-party copyrights
and licenses are respected as listed below.

---

## 1. PyMTL3 Hardware Modeling Framework
- **Project**: PyMTL3 (`https://github.com/pymtl/pymtl3`)
- **Copyright**: Copyright (c) Cornell University / PyMTL3 Contributors
- **License**: BSD 3-Clause License
- **Usage**: Used as the hardware modeling DSL and simulation/translation
  framework, including the experimental C++17 (`pymtl3.passes.sim_cpp`) and
  Rust/Cranelift JIT (`pymtl3.passes.sim_rust`) simulation passes (branch
  `yo-experimental-sim`, PR #298).
- **Reference RV64GC Unprivileged RTL**: The unprivileged RV64IMAFDC
  arithmetic/FPU/decompressor design patterns in `rv64gc_linux/rtl/` are
  adapted from Moyang Wang's prior RV64GC gem5 co-simulation work in
  `https://github.com/moyang/pymtl3/tree/pymtl3_gem5_simobject_cosim/examples/ex05_gem5_cosim/rv64gc`
  (BSD 3-Clause License), extended here with full RISC-V Privileged v1.12
  M/S/U-mode support, Sv39 virtual memory, hardware page-table walker, TLB,
  trap delegation, interrupts, and Linux-booting SoC infrastructure.

## 2. OpenSBI (RISC-V Open Source Supervisor Binary Interface)
- **Project**: OpenSBI (`https://github.com/riscv-software-src/opensbi`)
- **Copyright**: Copyright (c) Western Digital Corporation or its affiliates
  and OpenSBI Contributors
- **License**: BSD 2-Clause License
- **Usage**: Official upstream OpenSBI binary releases (`fw_jump.bin`) are
  **not** committed to this repository; they are downloaded on demand by
  `scripts/fetch_linux_images.py` solely for booting Linux on the simulated
  core.

## 3. Linux Kernel
- **Project**: The Linux Kernel (`https://www.kernel.org/`)
- **Copyright**: Copyright (c) Linus Torvalds and Linux Kernel Contributors
- **License**: GNU General Public License v2.0 (GPL-2.0-only)
- **Usage**: Unmodified upstream RISC-V 64-bit Linux kernel images (e.g., from
  Alpine Linux `linux-lts` packages or user-supplied builds) are **not**
  committed to this repository; they are fetched on demand by
  `scripts/fetch_linux_images.py` as guest software executed by the simulated
  processor.

## 4. BusyBox
- **Project**: BusyBox (`https://busybox.net/`)
- **Copyright**: Copyright (c) Erik Andersen, Denys Vlasenko, and BusyBox
  Contributors
- **License**: GNU General Public License v2.0 (GPL-2.0-only)
- **Usage**: Static RISC-V 64-bit BusyBox binaries (e.g., from Alpine Linux
  `busybox-static`) are **not** committed to this repository; they are fetched
  on demand by `scripts/fetch_linux_images.py` to assemble a minimal guest
  `initramfs.cpio` for verifying Linux U-mode userspace execution.

## 5. RISC-V Instruction Set Architecture Specifications & Berkeley Rocket
- **Specifications**: RISC-V Unprivileged and Privileged Architecture
  Specifications (`https://riscv.org/technical/specifications/`), licensed
  under Creative Commons Attribution 4.0 International (CC-BY-4.0).
- **Architectural Inspiration**: The in-order RV64GC + Sv39 MMU + QEMU
  `virt`-compatible platform design draws architectural inspiration from UC
  Berkeley's Rocket Chip generator (Apache-2.0 / BSD-3-Clause) and the QEMU
  `virt` RISC-V machine memory map (GPL-2.0, referenced strictly as a public
  hardware register/memory-map interface specification; no QEMU source code is
  copied).

## 6. Devicetree Specification
- **Specification**: Devicetree Specification v0.4 (`https://www.devicetree.org/`)
- **Usage**: `rv64gc_linux/soc/dtb.py` is a clean-room Python implementation
  of the public FDT v17 binary format.
