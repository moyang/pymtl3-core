# Third-Party Notices and Open-Source Attributions

This project (`pymtl3-core`) is original work by **Moyang Wang
(`moyangwang@gmail.com`)** and **Yanghui Ou (`yo96@cornell.edu`)** licensed
under the BSD 3-Clause License (see `LICENSE`), built on top of and
interoperating with several open-source projects and specifications. All
third-party copyrights and licenses are respected as listed below.

---

## 1. PyMTL3 Hardware Modeling Framework
- **Project**: PyMTL3 (`https://github.com/pymtl/pymtl3`)
- **Copyright**: Copyright (c) Cornell University / PyMTL3 Contributors
- **License**: BSD 3-Clause License
- **Usage**: Used as the hardware modeling Domain-Specific Language (DSL) and
  simulation/translation framework, including the experimental C++17
  (`pymtl3.passes.sim_cpp`) and Rust/Cranelift Just-In-Time (JIT)
  (`pymtl3.passes.sim_rust`) simulation passes (branch `yo-experimental-sim`,
  Pull Request #298, as well as the flat-arena `sim_cpp` Application Binary
  Interface extension).
- **Reference RISC-V 64-bit General-Purpose plus Compressed (RV64GC)
  Unprivileged Register-Transfer Level (RTL)**: The
  unprivileged RV64IMAFDC arithmetic, Floating-Point Unit (FPU), and
  decompressor design patterns in `pymtl3_core/units/` are adapted from Moyang
  Wang's prior RV64GC gem5 co-simulation work in
  `https://github.com/moyang/pymtl3/tree/pymtl3_gem5_simobject_cosim/examples/ex05_gem5_cosim/rv64gc`
  (BSD 3-Clause License), extended here with full RISC-V Privileged v1.12
  Machine/Supervisor/User-mode support, Sv39 virtual memory, a hardware page
  table walker, a Translation Lookaside Buffer (TLB), trap delegation,
  interrupts, and Linux-booting System-on-Chip (SoC) infrastructure.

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
- **License**: GNU General Public License v2.0 (`GPL-2.0-only`)
- **Usage**: Unmodified upstream RISC-V 64-bit Linux kernel images (e.g., from
  Alpine Linux `linux-lts` packages or user-supplied builds) are **not**
  committed to this repository; they are fetched on demand by
  `scripts/fetch_linux_images.py` as guest software executed by the simulated
  processor.

## 4. BusyBox (and `musl` libc)
- **Project**: BusyBox (`https://busybox.net/`)
- **Copyright**: Copyright (c) Erik Andersen, Denys Vlasenko, and BusyBox
  Contributors
- **License**: GNU General Public License v2.0 (`GPL-2.0-only`)
- **Static C Library**: The Alpine Linux `busybox-static` binary fetched on
  demand is statically linked against `musl` libc (`https://musl.libc.org/`,
  MIT License).
- **Usage**: Static RISC-V 64-bit BusyBox binaries are **not** committed to
  this repository; they are fetched on demand by `scripts/fetch_linux_images.py`
  to assemble a minimal guest `initramfs.cpio` for verifying Linux User-mode
  userspace execution.

## 5. RISC-V Instruction Set Architecture (ISA) Specifications & UC Berkeley Rocket / BOOM Architectural Inspiration
- **Specifications**: RISC-V Unprivileged, Privileged, and Vector 1.0
  (`RVV 1.0` / `Zve64d`) Architecture Specifications
  (`https://riscv.org/technical/specifications/`), licensed under Creative
  Commons Attribution 4.0 International (`CC-BY-4.0`).
- **Architectural Inspiration**:
  - The 5-stage pipelined in-order core (`in-order`, `InOrderProc`)
    and QEMU `virt`-compatible Sv39 platform design draw architectural
    inspiration from **UC Berkeley's Rocket Chip** generator (`Apache-2.0` /
    `BSD-3-Clause`).
  - The configurable `W`-wide (default 5-wide) superscalar out-of-order core
    (`ooo`, `OooProc`) draws architectural inspiration from **UC
    Berkeley's BOOM (Berkeley Out-of-Order Machine)** / SonicBOOM
    (`BSD-3-Clause` / `Apache-2.0`).
  - The flagship 10-wide RV64GCV super-core (`hp_ooo`, `HpOooProc`) is an
    original, clean-room 100% pure PyMTL3 RTL microarchitecture inspired by
    published public architectural sizing of Apple M6 Super Core and ARM
    Neoverse V3/V4 / Cortex-X925 class processors and the public RISC-V Vector
    1.0 specification; no proprietary RTL or third-party core code is copied.
  - All cores are 100% original, clean-room PyMTL3 RTL implementations named
    descriptively (`fsm`, `in-order`, `ooo`, and `hp_ooo`) rather than using
    third-party commercial or academic core trademarks; no Rocket Chip or BOOM
    source code is copied.
  - The QEMU `virt` RISC-V machine memory map (`GPL-2.0`) is referenced
    strictly as a public hardware register/memory-map interface specification;
    no QEMU source code is copied.

## 6. Devicetree Specification
- **Specification**: Devicetree Specification v0.4 (`https://www.devicetree.org/`)
- **Usage**: `pymtl3_core/soc/dtb.py` is a clean-room Python implementation
  of the public Flattened Device Tree (FDT v17) binary format.

## 7. Benchmark Algorithms (Dhrystone & CoreMark)
- **Dhrystone 2.1**: Classic synthetic integer benchmark originally authored
  by Reinhold P. Weicker (1984/1988, public-domain benchmark algorithm),
  implemented in freestanding bare-metal RV64GC C in `benchmarks/bench_suite.c`.
- **CoreMark-Algorithm Kernels**: The `coremark` kernel in
  `benchmarks/bench_suite.c` is a clean-room freestanding bare-metal C
  implementation modeled on the four published Embedded Microprocessor Benchmark
  Consortium (EEMBC) CoreMark benchmark workloads (linked-list
  find/sort/reverse, 16-bit integer matrix operations, finite-state-machine
  string parsing, and 16-bit Cyclic Redundancy Check (CRC-16) verification;
  EEMBC CoreMark is licensed under `Apache-2.0`). Because it is a
  self-contained bare-metal implementation rather than unmodified EEMBC
  `core_main.c`, its metric is explicitly reported as **CoreMark-Algorithm
  Iter/MHz** alongside Instructions Per Cycle (IPC).
- **Super-Core & RVV 1.0 Proxy Suite (`benchmarks/supercore_bench.c`)**:
  Clean-room freestanding bare-metal RV64GC / RV64GCV C kernels authored from
  scratch to represent PassMark Single-Thread workload categories (integer ILP,
  double-precision matrix multiply and polynomial evaluation, integer matrix
  multiply, prime sieve, ARX cryptography, and memory streaming). No
  proprietary PassMark Software or Primate Labs Geekbench source code or
  binaries are included. Apple, M6, ARM, Neoverse, Cortex, PassMark, and
  Geekbench are trademarks of their respective owners.
