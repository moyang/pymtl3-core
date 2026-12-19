# Architecture Specification (`RV64GCLinuxCoreRTL` and System-on-Chip)

This document specifies the microarchitecture of the Linux-capable PyMTL3
Register-Transfer Level (RTL) RISC-V 64-bit General-Purpose plus Compressed
(RV64GC) processor core (`RV64GCLinuxCoreRTL`) and its QEMU `virt`-compatible
System-on-Chip (SoC).

![Core and SoC Architecture](figures/core_soc_architecture.png)

---

## 1. Instruction Set Architecture (ISA) Support

`RV64GCLinuxCoreRTL` implements the full **RV64IMAFDC** unprivileged ISA plus
the **Zicsr** and **Zifencei** extensions and the **RISC-V Privileged
Architecture v1.12**:

| Extension | Description | Implementing RTL Module |
|---|---|---|
| **RV64I** | 64-bit base integer ISA (including 32-bit `*W` operations) | `AluMulDivRTL`, `RV64GCLinuxCoreRTL` |
| **RV64M** | 64-bit / 32-bit integer multiply (`MUL`, `MULH`, `MULHSU`, `MULHU`, `MULW`) and exact RISC-V division/remainder (`DIV*`, `REM*`) | `AluMulDivRTL` |
| **RV64A** | Load-Reserved (`LR.W/D`), Store-Conditional (`SC.W/D`), and all 9 Atomic Memory Operations (`AMO*.W/D`: `SWAP`, `ADD`, `XOR`, `AND`, `OR`, `MIN`, `MAX`, `MINU`, `MAXU`) | `RV64GCLinuxCoreRTL` (internal Read-Modify-Write Arithmetic Logic Unit (ALU) + physical reservation register) |
| **RV64F / RV64D** | IEEE-754 binary32 (NaN-boxed in 64-bit floating-point registers) and binary64 arithmetic, fused multiply-add (`FMADD*`), comparisons, conversions, sign injection, classify, and iterative restoring `FDIV`/`FSQRT` | `FpuRTL` |
| **RV64C** | 16-bit compressed instructions (Quadrants 0, 1, 2: `Zca` + `Zcd`) with illegal/reserved encoding detection and page-boundary-straddling 32-bit fetch support | `RvcDecompressorRTL`, `RV64GCLinuxCoreRTL` |
| **Zicsr / Zifencei** | Atomic Control and Status Register (CSR) read/write/set/clear instructions and instruction-buffer flush (`FENCE.I`) | `RV64GCLinuxCoreRTL` |
| **Privileged v1.12** | Machine (`M`), Supervisor (`S`), and User (`U`) modes; `medeleg`/`mideleg` trap delegation; Direct & Vectored `mtvec`/`stvec`; `MRET`, `SRET`, `WFI`, `SFENCE.VMA`; 16 Physical Memory Protection (PMP) CSRs; `mcounteren`/`scounteren` counter gating | `RV64GCLinuxCoreRTL` |
| **Sv39 Memory Management Unit (MMU)** | 39-bit canonical virtual addressing, 3-level hardware Page Table Walker (PTW) supporting 4 KiB pages, 2 MiB megapages, and 1 GiB gigapages, hardware Translation Lookaside Buffer (TLB), Address Space Identifier (ASID), Global Page Table Entry (`PTE.G`), `SUM`, `MXR`, `MPRV`, and Accessed/Dirty (`A`/`D`) bit checking | `Sv39TlbRTL`, `RV64GCLinuxCoreRTL` |

---

## 2. Pluggable Core Architecture and Reference `fsm` Core

To support multiple CPU microarchitectures (such as the reference
non-pipelined multi-cycle Finite-State Machine (FSM) core, future 5-stage
in-order pipelined cores, and out-of-order superscalar cores) while sharing
100% of the System-on-Chip (SoC), multi-backend simulation engines, and
verification suite, the RTL is split into two packages:

- **`rv64gc_linux/rtl/`**: Shared, reusable RV64GC functional subunits
  (`defs.py`, `AluMulDivRTL`, `RvcDecompressorRTL`, `FpuRTL`, `Sv39TlbRTL`).
- **`rv64gc_linux/cores/`**: Pluggable CPU core implementations registered in
  `rv64gc_linux/cores/registry.py` against the standard port contract in
  `rv64gc_linux/cores/interface.py` (`validate_core_interface`).

The built-in default core (`fsm`, implemented as `FsmRV64GCCoreRTL` in
`rv64gc_linux/cores/fsm/core.py`, with backward-compatible alias
`RV64GCLinuxCoreRTL`) is a non-pipelined, single-issue, in-order 16-state FSM
with four shared RTL submodules. Every `@update` and `@update_ff` block uses
strictly `<= 64`-bit operands and explicit PyMTL3 bitwidths so that all
**14 RTL blocks compile with zero Python fallback blocks** under both
`CppCompiledPassGroup` and `RustCompiledPassGroup`.

### 2.1 Standard Core Interface Contract (`rv64gc_linux/cores/interface.py`)

Every registered CPU core must expose these top-level ports (checked
automatically by `validate_core_interface()` and interned by `cpp_exporter.py`
so `LinuxSoCSystem`, `runner.py`, and `soc_main.cc` remain completely
microarchitecture-agnostic):

| Port | Direction | Type | Purpose |
|---|---|---|---|
| `imem` | Master | `MemMasterIfcRTL(*mk_mem_msg(8, 64, 64))` | 8-byte aligned physical instruction fetch bus |
| `dmem` | Master | `MemMasterIfcRTL(*mk_mem_msg(8, 64, 64))` | 1/2/4/8-byte physical data, Atomic Memory Operation (AMO), and Sv39 PTW bus |
| `core_id` | Input | `Bits64` | Hardware thread identifier exposed in `mhartid` (`0xF14`) |
| `reset_pc` | Input | `Bits64` | Reset entry Program Counter (PC) (default `0x0000_1000` BootROM) |
| `mtime` | Input | `Bits64` | Live Core-Local Interruptor (CLINT) time counter for `rdtime` (`0xC01`) |
| `meip`, `seip` | Input | `Bits1` | Machine and Supervisor External Interrupt Pending lines (from the Platform-Level Interrupt Controller, PLIC) |
| `mtip`, `msip` | Input | `Bits1` | Machine Timer and Software Interrupt Pending lines (from CLINT) |
| `commit_inst` | Output | `Bits1` | 1-cycle instruction retirement strobe |
| `commit_pc` | Output | `Bits64` | Virtual PC of the retired instruction |
| `commit_inst_bits` | Output | `Bits32` | Raw instruction parcel(s) of the retired instruction (16-bit masked for compressed instructions) |
| `pc_out` | Output | `Bits64` | Current architectural Program Counter |
| `priv_out` | Output | `Bits2` | Current privilege mode (`0=U`, `1=S`, `3=M`) |
| `minstret_out` | Output | `Bits64` | Current architectural `minstret` CSR count |
| `mcycle_out` | Output | `Bits64` | Current architectural `mcycle` CSR count |
| `halted` | Output | `Bits1` | Reserved halt status indicator (tied low `0`; shutdown is signaled via the SoC test finisher) |

### 2.2 Finite-State Machine and Acyclic Combinational Directed Acyclic Graph (DAG)

To eliminate combinational Strongly Connected Components (SCCs) during PyMTL3
scheduling, the MMU combinational path is split into three acyclic stages:

1. `up_mmu_req` drives `tlb.lookup_vpn`, `tlb.lookup_asid`, effective
   `mstatus`/`mip`, pending interrupt arbitration, and PTW Page Table Entry
   (PTE) physical addresses from registered state.
2. `Sv39TlbRTL.up_lookup` performs O(1) direct-mapped 4 KiB lookup plus
   4-entry superpage lookup.
3. `up_mmu_resp` validates Sv39 canonical addresses, U/S/`SUM`/`MXR`/`A`/`D`
   permissions, and constructs the final 56-bit physical address.

Key FSM behaviors:
- **Zero-bubble fetch and data issue**: On an 8-byte instruction fetch buffer
  (`ibuf`) miss in `ST_FETCH_CHECK` or a TLB hit in `ST_LSU_XLATE`, `imem.req`
  or `dmem.req` is driven combinationally in the same cycle whenever `req.rdy`
  is asserted, avoiding wasted request-setup cycles.
- **Page-straddling 32-bit instruction fetch**: When an instruction starts at
  byte offset 6 of an 8-byte word and `lo16[1:0] == 2'b11`, `ST_FETCH_HI_XLATE`
  independently translates `PC + 2` through the Sv39 MMU. If `PC + 2` crosses
  into an unmapped 4 KiB page, an Instruction Page Fault (cause 12) is raised
  with `epc = PC` and `tval = PC + 2`, matching the RISC-V specification.
- **Hardware misaligned load/store support**: Naturally aligned 1/2/4/8-byte
  loads and stores execute in a single `dmem` beat. Misaligned integer and
  floating-point accesses automatically decompose into sequential 1-byte beats
  (`ST_LSU_XLATE` -> `ST_MEM_WAIT`), translating every byte independently so
  even page-crossing misaligned accesses behave precisely. (Linux 7.3's boot
  benchmark measures this unit as `2.29x` faster than an explicit byte-by-byte
  load loop, reporting `2.29x byte access speed`.)
- **Lazy Floating-Point Unit (FPU) context tracking**: Executing any FP load,
  store, arithmetic operation, or FP CSR access when `mstatus.FS == 0` raises
  an Illegal Instruction exception (cause 2). Any modification to `f0..f31` or
  `fcsr`/`fflags`/`frm` automatically promotes `mstatus.FS` to `3` (Dirty) and
  asserts the computed read-only `mstatus.SD` bit (bit 63).
- **Write-Any-Read-Legal (WARL) CSR compliance**: Writing unsupported
  translation modes (such as Sv48 mode `9` or Sv57 mode `10`) to `satp` is
  cleanly ignored so upstream Linux automatically probes and selects Sv39
  (mode `8`). Reserved `mstatus.MPP == 2` writes are coerced to `PRIV_U`, and
  `mcountinhibit` accurately gates `mcycle` and `minstret`.

### 2.3 Sv39 Hardware TLB (`rv64gc_linux/rtl/tlb.py`)

`Sv39TlbRTL` combines:
- A **64-entry direct-mapped 4 KiB TLB** indexed by `vpn[5:0]`, with its valid
  bits packed into a single `Bits64` register.
- A **4-entry fully-associative superpage TLB** supporting 2 MiB megapages
  (`level=1`, matching `vpn[26:9]`) and 1 GiB gigapages (`level=2`, matching
  `vpn[26:18]`), with duplicate-slot replacement (matching Global `PTE.G=1`
  entries across ASIDs) to prevent stale entries.

Both arrays flush in **1 clock cycle** on `SFENCE.VMA`. On any TLB hit
permission failure, the core re-walks live page tables in memory before raising
a page fault, guaranteeing correct behavior when the operating system upgrades
PTE permissions or sets Accessed/Dirty bits without an intervening
`SFENCE.VMA`.

---

## 3. QEMU `virt`-Compatible SoC (`rv64gc_linux/soc/`)

Using the standard QEMU `virt` physical memory map allows unmodified upstream
OpenSBI and Linux kernels to boot using standard Devicetree drivers:

| Physical Address | Size | Peripheral | Linux / OpenSBI Driver |
|---|---|---|---|
| `0x0000_1000`–`0x0001_0FFF` | 64 KiB | BootROM + embedded Flattened Device Tree (FDT v17) Device Tree Blob (DTB) (`0x1040`) | Reset vector loads `a0=mhartid`, `a1=0x1040`, jumps to `0x8000_0000` |
| `0x0010_0000`–`0x0010_0FFF` | 4 KiB | SiFive Test Finisher (`sifive,test1`) | OpenSBI Supervisor Binary Interface (SBI) System Reset (`SRST`) `syscon-poweroff` (`0x5555`) & `syscon-reboot` (`0x7777`) |
| `0x0200_0000`–`0x0200_FFFF` | 64 KiB | CLINT (`sifive,clint0`) | `msip` (`0x0000`), `mtimecmp` (`0x4000`), `mtime` (`0xBFF8`) |
| `0x0C00_0000`–`0x0FFF_FFFF` | 64 MiB | SiFive PLIC (`sifive,plic-1.0.0`) | 31 Interrupt Request (IRQ) sources, M-mode (ctx 0) & S-mode (ctx 1) claim/complete |
| `0x1000_0000`–`0x1000_00FF` | 256 B | NS16550A Universal Asynchronous Receiver-Transmitter (UART) (`ns16550a`, IRQ #10) | OpenSBI `uart8250` & Linux `8250` serial console (with Divisor Latch Access Bit (DLAB) & loopback) |
| `0x8000_0000`–`0x87FF_FFFF` | 128 MiB (default) | Main System Dynamic Random-Access Memory (DRAM) | OpenSBI (`0x8000_0000`), Linux `Image` (`0x8020_0000`), `initramfs` (`0x8400_0000`) |

### Pure-Python Flattened Device Tree (FDT v17) Compiler

`rv64gc_linux/soc/dtb.py` compiles a Devicetree Specification v0.4 compliant
FDT v17 binary directly in Python without requiring an external `dtc` binary.
It advertises `rv64imafdc` + `zicsr` + `zifencei`, `mmu-type = "riscv,sv39"`,
`timebase-frequency = 10 MHz`, CLINT, PLIC, NS16550A UART (IRQ 10),
`sifive,test1` poweroff/reboot, and `/chosen` (`bootargs`, `stdout-path`,
`linux,initrd-start`, `linux,initrd-end`).

---

## 4. Multi-Backend Simulation and Translation Flow

![Multi-Backend Simulation and Translation Flow](figures/sim_translation_flow.png)

A single PyMTL3 RTL source (`RV64GCLinuxCoreRTL`) drives all six execution
backends with verified cycle-for-cycle, bit-for-bit architectural equivalence:

1. **Native PyMTL3 (`DefaultPassGroup`)**: Pure Python reference simulation
   with full `linetrace` and Value Change Dump (VCD) waveform support.
2. **PyMTL3 C++17 Engine (`CppSimPassGroup` & `CppCompiledPassGroup`)**:
   In-process C++17 runtime and compiled RTL kernels via `pymtl3.passes.sim_cpp`
   (`PYMTL_CPP_BITS=1`).
3. **PyMTL3 Rust Engine (`RustSimPassGroup` & `RustCompiledPassGroup`)**:
   In-process Rust runtime and Cranelift Just-In-Time (JIT) compiler via
   `pymtl3.passes.sim_rust` (~7.8 Mcycles/s core throughput).
4. **Standalone Zero-Python C++17 Binary (`cpp_standalone`)**:
   `rv64gc_linux/sim/cpp_exporter.py` invokes PyMTL3's `sim_cpp` DAG, Kosaraju
   SCC scheduler, and Abstract Syntax Tree (AST) to C++17 kernel compiler
   (supporting both `sim_cpp` inline-struct and flat-arena Application Binary
   Interfaces) to emit `rv64gc_core_simcpp.hh/.cc`, then compiles it with
   `rv64gc_linux/sim/cpp_soc/soc_main.cc` at `-O3` into a native binary
   sustaining **8.39 Mcycles/s** during full upstream Linux booting (and up to
   **9.7 Mcycles/s** on standalone core benchmarks).

---

## 5. Known Architectural Limitations and Design Scope

To keep the RTL model concise, readable, and strictly within the `<= 64`-bit
native-translatable PyMTL3 subset, the following scope boundaries apply:

1. **Floating-Point Accrued Exception Flags (`fcsr.fflags`)**: `FpuRTL`
   implements IEEE-754 binary32 (NaN-boxed) and binary64 arithmetic, all five
   rounding modes—Round to Nearest, ties to Even (`RNE`), Round towards Zero
   (`RTZ`), Round Down towards $-\infty$ (`RDN`), Round Up towards $+\infty$
   (`RUP`), and Round to Nearest, ties to Max Magnitude (`RMM`)—comparisons,
   conversions, sign injection, classify, and iterative restoring `FDIV`/`FSQRT`.
   The `fcsr`/`frm`/`fflags` registers are readable and writable by software
   (preserving floating-point state across Linux context switches), while
   hardware accumulation of IEEE-754 exception flags—Invalid Operation (`NV`),
   Divide by Zero (`DZ`), Overflow (`OF`), Underflow (`UF`), and Inexact
   (`NX`)—is left for future work.
2. **Cross-Page Misaligned Store Atomicity**: Misaligned loads buffer bytes
   internally before writing the destination register, so a page fault on the
   second page leaves architectural registers untouched. Misaligned stores
   commit byte-by-byte through `dmem`; if a misaligned store straddles a 4 KiB
   page boundary and faults on the second page, bytes already written to the
   first page are not rolled back.
3. **Physical Memory Protection (PMP) Enforcement**: The 16 PMP address CSRs
   (`pmpaddr0`–`pmpaddr15`) and configuration CSRs (`pmpcfg0`, `pmpcfg2`)
   implement architectural storage required for OpenSBI cold-boot probing and
   domain setup, without hardware PMP access-permission enforcement on memory
   transactions.
4. **Conservative `SFENCE.VMA` Granularity**: `Sv39TlbRTL` invalidates all TLB
   entries in a single clock cycle on every `SFENCE.VMA` instruction regardless
   of optional `rs1` (virtual address) or `rs2` (ASID) operands. Over-flushing
   is explicitly permitted by the RISC-V Privileged Architecture Specification
   and guarantees strict coherence at negligible cost for a 68-entry TLB.
5. **Single Hardware Thread (Hart)**: The current SoC instantiates a single
   RV64GC hart (`mhartid = 0`). Multi-core symmetric multiprocessing (SMP)
   coherence and inter-processor interrupts across multiple harts are left for
   future work.
