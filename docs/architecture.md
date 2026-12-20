# Architecture Specification (`pymtl3-core` Multi-Core RV64GC Platform and SoC)

This document specifies the **pluggable multi-core architecture** of
`pymtl3-core`, the shared RISC-V 64-bit General-Purpose plus Compressed
(RV64GC) Register-Transfer Level (RTL) functional subunits, the three built-in
100% pure PyMTL3 RTL processor cores (`fsm`, `in-order`, and configurable
5-wide `ooo`), the QEMU `virt`-compatible System-on-Chip (SoC), and the
six-backend simulation and translation pipeline.

![Pluggable Core and System-on-Chip Architecture](figures/core_soc_architecture.png)

---

## 1. Instruction Set Architecture (ISA) Support

Every registered core in `pymtl3-core` implements the full **RV64IMAFDC**
unprivileged Instruction Set Architecture (ISA) plus the **Zicsr** and
**Zifencei** extensions and the **RISC-V Privileged Architecture v1.12**:

| Extension | Description | Implementing RTL Module(s) |
|---|---|---|
| **RV64I** | 64-bit base integer ISA (including 32-bit `*W` operations) | `AluMulDivRTL` + core control/datapath |
| **RV64M** | 64-bit / 32-bit integer multiply (`MUL`, `MULH`, `MULHSU`, `MULHU`, `MULW`) and exact RISC-V division/remainder (`DIV*`, `REM*`) | `AluMulDivRTL` |
| **RV64A** | Load-Reserved (`LR.W/D`), Store-Conditional (`SC.W/D`), and all 9 Atomic Memory Operations (`AMO*.W/D`: `SWAP`, `ADD`, `XOR`, `AND`, `OR`, `MIN`, `MAX`, `MINU`, `MAXU`) | Core Load/Store Unit (LSU) Read-Modify-Write Arithmetic Logic Unit (ALU) + physical reservation register |
| **RV64F / RV64D** | IEEE-754 binary32 (NaN-boxed in 64-bit floating-point registers) and binary64 arithmetic, fused multiply-add (`FMADD*`), comparisons, conversions, sign injection, classify, and iterative restoring `FDIV`/`FSQRT` | `FpuRTL` (Floating-Point Unit, FPU) |
| **RV64C** | 16-bit compressed instructions (Quadrants 0, 1, 2: `Zca` + `Zcd`) with illegal/reserved encoding detection and page-boundary-straddling 32-bit fetch support | `RvcDecompressorRTL` + core fetch engine |
| **Zicsr / Zifencei** | Atomic Control and Status Register (CSR) read/write/set/clear instructions and instruction-cache/buffer coherence flush (`FENCE.I`) | Core CSR & front-end control |
| **Privileged v1.12** | Machine (`M`), Supervisor (`S`), and User (`U`) modes; `medeleg`/`mideleg` trap delegation; Direct & Vectored `mtvec`/`stvec`; `MRET`, `SRET`, `WFI`, `SFENCE.VMA`; 16 Physical Memory Protection (PMP) CSRs; `mcounteren`/`scounteren` counter gating | Core privileged state machine / commit stage |
| **Sv39 Memory Management Unit (MMU)** | 39-bit canonical virtual addressing, 3-level hardware Page Table Walker (PTW) supporting 4 KiB pages, 2 MiB megapages, and 1 GiB gigapages, hardware Translation Lookaside Buffer (TLB), Address Space Identifier (ASID), Global Page Table Entry (`PTE.G`), `SUM`, `MXR`, `MPRV`, and Accessed/Dirty (`A`/`D`) bit checking | `Sv39TlbRTL` + core PTW / LSU |

---

## 2. Pluggable Multi-Core Design

To allow diverse microarchitectures to share **100% of the functional subunits,
SoC peripherals, six simulation backends, Linux boot infrastructure, benchmark
harness, and verification suite**, the codebase enforces a clean architectural
boundary between three layers:

1. **Shared Reusable Units & Structures (`pymtl3_core/units/`, `pymtl3_core/structures/`)**:
   - `pymtl3_core/rtl/defs.py` (re-exported via `pymtl3_core.isa`) — Single source
     of truth for opcodes, ALU/FPU operation codes, CSRs, trap causes, privilege
     levels, and Sv39 PTE bitfields.
   - `pymtl3_core/units/` — 15 verified units: `IntAluMulDiv`, `RvcDecomp`,
     `InstDecode`, `ImmGen`, `Fpu` (`units/fpu/`), `AmoAlu`, `LoadAlign`,
     `StoreAlign`, `AddrAlignCheck`, `IntRegFile`, `FpRegFile`, `Sv39Tlb`,
     `Sv39PermCheck`, `Sv39Ptw`, and `CsrFile`.
   - `pymtl3_core/structures/` — 7 parameterized microarchitectural structures:
     `BranchPred`, `L1ICache`, `FetchQueue`, `RenameTable`, `ReorderBuffer`,
     `StoreQueue`, and `IssueQueue`.
2. **Standard Core Interface Contract & Registry (`pymtl3_core/cores/`)**:
   - `interface.py` defines and validates (`validate_core_interface()`) the
     acyclic `val`/`rdy` 20-port top-level contract required of every core
     (including Batten-style `mngr2proc`, `proc2mngr`, and `stats_en`).
   - `registry.py` maps short core names (`fsm`, `in-order`, `ooo`, or any
     user/entry-point registered core) via `CoreSpec` to their PyMTL3 `Component`.
3. **Core-Agnostic SoC, Simulation, and Verification (`pymtl3_core/soc/`,
   `pymtl3_core/sim/`, `pymtl3_core/test_utils/`, `tests/`, `scripts/`)**:
   - `LinuxSoCSystem`, `ProcTestHarness`, `BaseProcTests`, `cpp_exporter.py`,
     `runner.py`, `soc_main.cc`, CLI entry points, and `pytest --core <name>` all
     operate purely against the validated core contract.

### 2.1 Standard Core Interface Contract (`pymtl3_core/cores/interface.py`)

Every registered Central Processing Unit (CPU) core must accept
`default_reset_pc=0x00001000` in `construct()` and expose these 20 top-level
ports:

| Port | Direction | Type | Purpose |
|---|---|---|---|
| `imem` | Master | `MasterIfcRTL(*mk_mem_msg(8, 64, 64))` | Acyclic `val`/`rdy` 8-byte aligned physical instruction fetch bus |
| `dmem` | Master | `MasterIfcRTL(*mk_mem_msg(8, 64, 64))` | Acyclic `val`/`rdy` 1/2/4/8-byte physical data, AMO, and Sv39 PTW bus |
| `mngr2proc` | Recv | `RecvIfcRTL(Bits64)` | Batten ECE 4750 manager-to-processor stream (`CSR 0xFC0`) |
| `proc2mngr` | Send | `SendIfcRTL(Bits64)` | Batten ECE 4750 processor-to-manager stream (`CSR 0x7C0`) |
| `core_id` | Input | `Bits64` | Hardware thread identifier exposed in `mhartid` (`0xF14`) |
| `reset_pc` | Input | `Bits64` | Reset entry Program Counter (PC) (default `0x0000_1000` BootROM) |
| `mtime` | Input | `Bits64` | Live Core-Local Interruptor (CLINT) time counter for `rdtime` (`0xC01`) |
| `meip`, `seip` | Input | `Bits1` | Machine and Supervisor External Interrupt Pending lines (from PLIC) |
| `mtip`, `msip` | Input | `Bits1` | Machine Timer and Software Interrupt Pending lines (from CLINT) |
| `commit_inst` | Output | `Bits1` | 1-cycle instruction retirement strobe (high whenever >=1 instruction commits) |
| `commit_pc` | Output | `Bits64` | Virtual PC of the retired instruction (head retired PC on superscalar cores) |
| `commit_inst_bits` | Output | `Bits32` | Raw instruction parcel(s) of the retired instruction (16-bit masked for compressed instructions) |
| `pc_out` | Output | `Bits64` | Current architectural Program Counter |
| `priv_out` | Output | `Bits2` | Current privilege mode (`0=U`, `1=S`, `3=M`) |
| `minstret_out` | Output | `Bits64` | Current architectural `minstret` CSR count |
| `mcycle_out` | Output | `Bits64` | Current architectural `mcycle` CSR count |
| `stats_en` | Output | `Bits1` | Batten ECE 4750 performance counter enable (`CSR 0x7C1`) |
| `halted` | Output | `Bits1` | Reserved halt status indicator (tied low `0`; shutdown uses the SoC test finisher) |

---

## 3. Built-In Pluggable Core Microarchitectures

![Three Pluggable PyMTL3 RV64GC Core Microarchitectures](figures/cores_microarch.png)

All three cores are **100% pure PyMTL3 RTL** using strictly `<= 64`-bit
operations and compiling with **zero Python fallback blocks**
(`python_blocks == 0`) under both `CppCompiledPassGroup` and
`RustCompiledPassGroup`:

| Feature | `fsm` (`FsmProc`) | `in-order` (`InOrderProc`) | `ooo` (`OooProc`) |
|---|---|---|---|
| **Detailed Core Docs** | [cores/fsm/README.md](../pymtl3_core/cores/fsm/README.md) | [cores/inorder/README.md](../pymtl3_core/cores/inorder/README.md) | [cores/ooo/README.md](../pymtl3_core/cores/ooo/README.md) |
| **Microarchitecture** | Non-pipelined 16-state multi-cycle Finite-State Machine (FSM) | 5-stage pipelined scalar in-order (Instruction Fetch (`IF`), Instruction Decode (`ID`), Execute (`EX`), Memory (`MEM`), Writeback (`WB`)) | Configurable `W`-wide superscalar out-of-order (OOO) (`1 <= W <= 8`, default `W = 5`) |
| **Architectural Inspiration** | Minimal reference RV64GC FSM | Classic 5-stage scalar RISC-V pipelines (inspired by UC Berkeley Rocket) | Superscalar out-of-order RISC-V cores (inspired by UC Berkeley Berkeley Out-of-Order Machine (BOOM)) |
| **Instruction Fetch / Level-1 Instruction Cache (L1 I-Cache)** | 8-byte fetch buffer (`ibuf`), 1× `RvcDecompressorRTL` | 512 B direct-mapped L1 I-Cache (`64 × 8 B`) + store snoop | 1 KiB multi-line L1 I-Cache (`128 × 8 B`, up to 32 B/cycle) + `W × RvcDecompressorRTL` + store snoop |
| **Branch Prediction** | None (resolve in Execute) | 64-entry Branch Target Buffer (BTB) + 64-entry 2-bit GShare Branch History Table (BHT) + 8-entry Return Address Stack (RAS) | 64-entry BTB + 64-entry 2-bit GShare BHT + 8-entry RAS + eager OOO misprediction squash |
| **Issue / Execution Units** | 1× `AluMulDivRTL`, 1× `FpuRTL`, 1× LSU | 1× `AluMulDivRTL`, 1× `FpuRTL`, 1× LSU, full Int/FP forwarding | 16-entry age-ordered Issue Queue (IQ), `W × AluMulDivRTL` (5 pipes), 1× `FpuRTL`, OOO LSU + 8-entry Store Queue (SQ) with 1-cycle Store-to-Load Forwarding (STLF) |
| **Renaming & Commit** | Direct architectural Register File (RF) | In-order WB stage | 32-entry Int/FP Register Alias Tables (RAT/FRAT), 32-entry circular Reorder Buffer (ROB), `W + 3` Common Data Bus (CDB) wakeups, `W`-wide in-order commit |
| **Sv39 MMU / TLB** | Unified `Sv39TlbRTL` + 3-level PTW | Split `itlb` + `dtlb` (`2 × Sv39TlbRTL`) + shared 3-level PTW | Split `itlb` + `dtlb` (`2 × Sv39TlbRTL`) + shared 3-level PTW + non-speculative Memory-Mapped Input/Output (MMIO) load guard |
| **Native RTL Blocks / Fallback** | **14** blocks / **0** fallback (`553` slots) | **15** blocks / **0** fallback (`1,399` slots) | **22** blocks / **0** fallback (`3,367` C++ / `3,345` Rust slots) |
| **Suite Instructions Per Cycle (IPC) / Linux Boot Cycles** | `0.315` IPC / `1.87B` cycles | `0.784` IPC / `740M` cycles (**2.53×**) | **1.589 IPC** / **466M cycles (4.01×)** |

### 3.1 Shared Architectural Behaviors Across All Three Cores

- **Combinational Directed Acyclic Graph (DAG)**: Every core structures
  its MMU and control combinational paths as a DAG (`up_mmu_req ->
  Sv39TlbRTL.up_lookup -> up_mmu_resp`) so PyMTL3 schedules zero combinational
  Strongly Connected Components (SCCs).
- **Page-Straddling 32-Bit Instruction Fetch**: Fetching a 32-bit instruction
  starting at offset `0xFFE` of a 4 KiB page independently translates `PC + 2`
  and raises an exact Instruction Page Fault (`epc = PC`, `tval = PC + 2`) if
  the second half crosses into an unmapped page.
- **Hardware Misaligned Loads & Stores**: Naturally aligned 1/2/4/8-byte
  accesses complete in a single `dmem` beat; misaligned accesses decompose into
  independently translated 1-byte beats.
- **Lazy FPU Context Tracking**: Executing any floating-point instruction or
  FP CSR access when `mstatus.FS == 0` raises an Illegal Instruction exception
  (cause 2); any write to `f0..f31` or `fcsr`/`frm`/`fflags` promotes
  `mstatus.FS` to `3` (Dirty) and asserts read-only `mstatus.SD` (bit 63).
- **Write-Any-Read-Legal (WARL) CSR Semantics**: Unsupported `satp` translation
  modes (Sv48 mode `9`, Sv57 mode `10`) are cleanly ignored so unmodified Linux
  probes and selects Sv39 (mode `8`); reserved `mstatus.MPP == 2` writes coerce
  to User mode (`PRIV_U`); `mcountinhibit` accurately gates `mcycle`/`minstret`.

### 3.2 Sv39 Hardware TLB (`pymtl3_core/units/Sv39Tlb.py`)

`Sv39TlbRTL` combines a **64-entry direct-mapped 4 KiB TLB** (indexed by
`vpn[5:0]`, valid bits packed in a single `Bits64`) and a **4-entry
fully-associative superpage TLB** supporting 2 MiB megapages (`level=1`) and
1 GiB gigapages (`level=2`) with Global (`PTE.G=1`) cross-ASID matching and
duplicate-slot replacement. Both arrays flush in **1 clock cycle** on
`SFENCE.VMA`. On any TLB hit permission failure, the core re-walks live page
tables in memory before raising a page fault so operating-system permission
upgrades without an intervening `SFENCE.VMA` execute accurately.

---

## 4. QEMU `virt`-Compatible SoC (`pymtl3_core/soc/`)

Using the standard QEMU `virt` physical memory map lets unmodified upstream
OpenSBI and Linux kernels boot with standard Devicetree drivers:

| Physical Address | Size | Peripheral | Linux / OpenSBI Driver |
|---|---|---|---|
| `0x0000_1000`–`0x0001_0FFF` | 64 KiB | BootROM + embedded Flattened Device Tree (FDT v17) Device Tree Blob (DTB) (`0x1040`) | Reset vector loads `a0=mhartid`, `a1=0x1040`, jumps to `0x8000_0000` |
| `0x0010_0000`–`0x0010_0FFF` | 4 KiB | SiFive Test Finisher (`sifive,test1`) | OpenSBI Supervisor Binary Interface (SBI) System Reset (`SRST`) `syscon-poweroff` (`0x5555`) & `syscon-reboot` (`0x7777`) |
| `0x0200_0000`–`0x0200_FFFF` | 64 KiB | CLINT (`sifive,clint0`) | `msip` (`0x0000`), `mtimecmp` (`0x4000`), `mtime` (`0xBFF8`) |
| `0x0C00_0000`–`0x0FFF_FFFF` | 64 MiB | SiFive PLIC (`sifive,plic-1.0.0`) | 31 Interrupt Request (IRQ) sources, M-mode (ctx 0) & S-mode (ctx 1) claim/complete |
| `0x1000_0000`–`0x1000_00FF` | 256 B | NS16550A Universal Asynchronous Receiver-Transmitter (UART) (`ns16550a`, IRQ #10) | OpenSBI `uart8250` & Linux `8250` serial console (with Divisor Latch Access Bit (DLAB) & loopback) |
| `0x8000_0000`–`0x87FF_FFFF` | 128 MiB (default) | Main System Dynamic Random-Access Memory (DRAM) | OpenSBI (`0x8000_0000`), Linux `Image` (`0x8020_0000`), `initramfs` (`0x8400_0000`) |

`pymtl3_core/soc/dtb.py` compiles a Devicetree Specification v0.4 compliant
FDT v17 binary directly in Python (no external `dtc` required), advertising
`rv64imafdc` + `zicsr` + `zifencei`, `mmu-type = "riscv,sv39"`,
`timebase-frequency = 10 MHz`, CLINT, PLIC, NS16550A UART (IRQ 10),
`sifive,test1`, and `/chosen`.

---

## 5. Multi-Backend Simulation and Translation Flow

![Multi-Backend Simulation and Translation Flow](figures/sim_translation_flow.png)

Every registered core (`fsm`, `in-order`, `ooo`, or any custom plug-in core)
executes from a single PyMTL3 RTL source across all six backends with verified
cycle-for-cycle, bit-for-bit architectural equivalence:

1. **Native PyMTL3 (`DefaultPassGroup`)**: Pure Python reference simulation
   with `linetrace` and Value Change Dump (VCD) waveform tracing.
2. **PyMTL3 Rust Engine (`RustSimPassGroup` & `RustCompiledPassGroup`)**:
   In-process Rust runtime and Cranelift Just-In-Time (JIT) compiler via
   `pymtl3.passes.sim_rust` (up to `333 kc/s` / `276` thousand Instructions Per
   Second (`kIPS`)).
3. **PyMTL3 C++17 Engine (`CppSimPassGroup` & `CppCompiledPassGroup`)**:
   In-process C++17 runtime and compiled RTL kernels via `pymtl3.passes.sim_cpp`
   (`PYMTL_CPP_BITS=1`, up to `378 kc/s` / `287 kIPS`).
4. **Standalone Zero-Python C++17 Binary (`cpp_standalone`)**:
   `pymtl3_core/sim/cpp_exporter.py` invokes PyMTL3's `sim_cpp` DAG, Kosaraju
   SCC scheduler, and Abstract Syntax Tree (AST) to C++17 compiler to emit
   `rv64gc_core_simcpp.hh/.cc` and `rv64gc_core_ports.hh`, then links with
   `pymtl3_core/sim/cpp_soc/soc_main.cc` at `-O3` into a zero-Python native
   binary sustaining up to **8.59 Mcycles/s** (`fsm`) and **4.05 Million
   Instructions Per Second (MIPS)** (`in-order`).

See [Benchmark Report](benchmarks.md) for full core performance and simulation
throughput numbers.

---

## 6. Known Architectural Limitations and Design Scope

1. **Floating-Point Accrued Exception Flags (`fcsr.fflags`)**: `FpuRTL`
   implements IEEE-754 binary32 (NaN-boxed) and binary64 arithmetic, all five
   rounding modes—Round to Nearest, ties to Even (`RNE`), Round towards Zero
   (`RTZ`), Round Down towards $-\infty$ (`RDN`), Round Up towards $+\infty$
   (`RUP`), and Round to Nearest, ties to Max Magnitude (`RMM`)—comparisons,
   conversions, sign injection, classify, and iterative restoring `FDIV`/`FSQRT`.
   The `fcsr`/`frm`/`fflags` CSRs are readable and writable by software, while
   hardware accumulation of IEEE-754 accrued exception flags—Invalid Operation
   (`NV`), Divide by Zero (`DZ`), Overflow (`OF`), Underflow (`UF`), and
   Inexact (`NX`)—is left for future work.
2. **Cross-Page Misaligned Store Atomicity**: Misaligned loads buffer bytes
   internally before writing the destination register, leaving registers
   untouched on a second-page fault. Misaligned stores commit byte-by-byte
   through `dmem`; if a page-crossing misaligned store faults on the second
   page, bytes written to the first page are not rolled back.
3. **Physical Memory Protection (PMP) Enforcement**: The 16 PMP address CSRs
   (`pmpaddr0`–`pmpaddr15`) and configuration CSRs (`pmpcfg0`, `pmpcfg2`)
   implement architectural storage for OpenSBI probing and domain setup,
   without hardware PMP access-permission enforcement on memory transactions.
4. **Conservative `SFENCE.VMA` Granularity**: `Sv39TlbRTL` invalidates all TLB
   entries in 1 cycle on every `SFENCE.VMA` regardless of optional `rs1` or
   `rs2` operands (explicitly permitted by the RISC-V Privileged Specification).
5. **Single Hardware Thread (Hart)**: The current SoC instantiates a single
   RV64GC hart (`mhartid = 0`). Multi-core Symmetric Multiprocessing (SMP)
   coherence and Inter-Processor Interrupts (IPIs) are left for future work.
