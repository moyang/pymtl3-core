# Architecture Specification (`pymtl3-core` Multi-Core RV64GC Platform and SoC)

This document specifies the **pluggable multi-core architecture** of
`pymtl3-core`, the shared RISC-V 64-bit General-Purpose, Compressed, and Vector
(RV64GC / RV64GCV) Register-Transfer Level (RTL) functional subunits, the four
built-in 100% pure PyMTL3 RTL processor cores (`fsm`, `in-order`, configurable
5-wide `ooo`, and flagship 10-wide super-core `hp_ooo`), the QEMU
`virt`-compatible System-on-Chip (SoC), and the six-backend simulation and
translation pipeline.

![Pluggable Core and System-on-Chip Architecture](figures/core_soc_architecture.png)

---

## 1. Instruction Set Architecture (ISA) Support

Every registered core in `pymtl3-core` implements the full **RV64IMAFDC**
unprivileged Instruction Set Architecture (ISA) plus the **Zicsr** and
**Zifencei** extensions and the **RISC-V Privileged Architecture v1.12**:

| Extension | Description | Implementing RTL Module(s) |
|---|---|---|
| **RV64I** | 64-bit base integer ISA (including 32-bit `*W` operations) | `IntAluMulDiv` + core control/datapath |
| **RV64M** | 64-bit / 32-bit integer multiply (`MUL`, `MULH`, `MULHSU`, `MULHU`, `MULW`) and exact RISC-V division/remainder (`DIV*`, `REM*`) | `IntAluMulDiv` |
| **RV64A** | Load-Reserved (`LR.W/D`), Store-Conditional (`SC.W/D`), and all 9 Atomic Memory Operations (`AMO*.W/D`: `SWAP`, `ADD`, `XOR`, `AND`, `OR`, `MIN`, `MAX`, `MINU`, `MAXU`) | `AmoAlu` + core Load/Store Unit (LSU) physical reservation register |
| **RV64F / RV64D** | IEEE-754 binary32 (NaN-boxed in 64-bit floating-point registers) and binary64 arithmetic, fused multiply-add (`FMADD*`), comparisons, conversions, sign injection, classify, and iterative restoring `FDIV`/`FSQRT` | `Fpu` (`pymtl3_core/units/fpu/`) |
| **RV64C** | 16-bit compressed instructions (Quadrants 0, 1, 2: `Zca` + `Zcd`) with illegal/reserved encoding detection and page-boundary-straddling 32-bit fetch support | `RvcDecomp` + core fetch engine |
| **Zicsr / Zifencei** | Atomic Control and Status Register (CSR) read/write/set/clear instructions and instruction-cache/buffer coherence flush (`FENCE.I`) | `CsrFile` + core front-end control |
| **Privileged v1.12** | Machine (`M`), Supervisor (`S`), and User (`U`) modes; `medeleg`/`mideleg` trap delegation; Direct & Vectored `mtvec`/`stvec`; `MRET`, `SRET`, `WFI`, `SFENCE.VMA`; 16 Physical Memory Protection (PMP) CSRs; `mcounteren`/`scounteren` counter gating | `CsrFile` + core privileged control / commit stage |
| **Sv39 Memory Management Unit (MMU)** | 39-bit canonical virtual addressing, 3-level hardware Page Table Walker (PTW) supporting 4 KiB pages, 2 MiB megapages, and 1 GiB gigapages, hardware Translation Lookaside Buffer (TLB), Address Space Identifier (ASID), Global Page Table Entry (`PTE.G`), `SUM`, `MXR`, `MPRV`, and Accessed/Dirty (`A`/`D`) bit checking | `Sv39Tlb`, `Sv39PermCheck`, `Sv39Ptw` + core LSU |
| **RISC-V Vector 1.0 (RVV 1.0, `Zve64d`, `hp_ooo`)** | 512-bit Vector Extension (`VLEN=512`, `ELEN=64`, `vlenb=64`), `SEW ∈ {8,16,32,64}`, `LMUL ∈ {1/8..8}`, `32 × 512b` Vector Register File (VRF), 8 parallel IEEE-754 `Fpu` Single Instruction, Multiple Data (SIMD) lanes (`16` FP64 FLOPs/cycle), `v0.t` masking, reductions, unit-stride/strided Sv39 vector memory with precise `vstart` traps, and lazy `mstatus.VS` context tracking | `VecUnit` (`VecDecode` + `VecUnit`) + `CsrFile(has_vector=True)` + `HpLsuUnit` |

---

## 2. Pluggable Multi-Core Design

To allow diverse microarchitectures to share **100% of the functional subunits,
SoC peripherals, six simulation backends, Linux boot infrastructure, benchmark
harness, and verification suite**, the codebase enforces a clean architectural
boundary between three layers:

1. **Shared Reusable Units & Structures (`pymtl3_core/units/`, `pymtl3_core/structures/`)**:
   - `pymtl3_core/isa/defs.py` (re-exported via `pymtl3_core.isa`) — Single source
     of truth for opcodes, Arithmetic Logic Unit (ALU) / Floating-Point Unit
     (FPU) operation codes, CSRs, trap causes, privilege levels, and Sv39 PTE
     bitfields.
   - `pymtl3_core/units/` — 16 verified units: `IntAluMulDiv`, `RvcDecomp`,
     `InstDecode`, `ImmGen`, `Fpu` (`units/fpu/`), `AmoAlu`, `LoadAlign`,
     `StoreAlign`, `AddrAlignCheck`, `IntRegFile`, `FpRegFile`, `Sv39Tlb`,
     `Sv39PermCheck`, `Sv39Ptw`, `CsrFile`, and `VecUnit` (`VecDecode` +
     `VecUnit`).
   - `pymtl3_core/structures/` — 11 parameterized microarchitectural structures:
     `BranchPred`, `TageBranchPred`, `L1ICache`, `HpL1ICache`, `HpL1DCache`,
     `HpL2Cache`, `FetchQueue`, `RenameTable`, `ReorderBuffer`, `StoreQueue`,
     and `IssueQueue`.
2. **Standard Core Interface Contract & Registry (`pymtl3_core/cores/`)**:
   - Cores are grouped by XLEN under `pymtl3_core/cores/rv64/` (extensible to
     `rv32/` for future 32-bit cores).
   - `interface.py` defines and validates (`validate_core_interface(..., xlen=64)`)
     the acyclic `val`/`rdy` 20-port top-level contract required of every core
     (including Batten-style `mngr2proc`, `proc2mngr`, and `stats_en`).
   - `registry.py` maps short core names (`fsm`, `in-order`, `ooo`, `hp_ooo`,
     or any user/entry-point registered core) via `CoreSpec` (recording `xlen`,
     `isa`, `extensions`, and `has_mmu`) to their PyMTL3 `Component`.
3. **Core-Agnostic SoC, Simulation, and Verification (`pymtl3_core/soc/`,
   `pymtl3_core/sim/`, `pymtl3_core/test_utils/`, `tests/`, `scripts/`)**:
   - `LinuxSoCSystem`, `ProcTestHarness`, `BaseProcTests`, `cpp_exporter.py`,
     `runner.py`, `soc_main.cc`, Command-Line Interface (CLI) entry points, and
     `pytest --core <name>` all operate purely against the validated core
     contract.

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
| `meip`, `seip` | Input | `Bits1` | Machine and Supervisor External Interrupt Pending lines (from Platform-Level Interrupt Controller (PLIC)) |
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

![Baseline Three Pluggable PyMTL3 RV64GC Core Microarchitectures (fsm, in-order, ooo)](figures/cores_microarch.png)

![HpOooProc 10-Wide Super-Core Out-of-Order RV64GCV Microarchitecture](figures/hp_ooo_arch.png)

All four cores are **100% pure PyMTL3 RTL** using strictly `<= 64`-bit
operations and compiling with **zero Python fallback blocks**
(`python_blocks == 0`) under both `CppCompiledPassGroup` and
`RustCompiledPassGroup`:

| Feature | `fsm` (`FsmProc`) | `in-order` (`InOrderProc`) | `ooo` (`OooProc`) | **`hp_ooo` (`HpOooProc`)** |
|---|---|---|---|---|
| **Detailed Core Docs** | [cores/rv64/fsm/README.md](../pymtl3_core/cores/rv64/fsm/README.md) | [cores/rv64/inorder/README.md](../pymtl3_core/cores/rv64/inorder/README.md) | [cores/rv64/ooo/README.md](../pymtl3_core/cores/rv64/ooo/README.md) | [cores/rv64/hp_ooo/README.md](../pymtl3_core/cores/rv64/hp_ooo/README.md) |
| **Microarchitecture** | Non-pipelined 16-state multi-cycle Finite-State Machine (FSM) | 5-stage pipelined scalar in-order (`IF`/`ID`/`EX`/`MEM`/`WB`) | Configurable `W`-wide superscalar out-of-order (OOO) (`1..8`, default `5`) | **10-wide super-core OOO (`4..12`, default `10`) + 512-bit RVV 1.0** |
| **Architectural Inspiration** | Minimal reference RV64GC FSM | Classic 5-stage scalar RISC-V (inspired by UC Berkeley Rocket) | Superscalar OOO (inspired by UC Berkeley BOOM) | **Apple M6 Super Core / ARM Neoverse V4 class** |
| **Instruction Fetch / L1 I-Cache** | 8-byte fetch buffer (`ibuf`), 1× `RvcDecomp` | 512 B direct-mapped `L1ICache` + store snoop | 1 KiB multi-line `L1ICache` (32 B/cycle) + `W × RvcDecomp` | **192 KiB 6-way 8-read `HpL1ICache` (64 B/cycle) + `10 × RvcDecomp` + 16-entry `HpFetchQueue`** |
| **Branch Prediction** | None | 64-entry Branch Target Buffer (BTB) + 64-entry GShare + 8-entry Return Address Stack (RAS) | 64-entry BTB + GShare + 8-RAS + eager OOO squash | **4-table geometric Tagged Geometric History Length (TAGE, `24b` Global History Register (GHR)) + 16-entry Loop + 128-entry 2-way BTB + 32-entry indirect BTB (`iBTB`) + 16-entry RAS** |
| **Issue / Execution Units** | 1× `IntAluMulDiv`, 1× `Fpu`, 1× LSU | 1× `IntAluMulDiv`, 1× `Fpu`, 1× LSU, full Int/FP forwarding | 16-entry Issue Queue (IQ), 5× `IntAluMulDiv`, 1× `Fpu`, 1P LSU + 8-entry Store Queue (SQ) with Store-to-Load Forwarding (STLF) | **`112`-entry distributed IQ (`4×16` Int + `32` Mem + `16` FP), 12-wide issue (`8×` ALU + `2×` Address Generation Unit (AGU) + `2×` FPU), 128 KiB 8-way 2R L1D + 1.5 MiB 12-way Private L2 + 32-entry 2P SQ (dual STLF) + 512b `VecUnit` (`8×` FPU lanes)** |
| **Renaming & Commit** | Direct architectural RF | In-order WB stage | 32-entry Register Alias Table (RAT) / Floating-Point RAT (FRAT), 32-entry Reorder Buffer (ROB), 8 Common Data Buses (CDBs), 5-wide commit | **16-slot Branch Checkpoint RAT (`O(32)` 1-cycle restore), 512-entry O(1)-squash ROB, 14 CDBs, 10-wide commit** |
| **Sv39 MMU / TLB** | Unified `Sv39Tlb` + `Sv39Ptw` | Split `itlb` + `dtlb` + shared `Sv39Ptw` | Split `itlb` + `dtlb` + shared `Sv39Ptw` + Memory-Mapped Input/Output (MMIO) guard | **Triple TLB (`itlb` + `2 × dtlb`) + shared `Sv39Ptw` + MMIO guard + VecUnit Sv39 bridge** |
| **Native RTL Blocks / Fallback** | **48** / **0** (`755` slots) | **61** / **0** (`1,628` slots) | **112** / **0** (`5,378` slots) | **272** / **0** (`323,283` slots; 1.82 MiB Static Random-Access Memory (SRAM)) |
| **Suite Instructions Per Cycle (IPC)** | `0.315` IPC | `0.784` IPC | `1.590` IPC | **2.450 IPC (`7.79×` vs. `fsm`)** |

### 3.1 Shared Architectural Behaviors Across All Four Cores

- **Combinational Directed Acyclic Graph (DAG)**: Every core structures
  its MMU and control combinational paths as a DAG (`up_mmu_req ->
  Sv39Tlb.up_lookup -> up_mmu_resp`) so PyMTL3 schedules zero combinational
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

`Sv39Tlb` combines a **64-entry direct-mapped 4 KiB TLB** (indexed by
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

Every registered core (`fsm`, `in-order`, `ooo`, `hp_ooo`, or any custom plug-in core)
executes from a single PyMTL3 RTL source across all six backends with verified
cycle-for-cycle, bit-for-bit architectural equivalence:

1. **Native PyMTL3 (`DefaultPassGroup`)**: Pure Python reference simulation
   with `linetrace` and Value Change Dump (VCD) waveform tracing.
2. **PyMTL3 Rust Engine (`RustSimPassGroup` & `RustCompiledPassGroup`)**:
   In-process Rust runtime and Cranelift Just-In-Time (JIT) compiler via
   `pymtl3.passes.sim_rust` (up to `162.49 kc/s` / `136.27` thousand
   Instructions Per Second (`kIPS`)).
3. **PyMTL3 C++17 Engine (`CppSimPassGroup` & `CppCompiledPassGroup`)**:
   In-process C++17 runtime and compiled RTL kernels via `pymtl3.passes.sim_cpp`
   (`PYMTL_CPP_BITS=1`, up to `332.48 kc/s` / `208.82 kIPS`).
4. **Standalone Zero-Python C++17 Binary (`cpp_standalone`)**:
   `pymtl3_core/sim/cpp_exporter.py` invokes PyMTL3's `sim_cpp` DAG, Kosaraju
   SCC scheduler, and Abstract Syntax Tree (AST) to C++17 compiler to emit
   `rv64gc_core_simcpp.hh/.cc` and `rv64gc_core_ports.hh` (using compact static
   `kSlotBinds` tables so even 322k-slot 1.82 MiB SRAM super-cores compile in
   seconds), then links with `pymtl3_core/sim/cpp_soc/soc_main.cc` at `-O3`
   into a zero-Python native binary sustaining up to **2.83 Mcycles/s** /
   **2.22 Million Instructions Per Second (MIPS)** on bare-metal suites and
   **8.39 Mcycles/s** (`fsm`) / **4.86 Mcycles/s** (`in-order`) during full
   Linux boot.

See [Benchmark Report](benchmarks.md) for full core performance and simulation
throughput numbers.

---

## 6. Known Architectural Limitations and Design Scope

1. **Cross-Page Misaligned Store Atomicity**: Misaligned loads buffer bytes
   internally before writing the destination register, leaving registers
   untouched on a second-page fault. Misaligned stores commit byte-by-byte
   through `dmem`; if a page-crossing misaligned store faults on the second
   page, bytes written to the first page are not rolled back.
2. **Physical Memory Protection (PMP) Enforcement**: The 16 PMP address CSRs
   (`pmpaddr0`–`pmpaddr15`) and configuration CSRs (`pmpcfg0`, `pmpcfg2`)
   implement architectural storage for OpenSBI probing and domain setup,
   without hardware PMP access-permission enforcement on memory transactions.
3. **Conservative `SFENCE.VMA` Granularity**: `Sv39Tlb` invalidates all TLB
   entries in 1 cycle on every `SFENCE.VMA` regardless of optional `rs1` or
   `rs2` operands (explicitly permitted by the RISC-V Privileged Specification).
4. **Single Hardware Thread (Hart)**: The current SoC instantiates a single
   RV64GC hart (`mhartid = 0`). Multi-core Symmetric Multiprocessing (SMP)
   coherence and Inter-Processor Interrupts (IPIs) are left for future work.
