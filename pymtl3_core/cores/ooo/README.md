# `ooo` Core — Configurable `W`-Wide Superscalar Out-of-Order RV64GC Core (`OooProc`)

The `ooo` core (`OooProc`, legacy alias `OooRV64GCCoreRTL`) is a **configurable `W`-wide superscalar
out-of-order (OOO)** (`1 <= width <= 8`, **default `width = 5`**) RISC-V 64-bit
General-Purpose plus Compressed (RV64GC) processor core written in **100% pure
PyMTL3 Register-Transfer Level (RTL)** with zero Python fallback blocks.
Architecturally inspired by superscalar out-of-order RISC-V designs such as UC
Berkeley's Berkeley Out-of-Order Machine (BOOM), `ooo` sustains up to **4.23
Instructions Per Cycle (IPC)** on instruction-level-parallel workloads, **1.59
IPC overall** (**5.05×** over `fsm` and **2.03×** over `in-order`), and boots
unmodified **OpenSBI v1.9 + Alpine Linux 7.3.9 Long-Term Support (LTS) +
BusyBox 1.38.0** in **`466,295,812` cycles** (**4.01×** fewer cycles than `fsm`
and **1.59×** fewer cycles than `in-order`).

- **Top-Level Composition**: [OooProc.py](OooProc.py) (structurally composes
  [FetchFrontend.py](FetchFrontend.py), [DecodeRenameUnit.py](DecodeRenameUnit.py),
  [ExecCluster.py](ExecCluster.py), [OooLsuUnit.py](OooLsuUnit.py),
  [CommitUnit.py](CommitUnit.py), plus shared structures in
  `pymtl3_core/structures/` and shared functional units in `pymtl3_core/units/`)
- **Co-Located Processor Tests**: [test/OooProc_test.py](test/OooProc_test.py)
- **Dedicated Microarchitecture Tests**: [tests/test_ooo_microarch.py](../../../tests/test_ooo_microarch.py)
- **Registry Name**: `ooo` (default configuration: `width=5`)
- **Author**: Moyang Wang (`moyangwang@gmail.com`)

---

## Configurable Superscalar Width (`width`)

`OooProc` is parameterized by `width` (`construct(s, default_reset_pc=0x00001000, width=5)`):

- **Valid Range**: `1 <= width <= 8` (validated in `construct()`, default `width=5`).
- **What Scales with `width`**:
  - Parallel RV64C decompressors (`width × RvcDecomp`) and decoders (`width × InstDecode`)
  - Fetch-to-Decode (`FetchQueue`) dispatch bandwidth (up to `width` instructions/cycle)
  - Parallel rename (`RenameTable`) and `ReorderBuffer` allocation ports (up to `width`/cycle)
  - Parallel integer ALU / Multiply-Divide execution pipes (`width × IntAluMulDiv`)
  - Common Data Bus (CDB) wakeup & bypass ports (`width + 4` channels in `IssueQueue`:
    `width` parallel ALU pipes (`alu_cdb`) + returning `dmem` speculative load response
    (`lsu_resp_cdb`) + 1-cycle Store-to-Load Forwarding (`lsu_fwd_cdb`) + Floating-Point
    Unit (`Fpu`) completion (`fpu_cdb`) + head misaligned-load wakeup)
  - In-order `ReorderBuffer` retirement width (up to `width` instructions committed/cycle)

Instantiate a custom width directly in Python (or via `create_core("ooo", width=4)`):

```python
from pymtl3_core.cores import OooProc

core_4wide = OooProc(width=4)   # 4-wide superscalar OOO
core_5wide = OooProc()          # Default 5-wide superscalar OOO
```

---

## Key Microarchitectural Features

- **High-Bandwidth Front-End (Instruction Fetch (`IF`) -> `F2D`)**:
  - **1 KiB Multi-Line Direct-Mapped Level-1 Instruction Cache (L1 I-Cache)**
    (`128 × 8 B` cache lines) capable of reading up to **4 consecutive 8-byte
    lines (32 bytes / cycle)** within a 4 KiB page boundary so a 5-wide fetch
    group (even mixing 16-bit compressed and 32-bit instructions) fills in a
    single cycle on I-Cache hits.
  - Hardware store-snoop invalidation keeps the L1 I-Cache coherent with
    committed stores; `FENCE.I` and `SFENCE.VMA` flush in 1 cycle.
  - **Branch Prediction Unit (BPU)**: 64-entry Branch Target Buffer (BTB),
    64-entry 2-bit GShare Branch History Table (BHT), and 8-entry Return
    Address Stack (RAS), stopping fetch groups cleanly at the first predicted
    taken branch.
- **`W`-Wide Decode, Register Renaming, and Circular ROB**:
  - **32-entry Integer Register Alias Table (RAT)** and **32-entry
    Floating-Point RAT (FRAT)** mapping architectural registers (`x1..x31`,
    `f0..f31`) onto live ROB tags for full Write-After-Read (WAR) and
    Write-After-Write (WAW) false-dependency elimination.
  - **32-entry Circular Reorder Buffer (ROB)** tracking speculative results,
    branch metadata, precise exception causes/values, and in-order retirement.
  - Serializing Control and Status Register (CSR), system (`ECALL`/`EBREAK`/
    `MRET`/`SRET`/`WFI`/`SFENCE.VMA`/`FENCE.I`), and RV64A atomic instructions
    wait until reaching the ROB head before modifying privileged or memory
    state, preserving exact RISC-V architectural semantics.
- **Out-of-Order Execution Engine**:
  - **16-Entry Age-Ordered Issue Queue (IQ)** selecting up to `width` ready
    integer/branch operations, 1 ready memory operation, and 1 ready
    floating-point operation per cycle, prioritizing oldest-first.
  - **`W` Parallel `IntAluMulDiv` Pipes** (5 pipes by default), **1 `Fpu`
    Pipe** (IEEE-754 binary32/64 with lazy `mstatus.FS` trapping and iterative
    `FDIV`/`FSQRT`), and **1 Out-of-Order Load/Store Unit (`OooLsuUnit`)**.
  - **`W + 3` Simultaneous CDB Wakeup**: Captures results directly into
    waiting IQ operand fields and ROB entries in the same cycle.
- **Out-of-Order Load/Store Unit with Store-to-Load Forwarding (STLF)**:
  - **8-Entry Store Queue (SQ)** holding translated physical store addresses
    and data until in-order commit.
  - **Speculative Dynamic Random-Access Memory (DRAM) Loads**: Loads targeting
    main DRAM (`>= 0x8000_0000`) execute out of order once their address and
    all older store addresses are known.
  - **1-Cycle Store-to-Load Forwarding (STLF)**: When an out-of-order load
    matches the address and size of the youngest older store in the SQ, data
    forwards directly in 1 cycle without touching `dmem`.
  - **Non-Speculative Memory-Mapped Input/Output (MMIO) Guard**: Loads
    targeting MMIO devices (`0x0001_1000`–`0x7FFF_FFFF`, such as NS16550A
    Universal Asynchronous Receiver-Transmitter (UART) or Platform-Level
    Interrupt Controller (PLIC) claim registers) automatically wait until
    reaching the ROB head to prevent speculative side effects.
  - Split **Instruction and Data Sv39 Translation Lookaside Buffers (TLBs)**
    (`itlb` + `dtlb`) sharing a 3-level hardware Sv39 Page Table Walker (PTW).
- **Eager Branch Misprediction Recovery & Precise Exceptions**:
  - Mispredicted branches resolved in the ALU pipes trigger an **eager
    partial squash** immediately (without waiting for ROB head), discarding
    only younger ROB/IQ/SQ entries and restoring both the Integer and
    Floating-Point RATs in **1 clock cycle** by replaying surviving older ROB
    entries.
  - Precise traps, page faults, and interrupts squash all younger speculative
    state at the ROB head and vector cleanly into Machine or Supervisor mode.

---

## Native Compilation Profile (`width = 5`)

| PyMTL3 Pass Group | Compiled RTL Blocks | Python Fallback Blocks | Signal Slots |
|---|---:|---:|---:|
| `CppCompiledPassGroup` (`sim_cpp`) | `22 / 22` (100%) | **0** | `3,367` (`1,904` flip-flop + `382` combinational 32-bit arena words, `2` rolled batches) |
| `RustCompiledPassGroup` (`sim_rust`) | `22 / 22` (100%) | **0** | `3,345` (`1,814,160` bytes Cranelift Just-In-Time (JIT) code, `1` rolled batch) |

Zero Python fallback compilation is also verified across `width = 1, 2, 4, 5, 8`
in `tests/test_ooo_microarch.py`.

---

## Dedicated Microarchitecture Verification

In addition to passing all **17 shared core-level tests** (interface contract,
privileged modes, Sv39 Memory Management Unit (MMU), atomics, interrupts,
6-backend bit-exact parity, and OpenSBI/Linux boot), `ooo` has a dedicated
microarchitecture test suite in
[tests/test_ooo_microarch.py](../../../tests/test_ooo_microarch.py):

1. `test_ooo_configurable_width_and_superscalar_ipc_scaling` — Verifies that
   `width = 1, 2, 4, 5, 8` (including non-8-byte-aligned loop entry) all
   compile with `python_blocks == 0`, produce bit-exact results, and scale IPC
   monotonically from scalar (`width=1`) to `> 2.0` IPC on the unit loop at
   default `width=5` (and `4.23` IPC on the full `ilp_alu` benchmark).
2. `test_ooo_register_renaming_war_waw_and_fdiv_overlap` — Verifies true
   integer and floating-point WAR/WAW register renaming (`RAT`/`FRAT`) and
   out-of-order ALU execution overlapping a 56-cycle iterative `FDIV.D`.
3. `test_ooo_store_to_load_forwarding_and_partial_overlap` — Verifies 1-cycle
   STLF (`SD -> LD/LW/LH/LB`, youngest older matching store wins) and
   partial-overlap memory disambiguation (`SD` + overlapping `SB` -> `LD`).
4. `test_ooo_mispred_rat_recovery_and_nonspeculative_mmio` — Verifies eager
   branch misprediction recovery restoring `RAT`/`FRAT` across alternating
   branches, squashing wrong-path speculative stores and NULL-dereference
   faults, and non-speculative MMIO load protection (ensuring UART receive FIFO
   data is never popped speculatively).

---

## Performance & Simulation Summary (`width = 5`)

| Metric | Measured Value | vs. `fsm` | vs. `in-order` |
|---|---:|---:|---:|
| Dhrystone (200 iterations; Dhrystone Million Instructions Per Second per Megahertz, DMIPS/MHz) | `68,471` cycles · `1.192` IPC · `1.662` DMIPS/MHz | **4.12×** | **1.83×** |
| CoreMark-Algorithm (20 iterations) | `154,221` cycles · `1.467` IPC · `129.684` Iter/MHz | **4.62×** | **1.85×** |
| Matrix Multiply (`matmul`, 24×24 int64) | `27,915` cycles · `1.947` IPC | **6.63×** | **2.40×** |
| Quicksort (`qsort`, 512 int64) | `30,778` cycles · `1.789` IPC | **5.21×** | **2.12×** |
| Double-Precision AXPY (`daxpy`, 512×8) | `15,400` cycles · `1.266` IPC | **5.32×** | **1.80×** |
| 5-Way Independent ALU (`ilp_alu`) | `8,032` cycles · **4.235 IPC** | **9.71×** | **4.24×** |
| **6-Workload Suite Overall** | `336,667` cycles · **1.589 IPC** | **5.05×** | **2.03×** |
| **Full Upstream Linux 7.3 Boot (`cpp_standalone`)** | `466,295,812` cycles · `288.699 s` wall clock (`1.62 Mcycles/s`) · Kernel timestamp `3.712 s` | **4.01× fewer cycles** | **1.59× fewer cycles** |
| Simulation Speed (`python` / `rust_compiled` / `cpp_compiled` / `cpp_standalone`; thousand/Million Instructions Per Second, `kIPS`/`MIPS`) | `0.41 kc/s` (`0.79 kIPS`) / `196.50 kc/s` (**275.75 kIPS**) / `204.80 kc/s` (**287.39 kIPS**) / `1.29 Mc/s` (`2.05 MIPS`) | Highest `rust_compiled` & `cpp_compiled` kIPS | — |

---

## Running Verification and Booting Linux on `ooo`

```bash
# Run dedicated OOO microarchitecture & width-scaling tests + all shared core tests
pytest -v tests/test_ooo_microarch.py
pytest -v --core ooo

# Boot unmodified upstream OpenSBI v1.9 + Linux 7.3.9 LTS + BusyBox on 5-wide OOO (~4.8 min)
python scripts/boot_linux.py \
  --core ooo \
  --backend cpp_standalone \
  --dram-mb 128 \
  --max-cycles 700000000 \
  --bootargs "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init lpj=10000 pymtl_autotest"

# Run bare-metal performance and 6-backend simulation speed benchmarks for ooo
python scripts/run_benchmarks.py --cores ooo
```

---

## Line Trace Example (ECE 4750 IO2L Superscalar)

`OooProc.line_trace()` uses a fixed-width, label-free ECE 4750 IO2L layout
(`[F|D (dispatch)|X: ALU (W-wide)|M|F|ROB (head->tail)|C (commit)]`), where
the 16-slot ROB strip shows `.` for pending in-flight instructions and `*`
for instructions completed out-of-order (`#` = stall/busy, `~` = squash):

```text
cyc  mngr2proc        > [F       |D (dispatch)            |X: ALU (5-wide)        |M   |F   |ROB (head->tail)|C (commit)              ] > proc2mngr
---- ----------------   ----------------------------------------------------------------------------------------------------------------   ----------------
 57: .                > [~       |~                       |bne                     |    |    |.               |                        ] >                 
 58: .                > [00000210|                        |                        |    |    |*               |bne                     ] >                 
 59: .                > [00000224|ld   add  addi addi mul |                        |    |    |                |                        ] >                 
 60: .                > [00000238|add  add  addi bne      |addi addi               |ld  |    |.....           |                        ] >                 
 61: .                > [#       |#                       |mul  addi               |#   |    |..**.....       |                        ] >                 
 62: .                > [#       |#                       |add  bne                |#   |    |..***..*.       |                        ] >                 
 63: .                > [#       |#                       |                        |#   |    |..****.**       |                        ] >                 
 ...                                 (6 younger ops complete OOO behind the 6-cycle load)
 66: .                > [#       |#                       |                        |ld* |    |..****.**       |                        ] >                 
 67: .                > [#       |#                       |add                     |    |    |*.****.**       |ld                      ] >                 
 68: .                > [#       |#                       |add                     |    |    |*****.**        |add  addi addi mul  add ] >                 
 69: .                > [#       |#                       |                        |    |    |***             |add  addi bne           ] >                 
 70: .                > [00000238|csrw                    |                        |    |    |                |csrw                    ] > 00000000000000c3
```

Key OOO events visible directly in the trace:
- **c57:** Branch misprediction squash (`~` in `F`/`D`).
- **c59–c60:** 5-wide superscalar dispatch from the multi-line L1 I-Cache.
- **c60–c66:** Independent ALU ops (`addi`, `addi`, `mul`, `addi`, `add`, `bne`)
  overtake the 6-cycle `ld` out-of-order (`.....` → `..**.....` → `..****.**`).
- **c67–c69:** Once `ld*` returns, `add` wakes up and **5 instructions retire in
  a single cycle** (`c68`: `add addi addi mul add`).

See the [Line Tracing Guide](../../../docs/line_tracing.md) for the full
side-by-side comparison across all three cores and an iterative `fdiv.d`
overlap + eager partial squash trace.

---

## Further Reading

- [Top-Level Project README](../../../README.md)
- [Line Tracing Guide](../../../docs/line_tracing.md)
- [Architecture Specification](../../../docs/architecture.md)
- [Benchmark Report](../../../docs/benchmarks.md)
- [Verification Report](../../../docs/verification.md)
- [User Guide & Core Plug-In Instructions](../../../docs/user_guide.md)
