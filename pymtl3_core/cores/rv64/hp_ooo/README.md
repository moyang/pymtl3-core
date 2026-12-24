# `hp_ooo` Core — 10-Wide Super-Core Out-of-Order RV64GCV Processor (`HpOooProc`)

The `hp_ooo` core (`HpOooProc`) is a **10-wide superscalar out-of-order (OOO)**
RISC-V 64-bit General-Purpose, Compressed, and Vector (**RV64GCV**, implementing
`RV64IMAFDC + Zicsr + Zifencei + Zve64d` with 512-bit vector registers)
processor written in **100% pure PyMTL3 Register-Transfer Level (RTL)** with
**zero Python fallback blocks** (`python_blocks == 0` under both C++17 and
Rust/Cranelift Just-In-Time (JIT) backends) and **zero combinational Strongly
Connected Components (SCCs)**.

Engineered as a super-core class pluggable microarchitecture targeting the width,
window depth, branch prediction sophistication, and 512-bit Single Instruction,
Multiple Data (SIMD) throughput of contemporary flagship server and mobile
super-cores—such as the **Apple M6 Super Core** and **ARM Neoverse V4 /
Cortex-X925**—`HpOooProc` plugs cleanly into the shared 20-port `val`/`rdy`
System-on-Chip (SoC) socket, passes the entire shared verification suite, and
boots unmodified **OpenSBI v1.9 + Alpine Linux 7.3.9 Long-Term Support (LTS)**
through Sv39 kernel boot (`Built 1 zonelists`, with full BusyBox 1.38.0
userspace boot opt-in via `RUN_FULL_LINUX_BOOT=1`) in pure RTL.

![HpOooProc 10-Wide Out-of-Order RV64GCV Super-Core Microarchitecture](../../../../docs/figures/hp_ooo_arch.png)

- **Top-Level Composition**: [HpOooProc.py](HpOooProc.py) (structurally
  composes 15 dedicated RTL submodule files—16 Python modules including
  `HpOooProc.py`—under `pymtl3_core/cores/rv64/hp_ooo/`, including an Apple
  M6-class **192 KiB 6-way Level-1 Instruction Cache (L1I), 128 KiB 8-way
  Level-1 Data Cache (L1D), and 1.5 MiB 12-way Private Unified Level-2 (L2)**
  cache hierarchy, alongside shared functional units in `pymtl3_core/units/`)
- **Co-Located Processor Tests**: [test/HpOooProc_test.py](test/HpOooProc_test.py)
- **Dedicated Microarchitecture & RISC-V Vector 1.0 (RVV 1.0) Suite**:
  [tests/test_hp_ooo_microarch.py](../../../../tests/test_hp_ooo_microarch.py)
- **Super-Core & Vector Benchmark Suite**:
  [benchmarks/supercore_bench.c](../../../../benchmarks/supercore_bench.c) &
  [scripts/run_supercore_benchmarks.py](../../../../scripts/run_supercore_benchmarks.py)
- **Registry Name**: `hp_ooo` (configurable width `4 <= width <= 12`, default
  `width = 10`, `rob_size = 512`, `VLEN = 512`)
- **Author**: Moyang Wang (`moyangwang@gmail.com`)

---

## 1. Flagship Super-Core Architectural Comparison

To guide every structural sizing decision in `HpOooProc`, the table below
compares its hardware structures directly against the repo's earlier 5-wide
`OooProc` and two industry flagship super-cores (**Apple M6 Super Core** and
**ARM Neoverse V4 / Cortex-X925**):

| Microarchitectural Feature | `OooProc` (`ooo`, Baseline OOO) | ARM Neoverse V4 / Cortex-X925 Class | Apple M6 Super Core Class | **`HpOooProc` (`hp_ooo`, This Design)** |
|---|---|---|---|---|
| **Instruction Set Architecture (ISA)** | RV64GC (Scalar + IEEE-754 FD) | ARMv9.2-A + Scalable Vector Extension 2 (SVE2) | ARMv9 + Advanced SIMD / Apple Matrix Coprocessor (AMX) | **RV64GCV (`RV64IMAFDC + Zicsr + Zifencei + RVV 1.0 Zve64d`)** |
| **Fetch / Decode / Rename / Commit Width** | `5`-wide (configurable `1..8`) | `10`-wide | `10`-wide | **`10`-wide** (configurable `4..12`) |
| **Instruction Fetch & L1 I-Cache** | `32 B/cycle` (1 KiB L1 I-Cache) | `64 B/cycle` (64 KiB 4-way L1I) | `64 B/cycle` (192 KiB L1I) | **`64 B/cycle` (`192 KiB` 6-way set-associative `HpL1ICache`, 512 sets × 6 ways × 64 B, 8R)** |
| **Branch Prediction** | 64-entry Branch Target Buffer (BTB) + 64-entry GShare + 8-entry Return Address Stack (RAS) | Tagged Geometric History Length (TAGE) + Loop + Indirect + RAS | Multi-level TAGE + Loop + Indirect + RAS | **4-Table Geometric TAGE (`24b` Global History Register (GHR)) + 16-Entry Loop Predictor + 128-Entry 2-Way BTB + 32-Entry Indirect BTB + 16-Entry Checkpointed RAS** |
| **Reorder Buffer (ROB) Window** | `32` entries | `~410–680` entries | `~630–700` entries | **`512` entries** (O(1) reset/squash circular ring) |
| **Branch Recovery Mechanism** | 1-cycle ROB replay (`O(32)`) | Checkpoint Register Alias Table (RAT) | Checkpoint RAT | **16-Slot Hardware Branch Checkpoint Table (`O(32)` 1-cycle exact recovery across 512-entry ROB)** |
| **Distributed Issue Scheduler** | Unified `16`-entry Issue Queue (IQ) | `~110` distributed entries | Distributed per-cluster queues | **`112` distributed entries** (`4 × 16` banked `IntIQ` + `32` `MemIQ` + `16` `FpIQ`) |
| **Peak Scalar Issue Width** | `7`-wide (`5` Arithmetic Logic Unit (ALU) + `1` Mem + `1` Floating-Point Unit (FPU)) | `10–12`-wide | `12+`-wide | **`12`-wide** (`8` Int ALU/MulDiv + `2` Load/Store Address Generation Units (AGUs) + `2` IEEE-754 FPUs) |
| **L1 Data Cache & Load / Store Subsystem** | 1 load/cycle, 8-entry Store Queue (SQ), no L1D | 64 KiB 4-way L1D + deep SQ/Load Queue (LQ) | 128 KiB L1D + deep SQ/LQ | **`128 KiB` 8-way 2-read-port `HpL1DCache` (`256` sets × `8` ways × `64 B`, `2` parallel 1-cycle loads/cycle) + `32`-entry 2-port `HpStoreQueue` (dual 1-cycle Store-to-Load Forwarding (STLF)) + dual `Sv39Tlb`** |
| **Private L2 Cache** | None | `2–3 MiB` private unified L2 | `1.5 MiB+` per-core effective / cluster L2 | **`1.5 MiB` 12-way Private Unified `HpL2Cache` (`2048` sets × `12` ways × `64 B`, 1-cycle hit, coherent write-through, Memory-Mapped Input/Output (MMIO) / Atomic Memory Operation (AMO) bypass)** |
| **Vector / SIMD Engine** | None | `4 × 128b` = `512`-bit aggregate SVE2 | `4 × 128b` = `512`-bit aggregate SIMD / AMX | **512-bit RVV 1.0 (`VLEN = 512`, `ELEN = 64`, `32 × 512b` Vector Register File (VRF), `8 ×` parallel IEEE-754 `Fpu` lanes = `16` FP64 Floating-Point Operations (FLOPs)/cycle)** |
| **Common Data Bus (CDB) Wakeup** | `8` CDB channels (`W + 3`) | Wide clustered wakeup | Wide clustered wakeup | **`14` CDB wakeup channels** (`8` ALU + `2` Fast L1D/STLF + `1` Slow Load + `2` FPU + `1` Head Split) |

---

## 2. Pipeline Architecture & Module-by-Module Deep Dive

`HpOooProc` is decomposed into **15 cleanly separated, single-responsibility
PyMTL3 RTL submodule files** (10 core-specific pipeline/queue modules plus
top-level `HpOooProc.py` under `pymtl3_core/cores/rv64/hp_ooo/`, composing 5
promoted reusable standalone IP blocks in `pymtl3_core/structures/` and
`pymtl3_core/units/` — re-exported from `hp_ooo` for convenience — alongside
the shared `pymtl3_core/units/` subunits), maintaining a strictly acyclic
combinational Directed Acyclic Graph (DAG) across every submodule boundary so
PyMTL3 schedules `0` Strongly Connected Components (SCCs) and compiles every
single RTL block natively with zero Python fallback.

```text
pymtl3_core/cores/rv64/hp_ooo/
├── HpOooProc.py         # Top-level 20-port pluggable component, Private L2 wiring, & ECE 4750 line trace
├── HpFetchQueue.py      # 16-entry decoupled Fetch-to-Decode FIFO (width=10, branch metadata)
├── HpFetchFrontend.py   # Composes HpL1ICache + TageBranchPred + Sv39 iTLB + FetchQueue + 64B extractor
├── HpRenameTable.py     # Speculative Int/FP RAT + 16-slot Branch Checkpoint Table (1-cycle O(32) restore)
├── HpDecodeRename.py    # 10-wide RVC/InstDecode/VecDecode + intra-bundle RAW + 30R ROB + 13-CDB bypass
├── HpReorderBuffer.py   # 512-entry O(1)-reset/squash circular ROB + 30 tag-indexed read ports + 14 WB
├── HpIssueCluster.py    # 112-entry distributed scheduler: 4×16 IntIQ (8-iss) + 32 MemIQ (2-iss) + 16 FpIQ (2-iss)
├── HpExecCluster.py     # 8× IntAluMulDiv + oldest-mispredict arbiter + 2× independent IEEE-754 FPU pipes
├── HpStoreQueue.py      # 32-entry circular Store Queue with 2 AGU fill ports + 2 parallel 1-cycle STLF ports
├── HpLsuUnit.py         # Dual-port OOO LSU: 2× Sv39 dTLB + HpL1DCache + SQ + shared Sv39 PTW + AmoAlu + Vec bridge
├── HpCommitUnit.py      # 10-wide commit + CsrFile(has_vector=True) + VecUnit + Int/FP ARF + mngr2proc/proc2mngr
├── test/
│   └── HpOooProc_test.py # Co-located Batten BaseProcTests suite
└── README.md            # This technical manual

Promoted Reusable Standalone IP (shared across cores, re-exported in hp_ooo):
├── pymtl3_core/structures/TageBranchPred.py # 4-table TAGE + 16-entry Loop + 128-entry 2W BTB + 32-iBTB + 16-RAS
├── pymtl3_core/structures/HpL1ICache.py     # 192 KiB (512×6W×64 B), 8-read-port (64 B/cycle) store-snooped L1I
├── pymtl3_core/structures/HpL1DCache.py     # 128 KiB (256×8W×64 B), 2-read-port write-through DRAM L1D
├── pymtl3_core/structures/HpL2Cache.py      # 1.5 MiB (2048×12W×64 B) Private Unified L2 (1-cycle hit, MMIO bypass)
└── pymtl3_core/units/VecUnit.py             # VecDecode + 512-bit RVV 1.0 (Zve64d) engine (32×512b VRF, 8× FPU)
```

### 2.1 Stage 1 — High-Bandwidth Fetch Front-End (`HpFetchFrontend`, `HpL1ICache`, `TageBranchPred`, `HpFetchQueue`)

A 10-wide backend starves immediately unless the front-end supplies mixed
16-bit compressed (RV64C) and 32-bit instructions across branches at high
bandwidth:

1. **192 KiB, 6-Way Set-Associative, 8-Read-Port L1 Instruction Cache (`HpL1ICache.py`)**:
   - Sized directly to Apple M6 Super Core L1I capacity: **`512` sets × `6` ways
     × `64`-byte cache lines = `196,608` bytes (`192 KiB`)**, organized as
     sub-blocked 64-byte lines with per-line `Bits8` word-valid masks (`wmask`)
     so each 8-byte refill from L2 populates its exact sub-word immediately
     without forcing an 8-beat blocking burst.
   - Performs 2-line 6-way parallel tag comparison to read up to **8 consecutive
     8-byte words (64 bytes/cycle)** across a 64-byte line boundary (within a
     4 KiB virtual page) in a single cycle.
   - Packs all `3,072` line-valid bits into `48 × Bits64` bitmask banks so
     reset, `FENCE.I`, and `SFENCE.VMA` flush all 192 KiB in **`O(48)` scalar
     writes** (well under Cranelift JIT's loop-unroll threshold) with an `O(1)`
     global round-robin victim pointer (`rr_ctr`).
   - Snoops every committed scalar store, atomic write, and vector store from
     `HpLsuUnit` (`ic_snoop_en` / `ic_snoop_paddr`) across all 6 ways in 1 cycle
     for automatic self-modifying code coherence.
   - Handles **page-straddling 32-bit RV64C instructions** starting at virtual
     page offset `0xFFE` by independently translating `PC + 2` through `Sv39Tlb`
     and raising an exact Instruction Page Fault (`epc = PC`, `tval = PC + 2`)
     if the upper half-word faults.

2. **4-Table Geometric TAGE + Loop + Indirect Branch Predictor (`TageBranchPred.py`)**:
   - **Tagged Geometric History Length (TAGE)** conditional branch predictor:
     - Base bimodal table `T0` (`128 × 2`-bit saturating counters) plus three
       tagged geometric history tables `T1`, `T2`, `T3` (`64` entries each,
       `8`-bit partial tags, `3`-bit signed counters, `2`-bit usefulness `u`)
       indexed by folded slices of a **24-bit Global History Register (GHR)**
       (`H = 4, 12, 24` bits).
     - Longest-matching tagged provider supplies the prediction; alternative
       provider is tracked to train usefulness (`u`) and allocate on mispredicts.
   - **16-Entry Hardware Loop Predictor**:
     - Detects constant-trip-count backward loops (`past_iter`, `cur_iter`,
       `conf` confidence counter) and overrides TAGE with exact loop-exit
       prediction once `conf >= 3`, eliminating the classic 1-mispredict-per-loop
       penalty on tight inner loops (`dhrystone`, `matmul`, `prime_sieve`).
   - **128-Entry 2-Way Set-Associative Branch Target Buffer (BTB)**:
     - Stores `pc_tag`, target address, 2-bit instruction type (`BTB_COND`,
       `BTB_JMP`, `BTB_CALL`, `BTB_RET`), and 1-bit Least Recently Used (LRU)
       replacement per set (`64 sets × 2 ways`).
   - **32-Entry History-Indexed Indirect BTB (`iBTB`)**:
     - Indexed by `PC[5:1] ^ GHR[4:0]` (for 2-byte aligned RV64C Program
       Counters) to accurately predict polymorphic `JALR` switch tables and
       virtual function calls.
   - **16-Entry Checkpointed Return Address Stack (RAS)**:
     - Speculatively pushes return addresses on `CALL` (`JAL`/`JALR` with
       `rd ∈ {x1, x5}`) and pops on `RET` (`JALR` with `rs1 ∈ {x1, x5}`),
       carrying the 4-bit RAS stack pointer (`ras_sp`) and 24-bit `ghr` through
       the pipeline so branch mispredictions restore both `GHR` and `RAS`
       immediately.
   - Evaluates up to **10 sequential instructions in a single cycle**, chaining
     speculative GHR updates across predicted not-taken branches and cleanly
     terminating the fetch group at the first predicted taken branch.

3. **16-Entry Decoupled Fetch Queue (`HpFetchQueue.py`)**:
   - Buffers up to `16` decoded-parcel fetch entries (each carrying `pc`,
     `raw` 32-bit parcel, `pred_taken`, `pred_target`, `pred_ghr`, `pred_ras_sp`,
     `pred_tage_meta`, and fetch exception info), decoupling L1I misses from
     10-wide decode/rename stalls.

### 2.2 Stage 2 — 10-Wide Decode, Rename, and 16-Slot Branch Checkpoint Recovery (`HpDecodeRename`, `HpRenameTable`)

1. **10-Wide Parallel Decode (`HpDecodeRename.py`)**:
   - Instantiates `10 × RvcDecomp`, `10 × InstDecode`, and `10 × VecDecode` in
     parallel, expanding 16-bit compressed instructions and classifying each
     operation into `FU_ALU`, `FU_MEM`, `FU_FPU`, or serialized
     (`CSR`/`SYSTEM`/`AMO`/`VEC`).
   - Performs **intra-bundle Read-After-Write (RAW) forwarding** across all 10
     lanes (`j < k`) so a producer in lane `j` and consumer in lane `k` within
     the same clock cycle rename seamlessly to the exact newly allocated ROB tag.
   - Reads architectural register values (`20R` integer + `30R` floating-point
     ports), probes **30 tag-indexed ROB read ports** (`3 × width`) for
     completed-but-uncommitted values, and snoops **13 live CDB bypass channels**
     simultaneously so instructions enter their issue queues ready in zero extra
     cycles.
   - Assigns integer operations to the 4 integer issue queue banks in rotating
     round-robin order (`rr_bank_r`) for balanced utilization across all 8 ALU
     pipes.

2. **16-Slot Hardware Branch Checkpoint Table (`HpRenameTable.py`)**:
   - On a 32-entry ROB (`OooProc`), restoring the Register Alias Table (RAT) by
     replaying all surviving ROB entries takes 32 iterations. On a **512-entry
     ROB**, a 512-iteration combinational replay loop is completely infeasible
     in both hardware timing and simulation speed!
   - Instead, `HpRenameTable` implements a **16-slot hardware Branch Checkpoint
     Table** (modeled directly on modern super-cores):
     - Every cycle in which a dispatch bundle contains a branch/jump, the core
       captures a full snapshot of the Integer RAT (`32 × (1b valid + 9b ROB
       tag)`) and Floating-Point RAT (`32 × (1b valid + 9b ROB tag)`) into a
       checkpoint slot tagged with that branch's `rob_tag` (and if a bundle has
       multiple branches, snapshots the state immediately after the branch).
     - On a branch misprediction (`br_mispred_rob`), `HpRenameTable` looks up
       the matching checkpoint slot in **1 cycle** (`O(16)` Content-Addressable
       Memory (CAM) lookup) and immediately restores both `rat` and `frat` in
       **`O(32)` operations**, invalidating all younger checkpoints
       (`age > br_mispred_age`) via unsigned modular age comparison.
     - If all 16 checkpoints are temporarily occupied by deeper speculative
       branches, dispatch cleanly stalls until a checkpoint frees on branch
       commit, guaranteeing exact recovery without ever dropping a checkpoint.
     - On a precise trap or `FENCE.I`/`SFENCE.VMA` full flush, all valid bits
       clear in 1 cycle (`O(32)`).

### 2.3 Stage 3 — 512-Entry O(1)-Squash Reorder Buffer & 112-Entry Distributed Scheduler (`HpReorderBuffer`, `HpIssueCluster`)

1. **512-Entry Circular Reorder Buffer (`HpReorderBuffer.py`)**:
   - Indexed by 9-bit circular tags (`RobTagT = Bits9`, `RobCntT = Bits10`).
   - **Zero 512-Iteration Loops**: Neither reset, full flush, nor branch squash
     ever iterates over the 512 storage entries! Occupancy is defined purely by
     `head`, `tail`, and `cnt` (`O(1)` reset: `head <<= 0; tail <<= 0; cnt <<= 0`;
     `O(1)` branch squash: `tail <<= br_rob + 1; cnt <<= (br_rob - head) + 1`).
     Every dispatch overwrites its slot cleanly, and every lookup checks live
     membership via `zext(tag - head, 10) < cnt`.
   - Exports a **10-wide head commit window** (`head[0..9]`), serves **30
     tag-indexed operand read ports**, and accepts **14 concurrent writebacks**
     every cycle (`8` ALU + `2` Fast L1D/STLF + `1` Slow `dmem` Load + `2` FPU
     + `1` Head Split/AMO).

2. **112-Entry Distributed Issue Scheduler (`HpIssueCluster.py`)**:
   - Replaces a single monolithic CAM with three specialized, banked issue
     clusters totaling **112 entries** and **12-wide peak scalar issue**:
     - **`4 × 16`-Entry Banked Integer Issue Queues (`HpIntIqBank`, 64 entries
       total)**: Each 16-entry bank wakes up all 16 entries against all **14
       CDB channels** and selects up to **2 oldest ready integer/branch
       operations per cycle** (oldest-first priority via modular ROB age),
       delivering **8 integer issues/cycle** (`4 banks × 2 issue`).
     - **`32`-Entry Memory Issue Queue (`HpMemIq`)**: Tracks ready loads and
       stores, checks Store Queue ordering dependencies (stores enter in order;
       loads check `sq_has_unr_st` / `sq_oldest_unr_st_age`), and issues up to
       **2 memory operations/cycle** to the dual-port LSU.
     - **`16`-Entry Floating-Point Issue Queue (`HpFpIq`)**: Wakes up against
       all 14 CDB channels and issues up to **2 ready IEEE-754 floating-point
       operations/cycle** to the two parallel `Fpu` pipes.

### 2.4 Stage 4 — 12-Wide Scalar Execution & Dual-Port OOO Memory Subsystem (`HpExecCluster`, `HpLsuUnit`, `HpL1DCache`, `HpStoreQueue`)

1. **8-Pipe Integer + 2-Pipe Floating-Point Execution Cluster (`HpExecCluster.py`)**:
   - Instantiates **`8 × IntAluMulDiv`** pipes supporting single-cycle 64-bit
     ALU, shifts, 64×64 multiplication (`MUL`/`MULH*`), and exact RISC-V
     division/remainder (`DIV*`/`REM*`), plus branch/jump target evaluation.
   - An **8-lane oldest-mispredict arbiter** compares the modular ROB ages of
     all resolving branches across all 8 ALU pipes in the same cycle and selects
     the **oldest** mispredicted branch for immediate 1-cycle eager partial
     squash and checkpoint restoration.
   - Instantiates **`2 × Fpu`** independent IEEE-754 binary32/binary64 pipes
     (each supporting `FADD`, `FSUB`, `FMUL`, `FMADD*`, `FSGNJ*`, `FMIN/MAX`,
     `FCVT*`, `FCMP`, `FCLASS`, and iterative restoring `FDIV`/`FSQRT`),
     doubling scalar FP throughput and hiding iterative divide/sqrt latency on
     one pipe while the second pipe continues retiring FP arithmetic.

2. **Dual-Port Out-of-Order Load/Store Unit (`HpLsuUnit.py`, `HpL1DCache.py`, `HpStoreQueue.py`)**:
   - **2 Parallel Address Generation Units (AGUs)** + **`2 × Sv39Tlb`** data
     TLBs + **`2 × Sv39PermCheck`** permission checkers translate two memory
     operations simultaneously every cycle.
   - **128 KiB, 8-Way Set-Associative, 2-Read-Port L1 Data Cache (`HpL1DCache.py`)**:
     - Sized to Apple M6 Super Core L1D capacity: **`256` sets × `8` ways ×
       `64`-byte cache lines = `131,072` bytes (`128 KiB`)** with sub-blocked
       `Bits8` word-valid masks and **2 independent 8-way combinational read
       ports** (`rd_paddr[0..1]`), supplying **2 parallel 64-bit loads
       (16 bytes/cycle)** with **1-cycle L1D hit latency** directly onto the
       `fast_ld_cdb[0..1]` wakeup buses!
     - Eliminates capacity and conflict misses across dense floating-point
       and matrix working sets (lifting `fp64_daxpy` scalar throughput to
       **`2.33` IPC**, `coremark` to **`2.48` IPC**, and `matmul` to **`3.51` IPC**).
     - Performs coherent 8-way write-through updates on every committed scalar
       store, AMO write, split store, and vector store (with exact byte-enable
       masking for 1/2/4/8-byte stores, 8-byte write-allocate, and bus-error
       line invalidation on `dmem_resp_err`), plus `O(32)` 1-cycle reset/flush
       via `32 × Bits64` valid banks.
   - **1.5 MiB, 12-Way Set-Associative Private Unified L2 Cache (`HpL2Cache.py`)**:
     - Bridges both `HpFetchFrontend` (`fe_imem_*`) and `HpLsuUnit`
       (`lsu_dmem_*`) to the external 20-port `imem`/`dmem` SoC socket:
       **`2,048` sets × `12` ways × `64`-byte cache lines = `1,572,864` bytes
       (`1.5 MiB`)** with sub-blocked `Bits8` word-valid masks and unified
       instruction/data storage.
     - Serves cacheable DRAM (`paddr >= 0x8000_0000`) instruction and data
       misses from L1I/L1D with a **1-cycle registered hit response**, performs
       coherent byte-masked write-through updates on committed DRAM stores
       (with `ext_dmem_resp_err` invalidation), and transparently bypasses
       uncacheable MMIO (`< 0x8000_0000`), Sv39 PTW reads, and RV64A
       `LR`/`SC`/`AMO` transactions straight to `ext_dmem`.
     - Uses a 4-way unrolled `96`-iteration flush loop (`384 × Bits64` valid
       banks cleared in 1 cycle on `reset` or `SFENCE.VMA`) to stay within
       Cranelift JIT's loop-unroll cap while guaranteeing `0` Python fallback
       blocks across all backends.
   - **32-Entry Dual-Port Store Queue (`HpStoreQueue.py`)**:
     - Accepts up to **2 store AGU address/data completions per cycle** and
       performs **2 parallel out-of-order load disambiguation checks per cycle**.
     - **1-Cycle Dual Store-to-Load Forwarding (STLF)**: When either speculative
       load matches the physical address and width of the youngest older
       committed-pending store in the 32-entry SQ, data forwards in **1 cycle**
       without touching L1D or `dmem`. Partial overlaps stall cleanly until the
       overlapping store drains.
   - **Non-Speculative Memory-Mapped Input/Output (MMIO) Guard**:
     - Any load whose translated physical address falls in the MMIO range
       (`< 0x8000_0000`, e.g., NS16550A UART RX FIFO or PLIC claim register)
       never issues speculatively; it waits until reaching the ROB head before
       accessing `dmem`.
   - **Shared Hardware Sv39 Page Table Walker (`Sv39Ptw`) + Head Split/AMO
     Engine**:
     - Arbitrates TLB misses across `itlb`, `dtlb[0..1]`, misaligned byte-split
       accesses, `LR`/`SC`/`AMO` (`AmoAlu`), and `VecUnit` vector memory
       accesses cleanly over the single 64-bit `dmem` port.

### 2.5 Stage 5 — 10-Wide Precise Commit & 512-Bit RVV 1.0 Vector Engine (`HpCommitUnit`, `VecUnit`)

1. **10-Wide In-Order Commit (`HpCommitUnit.py`)**:
   - Retires up to **10 completed instructions per cycle** from `ROB[head..head+9]`,
     writing up to `10` Integer Architectural Register File (`IntRegFile`) and
     `10` Floating-Point Architectural Register File (`FpRegFile`) ports,
     accumulating IEEE-754 `fcsr.fflags` precisely in program order, training
     `TageBranchPred`, and committing up to 1 store/cycle to `dmem` while
     retiring adjacent ALU/FP/load instructions in the same bundle.
   - Hosts `CsrFile(has_vector=True, vlen_bytes=64)` exposing all Machine,
     Supervisor, User, and RVV 1.0 CSRs (`vstart`, `vxsat`, `vxrm`, `vcsr`,
     `vl`, `vtype`, `vlenb = 64`, `mstatus.VS`, `misa` bit `V = 21`).
   - Supports the Cornell ECE 4750 manager streams (`mngr2proc`, `proc2mngr`,
     `stats_en`) identically to `FsmProc`, `InOrderProc`, and `OooProc`.

2. **512-Bit RISC-V Vector 1.0 Engine (`VecUnit.py`, `Zve64d`, `VLEN = 512`, `ELEN = 64`)**:
   - **Architectural Vector Register File (VRF)**: `32` architectural vector
     registers × `512` bits (`32 × 8 × 64`-bit lanes = `2 KiB`), supporting
     element widths `SEW ∈ {8, 16, 32, 64}` and register grouping
     `LMUL ∈ {1/8, 1/4, 1/2, 1, 2, 4, 8}`.
   - **8 Parallel IEEE-754 Floating-Point SIMD Lanes (`8 × Fpu`)**:
     - Executes **8 double-precision (`FP64`) FMAs simultaneously** (`16 FP64
       FLOPs/cycle` peak per 512-bit register) and `16` single-precision
       (`FP32`) operations in two 8-lane halves, accumulating exact IEEE-754
       exception flags (`NV`/`DZ`/`OF`/`UF`/`NX`) into `fcsr.fflags`.
   - **8-Lane 64-Bit Integer SIMD & Masking Engine**:
     - Executes 8×64b, 16×32b, 32×16b, or 64×8b integer operations in **1 cycle
       per vector register**, with full `v0.t` element-level predication
       (`vm = 0` masked vs. `vm = 1` unmasked) and tail-element preservation.
   - **Supported RVV 1.0 Instruction Catalog**:
     - *Configuration*: `vsetvli`, `vsetivli`, `vsetvl` (1-cycle execution,
       exact `VLMAX` and `vill` handling).
     - *Vector Memory (with Sv39 Virtual Memory & Precise `vstart` Traps)*:
       Unit-stride (`vle8/16/32/64.v`, `vse8/16/32/64.v`) streaming 8-byte
       aligned bursts through `HpLsuUnit`'s `Sv39Tlb`/`HpL1DCache`/`Sv39Ptw`,
       and strided (`vlse8/16/32/64.v`, `vsse8/16/32/64.v`). Any Sv39 page
       fault sets `vstart` to the exact faulting element index and delivers a
       precise Load/Store Page Fault trap.
     - *Integer Arithmetic & Bitwise (`OPIVV`/`OPIVX`/`OPIVI`/`OPMVV`/`OPMVX`)*:
       `vadd`, `vsub`, `vrsub`, `vand`, `vor`, `vxor`, `vsll`, `vsrl`, `vsra`,
       `vmin`, `vminu`, `vmax`, `vmaxu`, `vmul`, `vmulh`, `vmacc`, `vnmsac`,
       `vmadd`, `vnmsub`, `vmv.v.v/x/i`, `vmv.x.s`, `vmv.s.x`, `vid.v`.
     - *Integer Compares & Mask Generation*: `vmseq`, `vmsne`, `vmsltu`,
       `vmslt`, `vmsleu`, `vmsle`, `vmsgtu`, `vmsgt`.
     - *Floating-Point SIMD (`OPFVV`/`OPFVF`, `SEW=32/64`)*: `vfadd`, `vfsub`,
       `vfrsub`, `vfmul`, `vfdiv`, `vfrdiv`, `vfsqrt.v`, `vfmin`, `vfmax`,
       `vfsgnj`, `vfsgnjn`, `vfsgnjx`, `vfmacc`, `vfnmacc`, `vfmsac`, `vfnmsac`,
       `vfmadd`, `vfnmadd`, `vfmsub`, `vfnmsub`, `vfmv.v.f`, `vfmv.f.s`,
       `vfmv.s.f`.
     - *Reductions*: `vredsum`, `vredand`, `vredor`, `vredxor`, `vredminu`,
       `vredmin`, `vredmaxu`, `vredmax`, `vfredusum`, `vfredosum`.
   - **Lazy Vector Context Tracking (`mstatus.VS`)**:
     - Attempting any RVV instruction or vector CSR access while
       `mstatus.VS == 0` raises an exact Illegal Instruction exception (cause 2);
       any vector register or configuration write promotes `mstatus.VS` to
       `3` (Dirty) and sets `mstatus.SD`.

---

## 3. Native Compilation Profile & SystemVerilog Synthesis Check

Every single `@update` and `@update_ff` block in `HpOooProc` compiles natively
with **zero Python fallback blocks** and **zero combinational SCCs**, and
translates cleanly to SystemVerilog passing `verilator --lint-only`:

| Verification Check | Result | Details |
|---|---|---|
| **`CppCompiledPassGroup` (`sim_cpp`)** | **272 / 272 native (`0` fallback)** | `323,283` signal slots (1.82 MiB RTL SRAMs), `0` combinational SCCs |
| **`RustCompiledPassGroup` (`sim_rust`)** | **272 / 272 native (`0` fallback)** | `322,777` signal slots, Cranelift JIT |
| **`VerilogTranslationPass` + `verilator --lint-only`** | **PASS (`rc = 0`, 12 / 12 targets)** | `HpOooProc` + 11 standalone-linted submodules (`HpL1ICache`, `HpL1DCache`, `HpL2Cache`, `TageBranchPred`, `VecDecode`, `VecUnit`, `HpFetchQueue`, `HpRenameTable`, `HpReorderBuffer`, `HpStoreQueue`, `HpIssueCluster`; plus 5 pipeline stage wrappers translated & linted inside `HpOooProc`) |
| **Pluggable 20-Port Contract (`validate_core_interface`)** | **PASS** | Drop-in compatible with `fsm`, `in-order`, and `ooo` |

---

## 4. Verification Summary

`HpOooProc` passes every shared core verification suite **plus** a dedicated
super-core microarchitecture, cache hierarchy, and 512-bit RVV 1.0 test suite
([tests/test_hp_ooo_microarch.py](../../../../tests/test_hp_ooo_microarch.py)):

1. **Co-Located Batten `BaseProcTests` (`HpOooProc_test.py`)**: 52 tests
   covering CSR, RV64I, RV64M, RV64A, RV64FD (`fcsr.fflags` & wrong-path
   isolation), RV64C, Privileged/Sv39 MMU, random memory delays, standalone
   C++17 cycle parity (using a compact-cache subclass for fast CI execution),
   and full-capacity 1.82 MiB zero-fallback compilation.
2. **Privileged & Sv39 MMU Suite (`tests/test_privileged_and_mmu.py --core hp_ooo`)**:
   11 / 11 PASSED (M/S/U modes, trap delegation, WARL CSRs, 4 KiB / 2 MiB /
   1 GiB Sv39 pages, page-straddling 32-bit RVC fetch, `MPRV`, lazy FPU,
   `LR`/`SC`/`AMO`, misaligned accesses, CLINT/PLIC/WFI interrupts).
3. **6-Backend Bit-Exact Equivalence (`tests/test_backends_equivalence.py --core hp_ooo`)**:
   2 / 2 PASSED — bit-for-bit, cycle-for-cycle identical across `python`,
   `rust_sim`, `cpp_sim`, `rust_compiled`, `cpp_compiled`, and `cpp_standalone`.
4. **Dedicated Super-Core, M6-Class Cache & RVV 1.0 Suite (`tests/test_hp_ooo_microarch.py`)**:
   **16 / 16 PASSED**:
   - `test_hp_ooo_10wide_ilp_and_width_scaling`: Verifies `IPC > 4.0` on
     wide ALU ILP and monotonic scaling across `width ∈ {4, 6, 10}`.
   - `test_hp_ooo_checkpoint_rat_recovery_and_deep_window`: Verifies 16-slot
     hardware Branch Checkpoint Table 1-cycle recovery across deep nested
     mispredictions.
   - `test_hp_ooo_tage_loop_and_ibtb_prediction`: Exercises 4-table TAGE
     correlated branches, 16-entry Loop Predictor, and 32-entry indirect BTB.
   - `test_hp_ooo_dual_load_l1d_stlf_and_mmio_guard`: Verifies 2-read-port L1D
     hits, 32-entry SQ dual 1-cycle STLF, partial-overlap disambiguation, and
     non-speculative MMIO protection.
   - `test_hp_ooo_rvv10_512bit_int_fp_mask_and_sv39_mem`: Compiles real
     `clang -march=rv64gcv` binaries testing `vlenb == 64`, `mstatus.VS`
     trapping, 512-bit Int/FP64 SIMD, `v0.t` masking, reductions, and unit-stride
     / strided memory.
   - `test_hp_ooo_rvv_multi_backend_parity`: Verifies cycle-exact, bit-exact
     RVV 1.0 execution across `python`, `rust_compiled`, and `cpp_standalone`.
   - `test_hp_ooo_rvv_edge_cases_and_sv39_vstart`: Verifies mixed special (`0.0`)
     and iterative lanes in `vfdiv`/`vfsqrt`, unaligned `vle8`/`vse8`, `vill == 1`
     illegal trap, `mstatus.FS == Off` trap on vector FP ops, masked `vle64.v v0.t`,
     and true Sv39 page-crossing `vle64.v` reporting exact `scause == 13`,
     `stval`, and element-index `vstart == 3` with demand-map `sret` resume!
   - `test_hp_ooo_tage_and_ibtb_live_allocation`: White-box check asserting live
     hardware allocation in TAGE tables `T1–T3` (`tag != 0xFF` sentinel),
     `iBTB`, and the 16-entry Loop Predictor.
   - `test_hp_ooo_m6_cache_hierarchy_l1i_l1d_l2`: Verifies exact default Apple
     M6-class capacities (`192 KiB 6W L1I`, `128 KiB 8W L1D`, `1.5 MiB 12W L2`),
     12-way colliding L1D eviction -> L2 hit, subword write-through coherence
     across L1D/L2, and `SFENCE.VMA` invalidation.
   - `test_hp_ooo_l2_fence_i_and_refill_race`: Verifies `FENCE.I` flushes both
     L1I and Private L2 for self-modifying code in DRAM and that `HpL2Cache`
     cancels caching of in-flight I-misses across `flush_all` and same-line
     store write-throughs.
   - `test_hp_ooo_rvv_unaligned_masked_and_strided_mem`: Verifies sub-byte
     decomposition for unaligned masked (`v0.t`) and strided (`vlse*`/`vsse*`)
     vector loads/stores crossing 8-byte boundaries.
   - `test_hp_ooo_rvv_illegal_encodings_emul_and_sew8_16`: Verifies unsupported
     RVV encodings (`vfcvt`, `vmfeq`, `vmerge`, `vslideup`, segment `vlseg*`,
     `vle*ff`), illegal `EMUL > 8`, FP under `SEW < 32`, and `vstart != 0`
     reductions trap `CAUSE_ILLEGAL_INST` without corrupting `vd`/`fflags`, plus
     `SEW = 8/16` `vmin`/`vmax`/`vsra`/`vmadd`/`vnmsub` and non-zero `vstart`
     gating.
   - `test_hp_ooo_rvv_mask_compare_undisturbed_and_v0_overlap`: Verifies mask
     compares preserve undisturbed masked-off and tail bits and buffer updates
     across `LMUL > 1` so `vd == v0` never clobbers unread mask bits.
   - `test_hp_ooo_rvv_partial_fault_sets_vs_dirty`: Verifies partially executed
     page-faulting vector loads transition `mstatus.VS` from `Clean` to `Dirty`
     (`SD == 1`) alongside updating `vstart`.
   - `test_hp_ooo_lsu_write_error_l1d_invalidation`: Verifies L1D invalidation
     on bus errors across `DM_COMMIT_ST`, `DM_SPLIT` stores, `SC`, `AMO`
     writes, and `DM_VEC` stores.
   - `test_hp_ooo_bpu_loop_multicommit_and_btb_indirect`: Verifies multi-commit
     Loop Predictor accumulation across tight loops and BTB `is_indirect` gating
     preventing 4 MiB-aliased `iBTB` hijacks on direct `JAL`s.
5. **Unmodified Upstream OpenSBI v1.9 + Linux 7.3.9 LTS Boot (`tests/test_linux_boot.py --core hp_ooo`)**:
   4-backend OpenSBI early-boot parity (`python`, `rust_compiled`,
   `cpp_compiled`, `cpp_standalone`) PASSED bit-for-bit, and OpenSBI v1.9 +
   Linux 7.3.9 LTS Sv39 kernel boot verified on `cpp_standalone`.

---

## 5. Benchmarks & Published Apple M6 / ARM Neoverse V3–V4 Comparisons

![Four-Core RV64GC IPC Scaling and 512-Bit RVV 1.0 Supercore Speedup](../../../../docs/figures/hp_ooo_benchmarks.png)

### 5.1 Standard 6-Workload RV64GC Bare-Metal Suite (Identical `-O2` Binary, Bit-Exact CRCs)

| Benchmark | `fsm` | `in-order` | `ooo` (`W=5`) | **`hp_ooo` (`W=10`)** | `hp_ooo` vs. `fsm` | `hp_ooo` vs. `ooo` |
|---|---:|---:|---:|---:|---:|---:|
| **`dhrystone`** (200 iters, 81,605 inst) | `281,822` c · `0.290` IPC (`0.404` DMIPS/MHz) | `125,107` c · `0.652` IPC (`0.910` DMIPS/MHz) | `68,272` c · `1.195` IPC (`1.667` DMIPS/MHz) | **`43,867` c · `1.860` IPC (`2.595` DMIPS/MHz)** | **6.42×** | **1.56×** |
| **`coremark`** (20 iters, 226,303 inst) | `711,972` c · `0.318` IPC (`28.091` Iter/MHz) | `284,583` c · `0.795` IPC (`70.278` Iter/MHz) | `154,221` c · `1.467` IPC (`129.684` Iter/MHz) | **`91,191` c · `2.482` IPC (`219.320` Iter/MHz)** | **7.81×** | **1.69×** |
| **`matmul`** (24×24 int64, 54,349 inst) | `185,109` c · `0.294` IPC | `67,049` c · `0.811` IPC | `27,915` c · `1.947` IPC | **`15,472` c · `3.513` IPC** | **11.96×** | **1.80×** |
| **`qsort`** (512 int64, 55,074 inst) | `160,254` c · `0.344` IPC | `65,208` c · `0.845` IPC | `30,778` c · `1.789` IPC | **`23,101` c · `2.384` IPC** | **6.94×** | **1.33×** |
| **`daxpy`** (512×8 f64 FMA, 19,495 inst) | `81,999` c · `0.238` IPC | `27,739` c · `0.703` IPC | `15,400` c · `1.266` IPC | **`9,253` c · `2.107` IPC** | **8.86×** | **1.66×** |
| **`ilp_alu`** (2000×5-way, 34,012 inst) | `78,028` c · `0.436` IPC | `34,028` c · `1.000` IPC | `8,032` c · `4.235` IPC | **`6,568` c · `5.178` IPC** | **11.88×** | **1.22×** |
| **Overall Suite** (~534.9k inst) | `1,699,838` c · `0.315` IPC | `681,878` c · `0.784` IPC | `336,468` c · `1.590` IPC | **`218,302` c · `2.450` IPC** | **7.79×** | **1.54×** |

### 5.2 Super-Core & 512-Bit RVV 1.0 PassMark-Proxy Suite (Bit-Exact Scalar vs. RVV CRCs)

Every kernel in `benchmarks/supercore_bench.c` verifies bit-exact 64-bit Cyclic
Redundancy Check (CRC) agreement across all four scalar cores **and** between
scalar RV64GC and 512-bit RVV 1.0 (`-march=rv64gcv -DUSE_RVV=1`):

| Kernel (PassMark Category) | `fsm` | `in-order` | `ooo` (`W=5`) | `hp_ooo` (Scalar) | **`hp_ooo` + 512b RVV 1.0** | Best Speedup vs. `fsm` | RVV vs. Scalar `hp_ooo` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`int_ilp8`** (Integer Math, 8-way ILP) | `8,670` c | `3,871` c | `880` c | `650` c (`5.58` IPC) | **`648` c (`5.59` IPC)** | **13.38×** | `1.00×` |
| **`fp64_gemm16`** (FP Math / Matrix SIMD, 8,192 FLOPs) | `106,135` c | `38,032` c | `25,810` c | `13,121` c (`2.49` IPC) | **`4,866` c (`1.68` FLOP/c)** | **21.81×** | **2.70×** |
| **`i64_gemm16`** (Physics / Matrix SIMD, 8,192 ops) | `84,441` c | `29,150` c | `17,822` c | `9,761` c (`2.45` IPC) | **`5,116` c (`1.60` op/c)** | **16.51×** | **1.91×** |
| **`fp64_poly8`** (FP Math / Extended SIMD, 8,192 FLOPs) | `18,533` c | `7,254` c | `6,211` c | `5,174` c (`1.58` FLOP/c) | **`3,946` c (`2.08` FLOP/c)** | **4.70×** | **1.31×** |
| **`mem_stream`** (Dual-Load L1D Bandwidth) | `37,564` c | `11,918` c | `5,447` c | **`3,072` c (`3.77` IPC)** | **`3,072` c (`3.77` IPC)** | **12.23×** | `1.00×` |
| **`prime_sieve`** (Prime Numbers, TAGE + L1D) | `236,061` c | `90,643` c | `29,694` c | `25,441` c (`3.23` IPC) | **`25,439` c (`3.23` IPC)** | **9.28×** | `1.00×` |
| **`crypto_arx`** (Encryption / ARX Mix) | `20,318` c | `9,559` c | `3,174` c | **`3,150` c (`2.53` IPC)** | **`3,150` c (`2.53` IPC)** | **6.45×** | `1.00×` |
| **`fp64_daxpy`** (Low-AI Streaming Roofline, `0.083` FLOP/B) | `47,227` c | `16,481` c | `12,320` c | **`6,172` c (`2.33` IPC)** | `16,191` c *(see roofline note)* | **7.65×** | `0.38×` |
| **8-Kernel Geometric Mean Speedup** | `1.00×` | `2.63×` | `5.44×` | **`8.11×`** | **`9.13×`** *(all-RVV binary)* | **10.30×** *(best-of-mode)* | **1.13×** |

*\*Note: `9.13×` is the strict all-RVV-binary 8-kernel geometric mean across all
8 kernels (including bandwidth-bound RVV `fp64_daxpy` at `2.92×`); selecting
the faster of scalar vs. RVV per kernel yields **`10.30×`** geometric mean over
`fsm`.*

> **Roofline Insight (`fp64_daxpy` vs. `fp64_gemm16` / `fp64_poly8`)**:
> Upgrading to the **128 KiB 8-way L1D** eliminated all cache conflict misses
> on scalar `fp64_daxpy`, lifting scalar `hp_ooo` to **`2.33` IPC (`7.65×` vs.
> `fsm`, `2.00×` vs. `ooo`)**. Because the pluggable 20-port core socket
> specifies a single **64-bit (8 B/cycle) `dmem` port**
> (`MasterIfcRTL(*mk_mem_msg(8, 64, 64))`) and `VecUnit`'s LSU bridge transfers
> 8 bytes every 2 cycles (`4 B/cycle` serialized), streaming `fp64_daxpy`
> (arithmetic intensity `0.083 FLOP/byte`) is strictly memory-bandwidth bound,
> allowing scalar `hp_ooo`'s dual-port 128 KiB L1D (`16 B/cycle`) to outperform
> serialized vector loads. On compute-rich kernels where vector registers are
> reused (`fp64_gemm16`, `i64_gemm16`, `fp64_poly8`), `VecUnit`'s 8 parallel
> IEEE-754 SIMD lanes deliver **`1.31×–2.70×` over scalar `hp_ooo`** and
> **`16.51×–21.81×` over `fsm`**.

### 5.3 Published Benchmark Comparison: Apple M6 Super Core & ARM Neoverse V3 / V4 (Cortex-X925)

PassMark Single-Thread and Geekbench 6 are proprietary closed-source commercial
benchmarks that cannot execute natively on a bare-metal RV64GCV RTL simulator
without physical clock closure. To position `HpOooProc` rigorously against
published flagship silicon results—while clearly separating **published
commercial silicon measurements**, **directly measured cycle-accurate RTL
metrics**, and **analytical frequency-normalized projections**—the table below
presents all three side by side:

| Processor / Core | Process & Clock | Width / ROB | Private Caches (L1I / L1D / Private L2) | Vector / SIMD | Published PassMark Single-Thread | Published Geekbench 6 Single-Core | Per-GHz Efficiency (PassMark pts/GHz) |
|---|---|---|---|---|---:|---:|---:|
| **Apple M6 Super Core** *(published silicon)* | TSMC 2 nm (N2), `~4.8 GHz` | `10`-wide+, `~630–700` ROB | `192 KiB` L1I / `128 KiB` L1D / `1.5 MiB+` eff. (8 MiB cluster L2) | 512b SIMD + AMX | **`~6,400`** | **`~4,000–4,680`** *(Geekbench 6/7)* | **`~1,333`** |
| **ARM Neoverse V3 ("Poseidon")** *(published server)* | 3 nm–4 nm, `2.5–3.0 GHz` | `8`-wide, `~410+` ROB | `64 KiB` L1I / `64 KiB` L1D / `2–3 MiB` private L2 | `4 × 128b` SVE2 (`512b` agg.) | **`~2,400–2,500`** | **`~2,300–2,400`** | **`~850–960`** *(DDR5 server)* |
| **ARM Cortex-X925 ("Blackhawk")** *(10-wide V4 sister core, published mobile)* | TSMC 3 nm (N3E), `3.63 GHz` | `10`-wide, `~410–680` ROB | `64 KiB` L1I / `64 KiB` L1D / `2–3 MiB` private L2 | `4 × 128b` SVE2 (`512b` agg.) | *N/A (Android mobile)* | **`~2,700–2,900+`** *(+15–17% IPC vs. V3/X4)* | *Est. `~1,150–1,275`* |
| **ARM Neoverse V4** *(next-gen server)* | 3 nm / 2 nm, `3.6–4.0 GHz` class | `10`-wide, `~512–680` ROB | `64 KiB` L1I / `64 KiB` L1D / `2–3 MiB` private L2 | Enhanced `512b` SVE2 | *Non-Disclosure Agreement (NDA) / hyperscaler-internal* | *NDA / hyperscaler-internal* | *Target `~1,200–1,300`* |
| **`HpOooProc` (`hp_ooo`, This RTL Design)** *(measured RTL IPC + analytical clock projection)* | RTL sim (clock-agnostic); projected `@ 3.8 / 4.8 GHz` | **`10`-wide, `512` ROB** | **`192 KiB` 6W L1I / `128 KiB` 8W L1D / `1.5 MiB` 12W Private L2** | **`512b` RVV 1.0 (`Zve64d`, `8×` FP64 FPU)** | **Measured RTL**: `2.450` Suite Instructions Per Cycle (IPC), `2.595` Dhrystone Million Instructions Per Second per Megahertz (DMIPS/MHz), `3.08×` scalar / `3.47×` RVV vs. `in-order`. **Projected (+RVV 1.0, analytical)**: `~5,280–5,930` `@ 3.8 GHz`; **`~6,670–7,490` `@ 4.8 GHz`** | *N/A (no proprietary Geekbench 6 binary)* | **Projected**: `~1,230–1,390` (scalar) / **`~1,390–1,560`** (+RVV 1.0) |

- **Directly Measured Cycle-Accurate RTL Per-Clock Metrics**:
  - Integer & mixed scalar IPC: **`1.860` IPC / `2.595` DMIPS/MHz** on
    Dhrystone, **`2.482` IPC / `219.320` Iter/MHz** on CoreMark-Algorithm,
    **`3.513` IPC** on `matmul`, **`2.384` IPC** on `qsort`, **`2.107` IPC** on
    `daxpy`, **`3.773` IPC** on dual-load `mem_stream`, and **`5.593` IPC** on
    8-way `int_ilp8` (overall 6-workload suite **`2.450` IPC**, **1.54×** higher
    per-clock IPC than 5-wide `ooo` and **3.12×** higher than scalar `in-order`).
  - Vector SIMD compute throughput: up to **`16` FP64 FLOPs/cycle** peak in the
    8-lane `VecUnit` (`2.08` sustained FP64 FLOPs/cycle end-to-end on
    `fp64_poly8` and `1.68` sustained FP64 FLOPs/cycle on `fp64_gemm16`).
- **Analytical Per-GHz Projection Basis**:
  - Scaling a realistic 5-stage scalar in-order RISC baseline (`~0.87` IPC,
    Rocket / Cortex-A55 class, `~400–450` PassMark Single-Thread pts/GHz) by
    `HpOooProc`'s measured **`3.08×` scalar (`3.47×` with 512-bit RVV 1.0)**
    geometric-mean per-cycle advantage over `in-order` across our 8-kernel
    PassMark-proxy mix yields `~1,230–1,390` pts/GHz (scalar) and
    **`~1,390–1,560` pts/GHz** (with 512-bit RVV 1.0)—matching the per-clock
    IPC tier of **Apple M6 (`~1,333` pts/GHz)** and exceeding **ARM Neoverse V3
    (`~850–960` pts/GHz)** / aligning with **Cortex-X925 & Neoverse V4**.
- **Explicit Modeling Caveats (Limitations)**:
  1. *Backing DRAM Latency Behind L2*: While `HpOooProc` models a genuine
     cycle-accurate **192 KiB L1I + 128 KiB L1D + 1.5 MiB Private L2** SRAM
     hierarchy, L2 misses to `dmem` see single-cycle SoC DRAM latency rather
     than `150–250`-cycle off-chip DDR5/LPDDR5X latency, which favors RTL IPC
     on workloads exceeding 1.5 MiB.
  2. *Serialized Vector Issue & 64-Bit Bus*: `VecUnit` launches at the ROB head
     over a 64-bit `dmem` port rather than out-of-order vector renaming over a
     512-bit L1D load/store bus; widening `dmem` and adding a vector issue queue
     would close the streaming `fp64_daxpy` gap.
  3. *No Physical Timing Closure*: Clock frequency projections (`3.8–4.8 GHz`)
     are analytical reference points; physical synthesis, place-and-route, and
     critical-path pipelining (e.g., multi-cycle wake-select and 6/8/12-way SRAM
     bank delays) have not been closed on a standard-cell Process Design Kit
     (PDK).
  4. *Host Simulation Bandwidth Trade-Off*: Instantiating **1.82 MiB** of true
     cycle-accurate PyMTL3 RTL SRAM arrays (`323,283` `CppCompiledPassGroup`
     signal slots) requires
     ~2 MiB of flip-flop arena double-buffering per simulated cycle, bounding
     `cpp_standalone` to **`24.72 kc/s` (`58.60 kIPS`)** on Apple Silicon
     (`785×` faster than pure Python's `0.03 kc/s`). Constructor parameters
     (`l1i_nsets`, `l1d_nsets`, `l2_nsets`) allow users running multi-billion-cycle
     interactive Linux sessions to downsize cache capacities cleanly when rapid
     wall-clock throughput is prioritized over full M6-class cache capacity.
  5. *Physical Tag Width & DRAM Cacheability Scope*: `HpL1ICache`,
     `HpL1DCache`, and `HpL2Cache` store 32-bit physical address tags (covering
     46–49 physical address bits rather than the full 56-bit Sv39 physical
     address space), and L1D/L2 cacheability is gated on `pa >= 0x8000_0000`
     (matching QEMU `virt` DRAM while bypassing MMIO and low-address
     `BaseProcTests` scratch regions cleanly).

---

## 6. Running Verification, Benchmarks, and Linux Boot on `hp_ooo`

```bash
# 1. Run dedicated super-core & 512-bit RVV 1.0 tests + all shared tests on hp_ooo
pytest -v tests/test_hp_ooo_microarch.py
pytest -v --core hp_ooo

# 2. Run the 8-kernel Super-Core & 512-bit RVV 1.0 PassMark-proxy benchmark suite
python scripts/run_supercore_benchmarks.py --json-out build/supercore_benchmarks.json

# 3. Run the standard 4-core RV64GC performance & 6-backend simulation speed suite
python scripts/run_benchmarks.py --cores fsm in-order ooo hp_ooo

# 4. Boot unmodified OpenSBI v1.9 + Linux 7.3.9 LTS + BusyBox 1.38.0 on hp_ooo
#    (Add --advertise-rvv or --dtb-isa rv64imafdc_zve64d to advertise RVV in the DTB)
python scripts/boot_linux.py \
  --core hp_ooo \
  --backend cpp_standalone \
  --dram-mb 128 \
  --max-cycles 700000000 \
  --bootargs "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init lpj=10000 pymtl_autotest"
```

---

## 7. Line Trace Format (`HpOooProc.line_trace()`)

`HpOooProc` implements a compact, fixed-width Cornell ECE 4750 style line trace
showing `[FetchPC|FQ_cnt|Disp_cnt|Int/Mem/FP_iss|VEC_state|ROB_cnt|Commit_cnt]`:

```text
  7: .                > [00000208|FQ01|D01|A0M0F0|   |ROB000|   ] >
  8: .                > [#       |FQ00|D00|A1M0F0|   |ROB001|   ] >
  9: .                > [00000210|FQ02|D02|A0M0F0|   |ROB001|C01] >
 10: .                > [#       |FQ00|D00|A2M0F0|   |ROB002|   ] >
 11: .                > [00000218|FQ02|D01|A0M0F0|   |ROB002|C02] >
 14: .                > [#       |FQ04|D00|A0M0F0|   |~ROB   |   ] > 0000000000000001
```

- `FQ02`: 2 entries currently buffered in `HpFetchQueue`.
- `D02`: 2 instructions dispatched & renamed in this cycle (up to `D10`).
- `A2M0F0`: 2 integer ALU, 0 memory, and 0 FP instructions issued this cycle
  (peak `A8M2F2` = 12-wide scalar issue).
- `VEC` slot: blank when idle, `VEC` during 512-bit RVV 1.0 execution.
- `ROB002` / `!ROB` / `~ROB`: current 512-entry ROB occupancy (`!ROB` on
  branch misprediction squash, `~ROB` on full pipeline flush).
- `C02`: instructions retired this cycle (up to `C10`).

---

## Further Reading

- [Top-Level Project README](../../../../README.md)
- [Architecture Specification](../../../../docs/architecture.md)
- [Benchmark Report](../../../../docs/benchmarks.md)
- [Verification Report](../../../../docs/verification.md)
- [User Guide & Core Plug-In Handbook](../../../../docs/user_guide.md)
