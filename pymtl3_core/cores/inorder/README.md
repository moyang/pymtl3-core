# `in-order` Core — 5-Stage Pipelined In-Order RV64GC Core (`InOrderProc`)

The `in-order` core (`InOrderProc`, with backward-compatible alias
`InOrderRV64GCCoreRTL`) is a **5-stage pipelined scalar in-order** RV64GC
processor core written in **100% pure PyMTL3 RTL** following Batten-style
**Control / Datapath decomposition**. Architecturally inspired by classic
5-stage scalar RISC-V pipelines such as UC Berkeley's Rocket core, `in-order`
delivers **2.50× higher bare-metal IPC** and **2.53× fewer Linux boot cycles**
than `fsm`.

- **Implementation**:
  - [InOrderProc.py](InOrderProc.py) — structural top-level composition & ECE 4750 `[F|D|X|M|W]` `line_trace()`
  - [InOrderProcCtrl.py](InOrderProcCtrl.py) — pipeline hazard/stall control, LSU/PTW arbitration, traps & acyclic `val`/`rdy` handshakes
  - [InOrderProcDpath.py](InOrderProcDpath.py) — pipeline registers, EX/MEM/WB bypass & shared `pymtl3_core.{units,structures}` (`BranchPred`, `L1ICache`, `InstDecode`, `CsrFile`, `Fpu`, `Sv39Tlb`/`Sv39PermCheck`/`Sv39Ptw`, etc.)
  - [test/InOrderProc_test.py](test/InOrderProc_test.py) — co-located `BaseProcTests` & zero-fallback compilation tests
- **Registry Name**: `in-order`
- **Author**: Moyang Wang, Yanghui Ou

---

## Key Microarchitectural Features

- **Classic 5-Stage In-Order Pipeline (Instruction Fetch (`IF`) -> Instruction
  Decode (`ID`) -> Execute (`EX`) -> Memory (`MEM`) -> Writeback (`WB`))**:
  - **Instruction Fetch (`IF`)**: Direct-mapped **512 B Level-1 Instruction
    Cache (L1 I-Cache)** (`64 × 8 B` cache lines, 1-cycle flush on `FENCE.I` /
    `SFENCE.VMA`) paired with a **hardware store-snoop invalidation port** so
    self-modifying code and kernel page updates remain coherent without stalls.
  - **Front-End Branch Prediction Unit (BPU)**:
    - **64-entry Branch Target Buffer (BTB)** storing predicted target
      Program Counters (PCs) and branch types
    - **64-entry 2-bit GShare Branch History Table (BHT)** indexed by
      `PC ^ global_branch_history`
    - **8-entry Return Address Stack (RAS)** for zero-bubble `JAL`/`JALR`
      function call/return prediction
    - Branch resolution in `EX` with a 2-cycle misprediction redirect penalty
      (flushing `IF` and `ID`).
  - **Instruction Decode (`ID`)**: Combines `RvcDecompressorRTL` (16-bit and
    32-bit decode, including page-straddling 32-bit fetches), integer/floating-point
    (FP) register reads, Control and Status Register (CSR) permission checks,
    and load-use / multi-cycle scoreboard hazard detection.
  - **Execute (`EX`)**: Houses `AluMulDivRTL`, `FpuRTL` (IEEE-754
    Floating-Point Unit (FPU) with single-cycle FP moves/conversions/arithmetic
    plus iterative restoring `FDIV`/`FSQRT` with flush-drain tracking), branch
    comparison & redirect verification, and effective address generation.
  - **Memory (`MEM`)**: Split **Instruction and Data Translation Lookaside
    Buffers** (`itlb` + `dtlb`, two `Sv39TlbRTL` instances) sharing a single
    3-level hardware Sv39 Page Table Walker (PTW), misaligned byte-splitting
    Load/Store Unit (LSU), and full RV64A Load-Reserved (`LR`),
    Store-Conditional (`SC`), and Atomic Memory Operations (`AMO`).
  - **Writeback (`WB`)**: Commits integer and floating-point register writes,
    precise traps, interrupts, and CSR state updates in program order while
    broadcasting store addresses to the L1 I-Cache snoop logic.
- **Full Bypass / Forwarding Network**:
  - **EX-to-EX** and **MEM/WB-to-EX** forwarding for both integer (`x1..x31`)
    and floating-point (`f0..f31`) operands, plus **WB-to-ID** register-file
    bypass.
  - Eliminates back-to-back Arithmetic Logic Unit (ALU) data-hazard stalls
    completely (achieving `0.999` IPC on `ilp_alu`) and reduces load-use
    latency to a single bubble cycle.
  - Stall-safe operand latching: when `EX` stalls (e.g., on multi-cycle
    `MEM`, `FDIV`, or PTW activity), forwarded values from draining `WB`
    instructions are captured into the `ID/EX` pipeline register so no
    forwarded result is ever lost.

---

## Native Compilation Profile

| PyMTL3 Pass Group | Compiled RTL Blocks | Python Fallback Blocks | Signal Slots |
|---|---:|---:|---:|
| `CppCompiledPassGroup` (`sim_cpp`) | `15 / 15` (100%) | **0** | `1,399` (`661` flip-flop + `143` combinational 32-bit arena words) |
| `RustCompiledPassGroup` (`sim_rust`) | `15 / 15` (100%) | **0** | `1,399` (`563,292` bytes Cranelift Just-In-Time (JIT) code) |

---

## Dedicated Microarchitecture Verification

In addition to passing all **17 shared core-level tests** (interface contract,
privileged modes, Sv39 Memory Management Unit (MMU), atomics, interrupts,
6-backend bit-exact parity, and OpenSBI/Linux boot), `in-order` has a dedicated
microarchitecture test suite in
[tests/test_inorder_microarch.py](../../../tests/test_inorder_microarch.py):

1. `test_inorder_forwarding_and_load_use_hazards` — Verifies back-to-back
   EX-to-EX, MEM-to-EX, and WB-to-ID integer and floating-point forwarding
   chains, 1-cycle load-use interlocks, and stall-during-WB forwarding safety.
2. `test_inorder_branch_predictor_ipc_and_mispred_squash` — Verifies that the
   BTB + 2-bit GShare BHT + 8-entry RAS accurately predict tight loops and
   nested calls/returns, sustaining `> 0.80` IPC inside tight loops and
   `> 0.70` IPC overall while accurately squashing mispredicted paths.
3. `test_inorder_icache_store_snoop_and_fence_i` — Verifies self-modifying code
   coherence via both hardware store-snoop L1 I-Cache invalidation and explicit
   `FENCE.I`.

---

## Performance & Simulation Summary

| Metric | Measured Value | vs. `fsm` |
|---|---:|---:|
| Dhrystone (200 iterations; Dhrystone Million Instructions Per Second per Megahertz, DMIPS/MHz) | `125,107` cycles · `0.652` IPC · `0.910` DMIPS/MHz | **2.25×** |
| CoreMark-Algorithm (20 iterations) | `284,583` cycles · `0.795` IPC · `70.278` Iter/MHz | **2.50×** |
| Matrix Multiply (`matmul`, 24×24 int64) | `67,049` cycles · `0.811` IPC | **2.76×** |
| Quicksort (`qsort`, 512 int64) | `65,208` cycles · `0.845` IPC | **2.46×** |
| Double-Precision AXPY (`daxpy`, 512×8) | `27,739` cycles · `0.703` IPC | **2.96×** |
| 5-Way Independent ALU (`ilp_alu`) | `34,028` cycles · `1.000` IPC | **2.29×** |
| **6-Workload Suite Overall** | `681,878` cycles · **0.784 IPC** | **2.49×** |
| **Full Upstream Linux 7.3 Boot (`cpp_standalone`)** | `739,579,105` cycles · **152.045 s** wall clock (`4.86 Mcycles/s`) · Kernel timestamp `6.044 s` | **2.53× fewer cycles (1.47× faster wall clock)** |
| Simulation Speed (`python` / `rust_compiled` / `cpp_compiled` / `cpp_standalone`; thousand Instructions Per Second, `kIPS`) | `1.12 kc/s` (`0.89 kIPS`) / `313.26 kc/s` (`232.37 kIPS`) / `348.17 kc/s` (`258.27 kIPS`) / `5.13 Mc/s` (**4.05 MIPS**) | Highest `cpp_standalone` MIPS |

---

## Running Verification and Booting Linux on `in-order`

```bash
# Run dedicated in-order microarchitecture tests + all shared core tests
pytest -v tests/test_inorder_microarch.py
pytest -v --core in-order

# Boot unmodified upstream OpenSBI v1.9 + Linux 7.3.9 LTS + BusyBox (fastest wall clock: ~2.5 min)
python scripts/boot_linux.py \
  --core in-order \
  --backend cpp_standalone \
  --dram-mb 128 \
  --max-cycles 1000000000 \
  --bootargs "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init lpj=10000 pymtl_autotest"

# Run bare-metal performance and 6-backend simulation speed benchmarks for in-order
python scripts/run_benchmarks.py --cores in-order
```

---

## Line Trace Example (ECE 4750 5-Stage `[F|D|X|M|W]`)

`InOrderProc.line_trace()` follows the classic Cornell ECE 4750 Lab 2 format
(`F`: 8-hex PC, `D`: full RV64GC disassembly, `X`/`M`/`W`: 4-char tiny
mnemonics; `#` = stall, `~` = branch/trap squash):

```text
cyc  mngr2proc        > [F       |D                     |X   |M   |W   ] > proc2mngr
---- ----------------   ------------------------------------------------   ----------------
 58: .                > [~       |~                     |bne |    |    ] >                 
 59: .                > [00000210|                      |    |bne |    ] >                 
 60: .                > [00000214|ld x5, 0(x1)          |    |    |bne ] >                 
 61: .                > [#       |#                     |ld  |    |    ] >                 
 62: .                > [00000218|add x6, x5, x2        |    |ld  |    ] >                 
 63: .                > [#       |#                     |#   |    |#   ] >                 
 ...                                 (6-cycle load wait stalls pipeline)
 68: .                > [0000021c|addi x7, x2, 1        |add |    |ld  ] >                 
 69: .                > [00000220|addi x8, x2, 2        |addi|add |    ] >                 
 70: .                > [00000224|mul x9, x7, x8        |addi|addi|add ] >                 
 71: .                > [00000228|add x10, x9, x7       |mul |addi|addi] >                 
 72: .                > [0000022c|add x11, x6, x10      |add |mul |addi] >                 
...
 78: .                > [#       |csrw proc2mngr, x11   |    |    |    ] > 00000000000000c3
```

See the [Line Tracing Guide](../../../docs/line_tracing.md) for the full
side-by-side comparison and legend.

---

## Further Reading

- [Top-Level Project README](../../../README.md)
- [Line Tracing Guide](../../../docs/line_tracing.md)
- [Architecture Specification](../../../docs/architecture.md)
- [Benchmark Report](../../../docs/benchmarks.md)
- [Verification Report](../../../docs/verification.md)
- [User Guide & Core Plug-In Instructions](../../../docs/user_guide.md)
