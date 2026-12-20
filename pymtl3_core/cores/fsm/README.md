# `fsm` Core — Multi-Cycle Finite-State Machine RV64GC Core (`FsmProc`)

The `fsm` core (`FsmProc`, with backward-compatible aliases
`FsmRV64GCCoreRTL` and `RV64GCLinuxCoreRTL`) is the **baseline scalar reference
implementation** in `pymtl3-core`. Written in **100% pure PyMTL3 RTL**
following Christopher Batten / ECE 4750 structural **Control / Datapath
decomposition**, it implements the full **RISC-V 64-bit General-Purpose plus
Compressed (RV64GC)** ISA (`RV64IMAFDC + Zicsr + Zifencei`) and **RISC-V
Privileged Architecture v1.12** with a hardware **Sv39 MMU**.

- **Implementation**:
  - [FsmProc.py](FsmProc.py) — structural top-level composition & ECE 4750 `line_trace()`
  - [FsmProcCtrl.py](FsmProcCtrl.py) — non-pipelined control FSM, trap arbitrator & acyclic `val`/`rdy` handshakes
  - [FsmProcDpath.py](FsmProcDpath.py) — datapath registers & shared units from `pymtl3_core.units` (`RvcDecomp`, `InstDecode`, `IntRegFile`, `FpRegFile`, `IntAluMulDiv`, `Fpu`, `AmoAlu`, `LoadAlign`, `AddrAlignCheck`, `CsrFile`, `Sv39Tlb`, `Sv39PermCheck`, `Sv39Ptw`)
  - [test/FsmProc_test.py](test/FsmProc_test.py) — co-located `BaseProcTests` & zero-fallback compilation tests
- **Registry Name**: `fsm` (default core in `pymtl3_core/cores/registry.py`)
- **Author**: Moyang Wang, Yanghui Ou

---

## Key Architectural Features

- **16-State Non-Pipelined Control FSM**: Clean sequential execution flow
  (`Fetch -> Decode -> Execute -> Memory/Translate -> Writeback/Commit`) with
  no pipeline hazards, speculation, or forwarding complexity.
- **8-Byte Instruction Fetch Buffer (`ibuf`) + RV64C Decompression**: Buffers
  8-byte aligned physical fetches from `imem` and expands 16-bit compressed
  instructions through the shared `RvcDecompressorRTL` subunit. Supports
  page-boundary-straddling 32-bit instructions (`ST_FETCH_HI_XLATE`), raising
  exact Instruction Page Faults (`epc = Program Counter (PC)`, `tval = PC + 2`).
- **Zero-Bubble Memory Request Issue**: Combinationally drives `imem.req` on an
  `ibuf` miss and `dmem.req` on a Translation Lookaside Buffer (TLB) hit in the
  same cycle when the bus is ready.
- **Shared Hardware Units (`pymtl3_core/units/`)**:
  - `IntAluMulDiv` — RV64I base integer operations and RV64M multiply/divide
  - `RvcDecomp` — RV64C Quadrants 0/1/2 decompressor with illegal encoding detection
  - `InstDecode` + `ImmGen` — unified RV64GC decoder and immediate extractor
  - `Fpu` (`pymtl3_core/units/fpu/`) — IEEE-754 binary32 (NaN-boxed) and binary64
    Floating-Point Unit (FPU) with lazy context tracking (`mstatus.FS` /
    `mstatus.SD`) and iterative restoring `FDIV`/`FSQRT`
  - `Sv39Tlb`, `Sv39PermCheck`, `Sv39Ptw` — 64-entry direct-mapped 4 KiB TLB +
    4-entry superpage TLB, permission checker, and 3-level Page Table Walker
  - `CsrFile`, `AmoAlu`, `LoadAlign`/`AddrAlignCheck`, `IntRegFile`/`FpRegFile`
- **3-Level Hardware Sv39 Page Table Walker (PTW)**: Handles 4 KiB pages,
  2 MiB megapages, 1 GiB gigapages, Address Space Identifiers (ASIDs), Global
  Page Table Entries (`PTE.G`), Supervisor User Memory (`SUM`), Make eXecutable
  Readable (`MXR`), Modify PRiVilege (`MPRV`), Accessed/Dirty (`A`/`D`) bit
  checks, and live page-table re-walks on TLB permission misses.
- **Hardware Misaligned Load/Store & RV64A Atomics**: Naturally aligned
  1/2/4/8-byte accesses complete in one `dmem` beat; misaligned loads and
  stores automatically split into independently translated byte beats. Full
  Load-Reserved (`LR.W/D`), Store-Conditional (`SC.W/D`), and all nine Atomic
  Memory Operations (`AMO*.W/D`) are implemented in RTL.
- **Acyclic Combinational Scheduling**: Splits the MMU path into three acyclic
  stages (`up_mmu_req -> Sv39TlbRTL.up_lookup -> up_mmu_resp`) to avoid
  combinational cycles during PyMTL3 scheduling.

---

## Native Compilation Profile

| PyMTL3 Pass Group | Compiled RTL Blocks | Python Fallback Blocks | Signal Slots |
|---|---:|---:|---:|
| `CppCompiledPassGroup` (`sim_cpp`) | `14 / 14` (100%) | **0** | `553` (`247` flip-flop + `70` combinational 32-bit arena words) |
| `RustCompiledPassGroup` (`sim_rust`) | `14 / 14` (100%) | **0** | `553` (`404,808` bytes Cranelift Just-In-Time (JIT) code) |

---

## Performance & Simulation Summary

Measured on the shared RV64GC bare-metal benchmark suite (`clang -O2`,
`rv64gc`/`lp64d`) and full unmodified **OpenSBI v1.9 + Alpine Linux 7.3.9
Long-Term Support (LTS) + BusyBox 1.38.0** boot to `poweroff -f`:

| Metric | Measured Value |
|---|---|
| Dhrystone (200 iterations; Dhrystone Million Instructions Per Second per Megahertz, DMIPS/MHz) | `281,822` cycles · `0.290` Instructions Per Cycle (IPC) · `0.404` DMIPS/MHz |
| CoreMark-Algorithm (20 iterations) | `711,972` cycles · `0.318` IPC · `28.091` Iterations/MHz |
| 6-Workload Bare-Metal Suite Average | `1,699,838` cycles · `0.315` IPC |
| Full Upstream Linux 7.3 Boot (`cpp_standalone`) | `1,871,702,139` cycles · `223.043 s` wall clock (**8.39 Mcycles/s**) · Kernel timestamp `15.780 s` · Clean `poweroff -f` (`exit_code = 0`) |
| Simulation Speed (`python` / `rust_compiled` / `cpp_compiled` / `cpp_standalone`; thousand/Million Instructions Per Second, `kIPS`/`MIPS`) | `1.78 kc/s` (`0.55 kIPS`) / `333.11 kc/s` (`99.84 kIPS`) / `378.30 kc/s` (`113.38 kIPS`) / `8.59 Mc/s` (`2.72 MIPS`) |

---

## Running Verification and Booting Linux on `fsm`

```bash
# Run all shared interface, privileged/MMU, 6-backend equivalence, and OpenSBI/Linux tests on fsm
pytest -v --core fsm

# Boot unmodified upstream OpenSBI v1.9 + Linux 7.3.9 LTS + BusyBox to clean poweroff
python scripts/boot_linux.py \
  --core fsm \
  --backend cpp_standalone \
  --dram-mb 128 \
  --max-cycles 2200000000 \
  --bootargs "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init lpj=10000 pymtl_autotest"

# Run bare-metal performance and 6-backend simulation speed benchmarks for fsm
python scripts/run_benchmarks.py --cores fsm
```

---

## Line Trace Example (ECE 4750 Style)

`FsmProc.line_trace()` prints fixed-width `[(ST)PC|disasm]` rows showing the
2-character FSM state tag (`(FC)` fetch check, `(FW)` fetch wait, `(EX)`
execute, `(LX)` LSU translate, `(MW)` memory wait), 8-hex PC, and disassembled
RV64GC instruction (`#` = waiting/stalled):

```text
cyc  mngr2proc        > [(ST)PC      |disasm                ] > proc2mngr
---- ----------------   -------------------------------------   ----------------
 82: .                > [(FW)00000210|#                     ] >                 
 83: .                > [(EX)00000210|ld x5, 0(x1)          ] >                 
 84: .                > [(LX)00000210|ld x5, 0(x1)          ] >                 
 85: .                > [(MW)00000210|#                     ] >                 
 ...
 91: .                > [(FC)00000214|                      ] >                 
 92: .                > [(EX)00000214|add x6, x5, x2        ] >                 
...
132: .                > [(EX)00000234|csrw proc2mngr, x11   ] > 00000000000000c3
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
