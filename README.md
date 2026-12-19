# `pymtl3-rv64gc-core-linux`

The first **native PyMTL3 Register-Transfer Level (RTL) RISC-V 64-bit
General-Purpose plus Compressed (RV64GC)** processor core capable of booting
an **unmodified upstream Linux kernel** all the way into User-mode BusyBox
userspace and clean Supervisor Binary Interface (SBI) poweroff.

The single RTL core (`RV64GCLinuxCoreRTL`) runs natively in pure Python PyMTL3
(`DefaultPassGroup`), compiles with **zero Python fallback blocks** under both
PyMTL3's C++17 (`sim_cpp`) and Rust/Cranelift Just-In-Time (JIT) (`sim_rust`)
simulation engines, and exports directly via `sim_cpp` to a standalone
zero-Python C++17 binary that boots **OpenSBI v1.9 + Linux 7.3.9 Long-Term
Support (LTS) + BusyBox 1.38.0** to userspace and clean `poweroff -f` in
**3 minutes 43 seconds** (`1,871,702,139` cycles at **8.39 Mcycles/s**).

![Core and System-on-Chip Architecture](docs/figures/core_soc_architecture.png)

---

## Highlights

- **Pluggable Multi-Core Architecture (`rv64gc_linux/cores/` + `rv64gc_linux/rtl/`)**:
  Clean separation between shared reusable RV64GC functional subunits
  (`rv64gc_linux/rtl/`) and pluggable CPU core implementations
  (`rv64gc_linux/cores/<name>/`). Any core conforming to the standard top-level
  port contract (`rv64gc_linux/cores/interface.py`)—from the built-in
  non-pipelined multi-cycle Finite-State Machine (FSM) reference core (`fsm`)
  to future 5-stage in-order pipelined or out-of-order superscalar
  implementations—automatically plugs into the shared System-on-Chip (SoC),
  all six simulation backends, `boot_linux.py --core <name>`, and the
  parametrized verification suite (`pytest --core <name>`).
- **Pure Native PyMTL3 RTL (`FsmRV64GCCoreRTL` / `RV64GCLinuxCoreRTL`)**:
  Reference single-issue in-order RV64GC core implementing the
  **RV64IMAFDC + Zicsr + Zifencei** Instruction Set Architecture (ISA) and
  **RISC-V Privileged Architecture v1.12** (Machine, Supervisor, and User
  modes, Control and Status Register (CSR) enforcement, trap delegation,
  Direct/Vectored trap vectors, `MRET`/`SRET`/`WFI`, and hardware Sv39 Memory
  Management Unit (MMU) with a 3-level Page Table Walker (PTW) and 68-entry
  Translation Lookaside Buffer (TLB)).
- **100% Native Compilation (`python_blocks == 0`)**: All 14 RTL update blocks
  in `fsm` use explicit bitwidths (`<= 64` bits) and compile with zero Python
  fallback blocks under both `CppCompiledPassGroup` (`sim_cpp`) and
  `RustCompiledPassGroup` (`sim_rust`).
- **Standard QEMU `virt`-Compatible SoC (`rv64gc_linux/soc/`)**:
  Includes a Reset BootROM with an embedded pure-Python Flattened Device Tree
  (FDT v17) compiler, SiFive Test Finisher (`sifive,test1`), Core-Local
  Interruptor (CLINT), SiFive Platform-Level Interrupt Controller (PLIC),
  NS16550A Universal Asynchronous Receiver-Transmitter (UART), and 128 MiB
  Dynamic Random-Access Memory (DRAM)—allowing unmodified upstream OpenSBI and
  Linux kernels to boot without patches.
- **Six Bit-Exact Simulation Backends**: Verified cycle-for-cycle, bit-for-bit
  identical across `python`, `cpp_sim`, `cpp_compiled`, `rust_sim`,
  `rust_compiled`, and `cpp_standalone`.

![Multi-Backend Simulation and Translation Flow](docs/figures/sim_translation_flow.png)

---

## Quick Start

### 1. Environment Setup

Clone this repository alongside a PyMTL3 checkout containing the experimental
`sim_cpp` and `sim_rust` passes (`pymtl/pymtl3` branch `yo-experimental-sim` /
Pull Request #298 or newer):

```bash
git clone https://github.com/moyang/pymtl3-rv64gc-core-linux.git
cd pymtl3-rv64gc-core-linux

export PYMTL3_DIR=/path/to/pymtl3
export PYTHONPATH="$PYMTL3_DIR:$(pwd)"
```

### 2. Fetch Upstream Linux Boot Images (Not Committed to Git)

Downloads official OpenSBI v1.9, Alpine Linux 7.3.9 LTS RISC-V 64-bit `Image`,
and assembles a minimal BusyBox 1.38.0 `initramfs.cpio` into `./images/`
(verified with pinned Secure Hash Algorithm 256-bit (SHA-256) checksums):

```bash
python scripts/fetch_linux_images.py
```

### 3. Run the Automated Verification Suite

Runs all 32 default unit, core-interface, Sv39 MMU, privileged-architecture,
peripheral, six-backend equivalence, and OpenSBI/Linux boot tests across every
registered CPU core (without `./images/`, the Linux boot tests skip cleanly so
30 tests pass; target a specific core with `--core fsm`; set
`RUN_FULL_LINUX_BOOT=1` to also run the opt-in ~4-minute full userspace
poweroff test):

```bash
pytest -v
```

### 4. Boot Linux!

**Fast full Linux + BusyBox userspace boot (`sim_cpp` standalone C++17 binary, 8.39 Mcycles/s):**

```bash
# List registered CPU cores
python scripts/boot_linux.py --list-cores

python scripts/boot_linux.py \
  --core fsm \
  --backend cpp_standalone \
  --dram-mb 128 \
  --max-cycles 2200000000 \
  --bootargs "console=ttyS0 earlycon=sbi root=/dev/ram0 rw rdinit=/init lpj=10000 pymtl_autotest"
```

**Verify OpenSBI and early Linux boot directly inside PyMTL3 (`sim_rust`, `sim_cpp`, or native Python):**

```bash
# PyMTL3 Rust / Cranelift JIT (sim_rust)
python scripts/boot_linux.py --backend rust_compiled --max-cycles 2000000 --stop-on "Boot HART MEDELEG"

# PyMTL3 In-Process C++17 (sim_cpp)
PYMTL_CPP_BITS=1 python scripts/boot_linux.py --backend cpp_compiled --max-cycles 2000000 --stop-on "Boot HART MEDELEG"

# Native Pure-Python PyMTL3 (DefaultPassGroup; PYMTL_BITS=1 forces pure-Python Bits)
PYMTL_BITS=1 python scripts/boot_linux.py --backend python --max-cycles 200000 --stop-on "OpenSBI"
```

---

## Verified Linux Boot Output

```text
OpenSBI v1.9
Platform Name               : PyMTL3 RV64GC Linux SoC
Boot HART Priv Version      : v1.12
Boot HART Base ISA          : rv64imafdc
...
[    0.000000] Booting Linux on hartid 0
[    0.000000] Linux version 7.3.9-0-lts ...
[    0.000000] Machine model: PyMTL3 RV64GC Linux SoC
[    7.855051] riscv-plic: plic@c000000: mapped 32 interrupts with 1 handlers for 2 contexts.
[    8.862334] 10000000.serial: ttyS0 MMIO:0x0000000010000000 (irq = 12, base_baud = 230400) is a 16550A
[   15.432709] Run /init as init process

========================================================
  Linux booted on PyMTL3 RTL RV64GC Processor Core!
========================================================
Linux (none) 7.3.9-0-lts #1-Alpine SMP PREEMPT_DYNAMIC 2026-12-15 07:12:22 riscv64 Linux
processor	: 0
hart		: 0
isa		: rv64imafdc_zicntr_zicsr_zifencei_zaamo_zalrsc_zca_zcd
mmu		: sv39
...
PYMTL3_LINUX_USERSPACE_OK
[   15.779609] reboot: Power down

=== Simulation Summary (core=fsm, backend=cpp_standalone) ===
  Cycles      : 1,871,702,139
  Retired     : 387,012,378
  Elapsed     : 223.043 s (8.39 Mcycles/s)
  Final PC    : 0xffffffff80736788 (priv=1)
  Poweroff    : True (exit_code=0)
  Stop Match  : False
```

---

## Simulation Backends

| Backend Flag | PyMTL3 Pass / Target | Use Case |
|---|---|---|
| `python` | `DefaultPassGroup` | Pure-Python reference (`PYMTL_BITS=1`), `linetrace`, Value Change Dump (VCD) waveforms |
| `cpp_sim` | `CppSimPassGroup` | In-process C++17 runtime with Python update blocks (requires `PYMTL_CPP_BITS=1`) |
| `cpp_compiled` | `CppCompiledPassGroup` | In-process C++17 compiled RTL (`python_blocks == 0`, requires `PYMTL_CPP_BITS=1`) |
| `rust_sim` | `RustSimPassGroup` | In-process Rust runtime with Python update blocks |
| `rust_compiled` | `RustCompiledPassGroup` | In-process Rust + Cranelift JIT compiled RTL (`python_blocks == 0`, ~7.8 Mcycles/s core) |
| `cpp_standalone` | `sim_cpp` standalone C++17 export | Zero-Python native `-O3` binary (**8.39 Mcycles/s** full Linux boot) |

---

## Repository Layout

```text
pymtl3-rv64gc-core-linux/
├── AGENTS.md                        # Mandatory PyMTL3 RTL & engineering rules
├── LICENSE                          # BSD 3-Clause License
├── THIRD_PARTY_NOTICES.md           # Open-source copyright & license attributions
├── pyproject.toml                   # Python package & pytest configuration
├── rv64gc_linux/
│   ├── rtl/                         # Shared reusable PyMTL3 RTL subunits
│   │   ├── defs.py                  # ISA opcodes, CSRs, traps, Sv39 constants
│   │   ├── alu_mul_div.py           # RV64IM Arithmetic Logic Unit (ALU), multiply & divide
│   │   ├── rvc_decompressor.py      # RV64C 16-bit -> 32-bit decompressor
│   │   ├── fpu.py                   # IEEE-754 binary32/64 Floating-Point Unit (FPU)
│   │   └── tlb.py                   # Sv39 4 KiB + superpage hardware TLB
│   ├── cores/                       # Pluggable RV64GC CPU core implementations
│   │   ├── interface.py             # Standard top-level port contract & validator
│   │   ├── registry.py              # CoreSpec registry (list_cores / create_core)
│   │   └── fsm/                     # Built-in reference non-pipelined FSM core
│   │       └── core.py              # FsmRV64GCCoreRTL (M/S/U + Sv39 PTW)
│   │       # Future cores drop in alongside fsm/ (e.g., pipeline5/, ooo/)
│   ├── soc/                         # Shared QEMU virt-compatible SoC peripherals
│   │   ├── memory_map.py            # Physical memory map & Reset BootROM
│   │   ├── dtb.py                   # Pure-Python FDT v17 Device Tree compiler
│   │   ├── clint.py                 # CLINT (mtime, mtimecmp, msip)
│   │   ├── plic.py                  # SiFive PLIC (31 sources, M/S contexts)
│   │   ├── uart.py                  # NS16550A UART (First-In First-Out (FIFO), Divisor Latch Access Bit (DLAB), loopback)
│   │   └── soc_cl.py                # Core-agnostic PyMTL3 LinuxSoCCL & LinuxSoCSystem
│   └── sim/                         # Shared multi-backend runner & sim_cpp exporter
│       ├── cpp_exporter.py          # Core-agnostic PyMTL3 sim_cpp -> C++17 builder
│       ├── runner.py                # Unified 6-backend simulation API
│       └── cpp_soc/soc_main.cc      # Zero-Python C++17 SoC driver
├── scripts/
│   ├── fetch_linux_images.py        # SHA-256 verified upstream image fetcher
│   └── boot_linux.py                # Command-Line Interface (CLI) runner (--core / --backend)
├── tests/                           # 33-test unit, registry, MMU, 6-backend & Linux suite
└── docs/
    ├── architecture.md              # Microarchitecture, MMU, SoC & design scope
    ├── user_guide.md                # Setup, testing, translation & boot guide
    ├── verification.md              # Test coverage & verified Linux boot report
    └── figures/                     # Publication-grade SVG/PNG architecture figures
```

---

## Documentation

- [Architecture Specification](docs/architecture.md) — ISA coverage, pluggable
  core interface contract, reference FSM core, Sv39 MMU/TLB, QEMU `virt` SoC
  memory map, multi-backend translation flow, and design scope
- [User Guide](docs/user_guide.md) — Prerequisites, setup, fetching upstream
  images, running tests, booting Linux on all 6 backends, standalone C++17
  export, and adding new CPU core implementations
- [Verification Report](docs/verification.md) — Automated test breakdown,
  zero-fallback compilation verification, and full Linux boot results
- [Coding Rules (`AGENTS.md`)](AGENTS.md) — PyMTL3 RTL coding standards,
  architectural rules, and Git workflow

---

## License and Third-Party Attributions

This repository is licensed under the **BSD 3-Clause License** (see
[LICENSE](LICENSE)). Unmodified upstream binaries (OpenSBI, Linux kernel, and
BusyBox) are **not** committed to Git and are downloaded on demand solely for
guest execution. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for full
copyright and license attributions for PyMTL3, OpenSBI, the Linux kernel,
BusyBox, `musl` libc, RISC-V specifications, and UC Berkeley Rocket.
