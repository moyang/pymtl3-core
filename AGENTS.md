# AGENTS.md — Project Coding Rules and Engineering Guidelines

This file defines the mandatory coding conventions, PyMTL3 RTL design rules,
verification standards, documentation expectations, and Git workflow for
`pymtl3-core`. All human contributors and AI coding agents must
follow these rules.

---

## 1. PyMTL3 RTL Coding Style

Follow the Cornell/BRG PyMTL3 RTL style consistently across all hardware modules
in `pymtl3_core/units/` (shared functional units), `pymtl3_core/structures/`
(reusable microarchitectural structures), and `pymtl3_core/cores/` (pluggable
CPU core implementations):

1. **Self Parameter Name**: Always use `s` (not `self`) as the first parameter
   of `construct(s, ...)` and `line_trace(s)` inside `Component` subclasses.
2. **Indentation**: Use **2-space indentation** uniformly across `pymtl3_core/`
   and `tests/` to match upstream PyMTL3 / Cornell BRG conventions.
3. **Naming Convention**: Drop the `RTL` suffix on `pymtl3_core` filenames and
   module/class names (RTL is the default; keep `FL`/`CL` suffixes for
   functional/cycle-level models and upstream `pymtl3` stdlib names). Co-locate
   unit tests under a `test/` directory next to each design.
4. **Explicit Bitwidths Everywhere**:
   - Always declare ports and wires with explicit PyMTL3 types (`Bits1`,
     `Bits2`, `Bits3`, `Bits4`, `Bits5`, `Bits12`, `Bits16`, `Bits32`,
     `Bits64`, `mk_bits(N)`).
   - Always use sized literals (`b1(0)`, `b5(0)`, `b64(0)`, `BitsN(...)`)
     inside `@update` and `@update_ff` blocks. Never rely on untyped Python
     integers inside RTL blocks.
   - Always use `zext`, `sext`, `trunc`, and `concat` for width conversions.
5. **Assignment Operators**:
   - Use `@=` exclusively inside `@update` (combinational) blocks.
   - Use `<<=` exclusively inside `@update_ff` (sequential) blocks.
   - Use `//=` exclusively in `construct()` for structural port/wire
     connections.
6. **Synthesizable, Native-Translatable RTL Subset (Zero Fallback Rule)**:
   - Every `@update` and `@update_ff` block in `pymtl3_core/units/`,
     `pymtl3_core/structures/`, and `pymtl3_core/cores/` MUST compile with
     **zero Python fallback blocks** (`python_blocks == 0`) under both
     `pymtl3.passes.sim_cpp.CppCompiledPassGroup` and
     `pymtl3.passes.sim_rust.RustCompiledPassGroup`, translate cleanly via
     `VerilogTranslationPass`, and simulate cleanly under `DefaultPassGroup`.
   - Keep all internal RTL arithmetic operands `<= 64` bits (decompose wider
     math such as 64x64 high-half multiplication into 32x32 partial products)
     so C++17, Rust/Cranelift JIT, and SystemVerilog backends all generate
     fast, native 64-bit machine code.
   - Never call arbitrary Python functions, allocate Python lists/dicts,
     mutate plain Python attributes, or use `print()` inside `@update` or
     `@update_ff` blocks.
   - Avoid combinational cycles across submodules.
   - Assign default values to every output/wire written in an `@update` block
     at the top of the block to prevent unintended latches.
7. **Clear Interface Naming & Alignment**:
   - Align port/wire declarations cleanly (`=`, `@=`, `<<=`, `//=`) where it
     improves scanability.
   - Implement `line_trace(s)` on top-level and major RTL components for
     cycle-level debugging.
8. **Single Source of Truth for Constants & Core Interface Contract**:
   - Define all ISA opcodes, ALU/FPU operation codes, CSR addresses, trap
     cause encodings, privilege mode values, and Sv39 PTE bitfields in
     `pymtl3_core/isa/defs.py` (re-exported via `pymtl3_core.isa`).
   - Define all SoC physical memory map addresses and IRQ numbers in
     `pymtl3_core/soc/memory_map.py`.
   - Place reusable functional units (`IntAluMulDiv`, `RvcDecomp`, `InstDecode`,
     `ImmGen`, `Fpu`, `AmoAlu`, `LoadAlign`/`StoreAlign`/`AddrAlignCheck`,
     `IntRegFile`/`FpRegFile`, `Sv39Tlb`, `Sv39PermCheck`, `Sv39Ptw`, `CsrFile`)
     in `pymtl3_core/units/`, microarchitectural structures (`BranchPred`,
     `L1ICache`, `FetchQueue`, `RenameTable`, `ReorderBuffer`, `StoreQueue`,
     `IssueQueue`) in `pymtl3_core/structures/`, and each distinct CPU core
     microarchitecture grouped by XLEN in `pymtl3_core/cores/<xlen>/<name>/`
     (e.g., `pymtl3_core/cores/rv64/{fsm,inorder,ooo}/`).
   - Every CPU core MUST conform to the acyclic `val`/`rdy` 20-port contract
     validated by `pymtl3_core/cores/interface.py` (`imem`, `dmem`, `mngr2proc`,
     `proc2mngr`, `core_id`, `reset_pc`, `mtime`, `meip`, `seip`, `mtip`,
     `msip`, `commit_inst`, `commit_pc`, `commit_inst_bits`, `pc_out`,
     `priv_out`, `minstret_out`, `mcycle_out`, `stats_en`, `halted`) and be
     registered in `pymtl3_core/cores/registry.py` (or via `pymtl3_core.cores`
     `entry_points`) so it automatically shares the SoC, all 6 simulation
     backends, CLI tools, and the parametrized verification suite
     (`pytest --core <name>`).

---

## 2. Architectural & Hardware Semantics Rules

1. **Strict RISC-V Specification Compliance**:
   - Conform to the RISC-V Unprivileged ISA (RV64IMAFDC + Zicsr + Zifencei)
     and RISC-V Privileged Architecture v1.12 (Machine, Supervisor, and User
     modes, Sv39 virtual memory, trap delegation, and standard CSRs).
   - Never add software hacks or magic bypasses inside the RTL core to "fake"
     Linux boot. All privilege transitions, Sv39 page-table walks, TLB
     flushes (`SFENCE.VMA`), traps, interrupts, and atomics (`LR`/`SC`/`AMO`)
     must execute in genuine PyMTL3 RTL.
2. **Standard Platform Interfaces**:
   - Use the standard QEMU `virt`-compatible physical memory map (BootROM,
     SiFive Test Finisher, CLINT, SiFive PLIC, NS16550A UART, DRAM) and a
     valid Flattened Device Tree (FDT v17) so unmodified upstream OpenSBI and
     upstream Linux kernels boot without kernel patches.
3. **Bit-Exact Multi-Backend Parity**:
   - Any RTL change MUST produce identical cycle-by-cycle architectural
     state and console output across:
     - Pure Python PyMTL3 (`DefaultPassGroup`)
     - PyMTL3 C++17 simulation (`CppSimPassGroup`, `CppCompiledPassGroup`, and
       standalone `sim_cpp` C++17 translation)
     - PyMTL3 Rust simulation (`RustSimPassGroup` and `RustCompiledPassGroup`)

---

## 3. Testing & Verification Standards

1. **Unit Tests First**: Every RTL unit in `pymtl3_core/units/`, every
   structure in `pymtl3_core/structures/`, every core in `pymtl3_core/cores/`
   (via `BaseProcTests`), and every SoC peripheral (`CLINT`, `PLIC`,
   `NS16550A UART`, `DTB`) must have dedicated co-located unit tests covering
   normal cases, architectural corner cases, and zero-fallback compilation.
2. **Privileged & MMU Verification**: Test M/S/U transitions, CSR privilege
   and read-only enforcement, trap delegation (`medeleg`/`mideleg`), Sv39
   4 KiB / 2 MiB / 1 GiB translations, page faults (fetch/load/store, U/S
   `SUM`/`MXR`, A/D bits, misaligned superpages, non-canonical addresses),
   page-straddling 32-bit RVC instructions, lazy FPU trapping (`mstatus.FS`),
   unaligned memory accesses, `LR`/`SC`/`AMO` atomics, `WFI`, and interrupts.
3. **Multi-Backend Differential Tests**: Run the micro-OS and ISA suites
   across `DefaultPassGroup`, `CppCompiledPassGroup`, `RustCompiledPassGroup`,
   and the standalone `sim_cpp` C++17 binary and assert bit-exact agreement.
4. **End-to-End Real Linux Boot**: Verify real upstream OpenSBI + Linux
   kernel + initramfs boot on the `sim_cpp`-translated core, and cross-check
   early boot cycles against native PyMTL3 and `sim_rust`.

---

## 4. Documentation & External Readability

1. Every code change must keep `README.md`, `docs/architecture.md`,
   `docs/user_guide.md`, and `docs/verification.md` accurate and synchronized
   with the code.
2. Spell out abbreviations and acronyms at first use in documentation so
   external readers can understand the repository without prior context.
3. Technical architecture diagrams must be clean, publication-grade SVG/PNG
   figures stored under `docs/figures/`.

---

## 5. Open-Source Licensing & Copyright Compliance

1. Respect the copyright and license terms of every referenced or external
   open-source project. Record attributions in `THIRD_PARTY_NOTICES.md`.
2. Never commit large third-party binary images (OpenSBI, Linux kernels,
   BusyBox rootfs archives) into Git; fetch and assemble them reproducibly
   via `scripts/fetch_linux_images.py` into `.cache/` or `images/` (which
   are gitignored) while clearly displaying upstream project licenses.
3. When adapting reference PyMTL3 RTL components from prior work, retain
   accurate author and license attribution.

---

## 6. Git Workflow & Commit Hygiene

1. **Check Local & Remote History Before Editing AND Before Pushing**:
   - The two GitHub remotes are intentionally separate standalone repositories
     with different visibility:
     - `origin`: `git@github.com:moyang/pymtl3-core.git` (**public**)
     - `upstream`: `git@github.com:pymtl/pymtl3-core.git` (**private**; cannot
       be linked via GitHub fork because forks of private repos cannot be
       public).
   - Before starting work AND again immediately before pushing, run
     `git status`, `git fetch --all`, and inspect remote commits across **both**
     configured remotes:
     ```bash
     git fetch --all
     git log --oneline HEAD..origin/main
     git log --oneline HEAD..upstream/main
     ```
   - Whenever other contributors push updates to `upstream`
     (`pymtl/pymtl3-core`), cleanly integrate those commits into local `main`
     (fast-forward, rebase, or merge), re-run the test suite, and **sync them
     to `origin` (`moyang/pymtl3-core`) as well** so the public repository
     stays up to date with `upstream`. Never force-push over collaborator
     commits.
2. **Small, Focused, Logically Coherent Commits**: Divide work into clean,
   atomic commits (e.g., scaffolding, RTL subunits, core RTL, SoC
   peripherals, simulation/export runners, tests, documentation) with clear,
   descriptive commit messages explaining *what* changed and *why*.
3. **Never Commit Generated Artifacts**: Build outputs (`build/`, `images/`,
   `*.so`, `*.o`, `__pycache__/`, `.pytest_cache/`) must stay gitignored.
4. **Review Before Push & Always Keep Both GitHub Remotes Synchronized**:
   - Pass both an independent code review and a documentation review, resolve
     findings, and re-run the test suite.
   - Always push synchronized commits to **both** remotes so personal and
     organization repositories stay identical:
     ```bash
     git push origin main && git push upstream main
     ```
