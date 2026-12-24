# ECE 4750 / Batten-Style Line Tracing Guide

All four built-in RV64GC / RV64GCV processor cores (`FsmProc`, `InOrderProc`,
`OooProc`, `HpOooProc`) implement **Christopher Batten / Cornell ECE 4750–style
line tracing** via `Component.line_trace()` backed by the RV64GC disassembler
in [`pymtl3_core/isa/disasm.py`](../pymtl3_core/isa/disasm.py). (See
[`HpOooProc` README §7](../pymtl3_core/cores/rv64/hp_ooo/README.md#7-line-trace-format-hpoooprocline_trace)
for `HpOooProc`'s 10-wide + 512-bit RVV 1.0 line-trace format.)

---

## 1. Design Principles (ECE 4750 Conventions)

A line trace acts as a **text-based waveform** turned sideways — one line per
clock cycle, optimized for scanning dataflow, stalls, squashes, and
microarchitectural bottlenecks without opening a GUI waveform viewer:

1. **One line = one clock cycle, strictly fixed column widths**: Vertical `|`
   stage boundaries never shift across cycles.
2. **Zero per-cycle `key=value` labels**: Columns are purely positional
   (documented once in a header), maximizing information density.
3. **Left-to-right dataflow & diagonal reading**:
   `mngr2proc > [processor pipeline stages] > proc2mngr`, so instructions
   progress cleanly down-and-right across cycles.
4. **Tapering detail ("tiny disassembly")**: Full detail appears only at the
   front (`F`: 8-hex PC; `D`: full disassembled assembly for scalar pipelines,
   or `W` 4-char mnemonics for superscalar dispatch) and tapers to fixed
   4-character mnemonics (`ld  `, `add `, `addi`, `mul `, `bne `, `fdiv`) in
   downstream execution and commit stages.
5. **Uniform control symbols**:

| Symbol | Stream Interface (`val`/`rdy`) | Pipeline / Execution Stage | ROB Strip (head → tail) |
| :---: | :--- | :--- | :--- |
| `' '` *(blank)* | `!val && rdy` (ready, no msg) | Empty / bubble (`!val`) | Empty ROB slot |
| `'#'` | `val && !rdy` (backpressure stall) | Stalled (`stall_*` or busy multi-cycle unit) | — |
| `'~'` | — | Squashed (branch misprediction or trap flush) | — |
| `'.'` | `!val && !rdy` (idle) | — | In-flight instruction (pending completion) |
| `'*'` | — | `ld*` / `st*` / `fp*` completion beat | Completed out-of-order (ready to retire at head) |
| `'+'` | — | — | More than 16 ROB entries occupied (`rob_cnt > 16`) |

---

## 2. Enabling Line Traces

### Via `pytest` (Unit & Instruction Tests)

Just like Cornell ECE 4750 labs, pass `-s` (or `-s --linetrace`) to any test
using `ProcTestHarness` / `BaseProcTests`:

```bash
pytest pymtl3_core/cores/rv64/ooo/test/OooProc_test.py -k "test_csr and basic" -s
```

### Programmatically with `ProcTestHarness`

```python
from pymtl3 import DefaultPassGroup
from pymtl3_core.cores import OooProc
from pymtl3_core.isa import assemble
from pymtl3_core.test_utils import ProcTestHarness

img = assemble( asm_code, text_addr=0x200, data_addr=0x2000 )
th  = ProcTestHarness( OooProc, mem_latency=6, reset_pc=0x200 )
th.elaborate()
th.load( img )
th.apply( DefaultPassGroup( linetrace=True ) )
th.sim_reset()
while not th.done():
  th.sim_tick()
```

---

## 3. Side-by-Side Comparison Across All Three Cores

All three live traces below execute the **exact same RV64GC program** with
`mem_latency = 6` (simulating a 6-cycle data/instruction memory access) and
show the second loop iteration (warm caches on `InOrderProc` and `OooProc`):

```asm
.text
  la   x1, data_buf
  addi x2, x0, 10
  addi x3, x0, 2
loop:
  ld   x5, 0(x1)          # Slow 6-cycle load
  add  x6, x5, x2         # Depends on slow load x5
  addi x7, x2, 1          # Independent ALU chain
  addi x8, x2, 2          # Independent ALU chain
  mul  x9, x7, x8         # Depends on x7, x8
  add  x10, x9, x7        # Depends on x9, x7
  add  x11, x6, x10       # Joins slow load + fast ALU chain
  addi x3, x3, -1         # Independent loop counter
  bne  x3, x0, loop
  csrw proc2mngr, x11 > 195
__halt:
  j __halt

.data
data_buf:
  .dword 42
```

| Core | Total Cycles (2 iterations, `mem_latency=6`) | Iteration-2 Span |
| :--- | :---: | :---: |
| `FsmProc` | 134 cycles | 57 cycles (`c76`–`c132`) |
| `InOrderProc` | 80 cycles | 19 cycles (`c60`–`c78`) |
| `OooProc` (`W=5`) | **72 cycles** | **12 cycles (`c59`–`c70`)** |

---

### 3.1 `FsmProc` — Multi-Cycle FSM (`[(ST)PC|disasm]`)

State tags mirror ECE 4750 Lab 3 FSM traces: `(FC)` Fetch Check, `(FW)` Fetch
Wait, `(EX)` Execute, `(LX)` LSU Translate, `(MW)` Memory Wait.

```text
cyc  mngr2proc        > [(ST)PC      |disasm                ] > proc2mngr
---- ----------------   -------------------------------------   ----------------
 76: .                > [(FC)00000210|                      ] >                 
 77: .                > [(FW)00000210|#                     ] >                 
 ...                                 (6-cycle imem fill into 8B ibuf)
 82: .                > [(FW)00000210|#                     ] >                 
 83: .                > [(EX)00000210|ld x5, 0(x1)          ] >                 
 84: .                > [(LX)00000210|ld x5, 0(x1)          ] >                 
 85: .                > [(MW)00000210|#                     ] >                 
 ...                                 (6-cycle dmem load wait)
 90: .                > [(MW)00000210|#                     ] >                 
 91: .                > [(FC)00000214|                      ] >                 
 92: .                > [(EX)00000214|add x6, x5, x2        ] >                 
 93: .                > [(FC)00000218|                      ] >                 
 94: .                > [(FW)00000218|#                     ] >                 
 ...
100: .                > [(EX)00000218|addi x7, x2, 1        ] >                 
101: .                > [(FC)0000021c|                      ] >                 
102: .                > [(EX)0000021c|addi x8, x2, 2        ] >                 
...
130: .                > [(EX)00000230|bne x3, x0, -32       ] >                 
131: .                > [(FC)00000234|                      ] >                 
132: .                > [(EX)00000234|csrw proc2mngr, x11   ] > 00000000000000c3
```

**What to notice:**
- Every second 32-bit instruction (`0x214`, `0x21c`, `0x234`) hits the 8-byte
  instruction fetch buffer (`ibuf`) with zero `(FW)` wait cycles.
- Every instruction runs strictly sequentially; `ld` blocks the entire core in
  `(MW)#` for 6 cycles before `0x214` can even fetch.

---

### 3.2 `InOrderProc` — 5-Stage Pipeline (`[F|D|X|M|W]`)

Matches the classic ECE 4750 Lab 2 5-stage trace (`F`: 8-hex PC, `D`: full
disassembly, `X`/`M`/`W`: 4-char tiny mnemonics):

```text
cyc  mngr2proc        > [F       |D                     |X   |M   |W   ] > proc2mngr
---- ----------------   ------------------------------------------------   ----------------
 57: .                > [00000234|bne x3, x0, -32       |    |    |    ] >                 
 58: .                > [~       |~                     |bne |    |    ] >                 
 59: .                > [00000210|                      |    |bne |    ] >                 
 60: .                > [00000214|ld x5, 0(x1)          |    |    |bne ] >                 
 61: .                > [#       |#                     |ld  |    |    ] >                 
 62: .                > [00000218|add x6, x5, x2        |    |ld  |    ] >                 
 63: .                > [#       |#                     |#   |    |#   ] >                 
 64: .                > [#       |#                     |#   |    |#   ] >                 
 65: .                > [#       |#                     |#   |    |#   ] >                 
 66: .                > [#       |#                     |#   |    |#   ] >                 
 67: .                > [#       |#                     |#   |    |#   ] >                 
 68: .                > [0000021c|addi x7, x2, 1        |add |    |ld  ] >                 
 69: .                > [00000220|addi x8, x2, 2        |addi|add |    ] >                 
 70: .                > [00000224|mul x9, x7, x8        |addi|addi|add ] >                 
 71: .                > [00000228|add x10, x9, x7       |mul |addi|addi] >                 
 72: .                > [0000022c|add x11, x6, x10      |add |mul |addi] >                 
 73: .                > [00000230|addi x3, x3, -1       |add |add |mul ] >                 
 74: .                > [00000234|bne x3, x0, -32       |addi|add |add ] >                 
 75: .                > [#       |#                     |bne |addi|add ] >                 
 76: .                > [#       |#                     |    |bne |addi] >                 
 77: .                > [#       |#                     |    |    |bne ] >                 
 78: .                > [#       |csrw proc2mngr, x11   |    |    |    ] > 00000000000000c3
```

**What to notice:**
- **c58:** Taken branch mispredict in `X` cleanly squashes (`~`) `F` and `D`.
- **c61:** 1-cycle load-use interlock (`#` in `F`/`D`) while `ld` computes its
  address in `X`.
- **c63–c67:** All stages stall (`#`) waiting for `ld` to return in `W`,
  preventing younger independent instructions (`addi x7`, `addi x8`, `mul x9`)
  from making progress.
- **c68–c74:** Once `ld` returns and bypasses `x5` to `add`, instructions march
  diagonally at 1.0 IPC with full EX/MEM/WB forwarding (`addi → addi → mul → add → add → addi → bne`).
- **c75–c78:** Serializing `csrw proc2mngr, x11` stalls (`#`) in `D` until
  `X`/`M`/`W` drain, then sends `0x00000000000000c3` (`195`) on `proc2mngr`.

---

### 3.3 `OooProc` — Superscalar IO2L (`[F|D|X:ALU|M|F|ROB|C]`)

Follows Batten's ECE 4750 Topic 7 **IO2L** (In-order front-end, Out-of-order
issue & completion, Late in-order commit via ROB) extended to superscalar width
`W` (default `W = 5`):

- **F** (`8` chars): Fetch PC, `#` stall, `~` mispredict/trap squash
- **D** (`5W-1` chars): Up to `W` tiny mnemonics dispatched from `F2D`
- **X: ALU** (`5W-1` chars): `W` parallel ALU/Branch/MulDiv issue lanes
- **M** (`4` chars): Out-of-order LSU (`ld`/`sd`, `#` waiting, `ld*`/`st*` response)
- **F** (`4` chars): Out-of-order FPU (`fadd`/`fdiv`, `#` iterative busy, `fp*` done)
- **ROB** (`16` chars): Occupancy strip from ROB head → tail (`.` pending, `*` completed out-of-order)
- **C** (`5W-1` chars): Up to `W` tiny mnemonics retiring in-order from ROB head

```text
cyc  mngr2proc        > [F       |D (dispatch)            |X: ALU (5-wide)        |M   |F   |ROB (head->tail)|C (commit)              ] > proc2mngr
---- ----------------   ----------------------------------------------------------------------------------------------------------------   ----------------
 56: .                > [00000238|bne                     |                        |    |    |                |                        ] >                 
 57: .                > [~       |~                       |bne                     |    |    |.               |                        ] >                 
 58: .                > [00000210|                        |                        |    |    |*               |bne                     ] >                 
 59: .                > [00000224|ld   add  addi addi mul |                        |    |    |                |                        ] >                 
 60: .                > [00000238|add  add  addi bne      |addi addi               |ld  |    |.....           |                        ] >                 
 61: .                > [#       |#                       |mul  addi               |#   |    |..**.....       |                        ] >                 
 62: .                > [#       |#                       |add  bne                |#   |    |..***..*.       |                        ] >                 
 63: .                > [#       |#                       |                        |#   |    |..****.**       |                        ] >                 
 64: .                > [#       |#                       |                        |#   |    |..****.**       |                        ] >                 
 65: .                > [#       |#                       |                        |#   |    |..****.**       |                        ] >                 
 66: .                > [#       |#                       |                        |ld* |    |..****.**       |                        ] >                 
 67: .                > [#       |#                       |add                     |    |    |*.****.**       |ld                      ] >                 
 68: .                > [#       |#                       |add                     |    |    |*****.**        |add  addi addi mul  add ] >                 
 69: .                > [#       |#                       |                        |    |    |***             |add  addi bne           ] >                 
 70: .                > [00000238|csrw                    |                        |    |    |                |csrw                    ] > 00000000000000c3
```

**What to notice:**
- **c57:** Branch misprediction squash (`~` in `F` and `D`) while `bne` resolves in `X`.
- **c59–c60:** 5-wide superscalar dispatch (`ld add addi addi mul`, then `add add addi bne`).
- **c60–c66:** `ld` launches on `M` and waits (`#`), while **younger independent instructions overtake it out-of-order** on `X: ALU` (`addi addi` → `mul addi` → `add bne`). Watch the ROB strip light up out-of-order behind the pending head load: `.....` → `..**.....` → `..***..*.` → `..****.**`.
- **c67–c69:** `ld*` returns (`*.****.**`), retires (`ld`), wakes `add`, and triggers a **5-wide superscalar commit burst** (`add addi addi mul add`), followed by `add addi bne`.

---

## 4. Advanced OOO Trace: `fdiv.d` Overlap, Partial Squash, & Register Renaming

This 2-iteration loop overlaps a **56-cycle iterative `fdiv.d`** with
independent integer ALU instructions, exercising **eager partial branch
misprediction recovery** and **WAR/WAW register renaming** across two
simultaneous loop iterations:

```asm
loop:
  fdiv.d f3, f1, f2       # 56-cycle iterative IEEE-754 double divide
  addi   x4, x0, 10       # Independent ALU ops (renamed across iterations)
  addi   x5, x0, 20
  mul    x6, x4, x5
  add    x7, x6, x4
  addi   x10, x10, -1
  bne    x10, x0, loop
  fmv.x.d x8, f3
  csrw   proc2mngr, x8 > 0x4014000000000000   # 5.0 = 10.0 / 2.0
  csrw   proc2mngr, x7 > 210
```

```text
cyc  mngr2proc        > [F       |D (dispatch)            |X: ALU (5-wide)        |M   |F   |ROB (head->tail)|C (commit)              ] > proc2mngr
---- ----------------   ----------------------------------------------------------------------------------------------------------------   ----------------
 30: .                > [~       |~                       |bne                     |    |#   |.*****..        |                        ] >                 
 31: .                > [00000220|                        |                        |    |#   |.******         |                        ] >                 
 32: .                > [00000234|fdiv addi addi mul  add |                        |    |#   |.******         |                        ] >                 
 33: .                > [00000240|addi bne  fmv           |addi addi               |    |#   |.******.....    |                        ] >                 
 34: .                > [00000240|                        |mul  addi               |    |#   |.******.**..... |                        ] >                 
 35: .                > [#       |                        |add  bne                |    |#   |.******.***.*.. |                        ] >                 
 36: .                > [#       |#                       |                        |    |#   |.******.******. |                        ] >                 
 ...                                 (Iteration 1 fdiv.d finishes on c78; 2 iterations live in ROB!)
 78: .                > [#       |#                       |                        |    |fp* |.******.******. |                        ] >                 
 79: .                > [#       |#                       |                        |    |fdiv|*******.******. |fdiv addi addi mul  add ] >                 
 80: .                > [#       |#                       |                        |    |#   |**.******.      |addi bne                ] >                 
 ...                                 (Iteration 2 fdiv.d finishes on c136)
136: .                > [#       |#                       |                        |    |fp* |.******.        |                        ] >                 
137: .                > [#       |#                       |                        |    |fmv |*******.        |fdiv addi addi mul  add ] >                 
138: .                > [#       |#                       |                        |    |    |***             |addi bne  fmv           ] >                 
139: .                > [00000248|csrw                    |                        |    |    |                |csrw                    ] > 4014000000000000
140: .                > [00000244|                        |                        |    |    |                |                        ] >                 
141: .                > [00000248|csrw                    |                        |    |    |                |csrw                    ] > 00000000000000d2
```

**What to notice:**
- **c30–c31 (Eager partial squash):** `bne` mispredicts in `X`, squashing `F`/`D`
  (`~`) and discarding **only** the wrong-path `fmv` behind it (`.*****..` → `.******`),
  while Iteration 1's older `fdiv.d` keeps running uninterrupted on the FPU (`#`).
- **c32–c36 (Cross-iteration renaming):** Iteration 2 dispatches (`fdiv addi addi mul add`,
  `addi bne fmv`), renames `f3`/`x4`–`x7` to fresh ROB tags, and completes all of
  Iteration 2's ALU + branch instructions out-of-order while Iteration 1's `fdiv.d`
  is still busy — producing the iconic two-iteration ROB strip `.******.******.`.
- **c78–c80 (Back-to-back FPU + 5-wide commit):** As soon as Iteration 1's `fdiv.d`
  signals `fp*`, Iteration 2's `fdiv.d` launches on the very next cycle (`c79`)
  while Iteration 1 drains 5 instructions at once (`fdiv addi addi mul add`),
  followed by `addi bne` on `c80`.
