# anneq

Adaptive channel equalisation with neural networks: a 1995 BEng final-year project, recovered from its paper report and rebuilt 30 years later.

The project compared an [LMS](#glossary)/[ADALINE](#glossary) [equaliser](#glossary) with three neural equalisers: a backprop multilayer perceptron, a recurrent network trained by [RTRL](#glossary), and an [RBF](#glossary) network. It used simulated data channels, including a telephone line. Its conclusion was qualified, not a rejection: networks of a practical size, trainable on 1995 hardware within a modem's preamble, gave no worthwhile gain over LMS, and the hardware to run them didn't yet exist.

This revisit, done in 2026, had two purposes:

- to exercise the current [AI](#glossary) toolset on a real project, given 30 years of progress: both the Python machine-learning libraries and AI-assisted coding;
- to find the bug the author had always suspected was there. It was found: the recurrent network's feedback was never connected ([#10](https://github.com/teknoplop/anneq/issues/10)).

### How long it took

| | 1994–95 | 2026 |
|---|---|---|
| Wall-clock time | About 10 months, alongside final-year lectures | 3 days (30 October – 1 November) |
| Hands-on time | Most of 8 months | About 6½ hours of interactive sessions |
| Compute | Overnight runs on 16–20 lab PCs (486s), 17:00 to 07:00 | About 5 hours of AI agents working in parallel in the background, and minutes of simulation on an Apple M4 Mac mini |

In 2026 the recovery, rebuilding, debugging, simulation and rewriting (including this README and the new versions of the report) were done by Claude Code (Anthropic's Claude Opus 5.5 model) working under the author's direction. The author's time went mostly on curating the repository: reviewing results and wording, correcting the verdicts, and keeping personal details out of the history. The timings come from the session logs. They cover time spent working in the sessions, not the physical scanning or floppy reading.

This repo holds the recovered report, the 1995 code, rebuilds of it on [DOS](#glossary), macOS and Python, a list of the bugs the rebuilds found, a 2026 redo of the study, and an [FPGA](#glossary) experiment.

## Findings

- **The rebuilds reproduce the report.** The original C, built natively, in Python and as 16-bit DOS executables under DOSBox-X, gives the same results across all builds and matches the report's figures (for example Fig 5.5: 3.42e-3 against ~3.5e-3 at 10 dB). See [results/RESULTS.md](results/RESULTS.md).
- **The code had bugs that biased the comparison against the networks.** The recurrent network's feedback was never connected, the training preamble repeated a 31-bit sequence, and there are others. With all fixes, the recurrent network beats the ADALINE on the telephone channel above 10 dB, but at about 30× the training computation, so the report's "practically sized network" conclusion stands. See issues #10–#19, [results/RESULTS_FIXED.md](results/RESULTS_FIXED.md) and the corrected edition `docs/report_1995_corrected.docx`.
- **The code is the author's own.** A comparison with the code disk from Welstead's *Neural Network and Fuzzy Logic Applications in C/C++* (1994) found no shared code. See [results/WELSTEAD.md](results/WELSTEAD.md).
- **Under the 1995 constraints, the 2026 answer is the same.** The project studied *adaptive* equalisers, which learn each call's line from its bounded preamble within a modem's budget; on that problem [RLS](#glossary) and the [DFE](#glossary) still win. Trained in advance, a different design that needs training resources 1995 didn't have, networks beat linear equalisers on short and non-linear channels, but the DFE still wins on the telephone line. See [docs/report_2026.md](docs/report_2026.md).
- **A stricter language would have caught 3 of the 9 code bugs outright** and made 2 more hard to write, including the suspected #10; the rest are algorithm or design errors. See [results/LANGUAGE.md](results/LANGUAGE.md).
- **On worn ZX Spectrum tapes, the RLS equaliser recovers blocks a standard decoder loses.** Trained on each block's pilot tone and then on its own bit decisions, it brings back 23 blocks that fail without it, 16 of them 6–49 KB; the DFE never beats it. What breaks these loads is dropouts, not intersymbol interference. See [Tape decoding](#tape-decoding) and [results/tape/RESULTS.md](results/tape/RESULTS.md).
- **A small FPGA trains the network about 500× faster than a 486**, but slower than one core of a modern [CPU](#glossary). See [gateware/RESULTS.md](gateware/RESULTS.md).

## The bug fixes in pictures

The recurrent network's feedback was never connected ([#10](https://github.com/teknoplop/anneq/issues/10)). Fixing it and re-tuning the learning rate takes the RNN past the ADALINE on the telephone channel above 10 dB. The RTRL fix (#11) turned out only to rescale the learning rate ([isolation run](results/RNN_ISOLATION.md)):

![Impact of #10 on the telephone channel](results/issue10.png)

The other two networks had no bug in their training, so the fixes barely move them. The RBF curves are unchanged; the backprop differences are trial-to-trial spread over only 20 trials (one trial stuck in a poor minimum lifts the random-preamble curve above 14 dB):

![RBF and backprop with and without the fixes](results/other_nets.png)

## Layout

Naming in `src/`: `borland/` is the 1995 code; `anneq_*` and `clang/anneq/` are 2026 ports of it; files with no prefix are new 2026 code.

| Path | Contents |
|---|---|
| `docs/` | The scanned report (`report_scan.pdf`, names covered), [OCR](#glossary) text of the 82-page report in reading order (`report_text.md`), a concise rewrite with summaries (`report_rewrite.md`), the Word rebuilds of the report (`report_1995/`, `report_1995*.docx`) and the 2026 study's report (`report_2026.md`) |
| `src/borland/` | The 14 source files from the report's listing, verbatim (LMS, [RNN](#glossary), [BPBC](#glossary) backprop, [RB](#glossary)) |
| `src/openwatcom/` | Open Watcom build of the 1995 code for DOSBox-X, and the Borland compatibility shims the clang builds share |
| `src/clang/` | Native clang builds of all four programs, original and with fixes; sanitiser runs |
| `src/clang/anneq/` | C++23 port of all four programs, readable side by side with `src/borland/` (std::print, vectors, ranges, named bias/feedback inputs instead of +1 offsets); all fixes by default, `EQ_FIX` / `EQ_NOFIX` as the Python; byte-exact with the C builds and `anneq_fixed.py` (`src/tools/check_cpp.py`) |
| `src/anneq_orig.py` | Line-for-line Python port of all four programs (`anneq_orig.py LMS TEST`); matches the C bit for bit |
| `src/anneq_fixed.py` | The four programs with the bugs of issues #10–#18 fixed (all by default; `EQ_FIX` / `EQ_NOFIX` select) |
| `src/anneq_numpy.py` | Fast vectorised ADALINE/LMS (not bit-exact); one Fig 5.4 curve comes from it |
| `src/anneq.py` | The four simulators as idiomatic Python 3.15 (numpy/scipy, dataclasses, one CLI: `uv run src/anneq.py {lms,rnn,rbf,bp} --channel ch1 --snr 10`): the 1995 algorithms with the bugs fixed, checked statistically against `anneq_fixed.py` (`results/pythonic/compare.md`, tests in `src/tests/`) |
| `src/*.py`, no prefix | New 2026 code: the study redone as a 2026 undergraduate would (`channels`, `data`, `linear`, `neural`, `trellis`, `metrics`, `experiments`): PyTorch, RLS/DFE/Viterbi baselines. Tests in `src/tests/` |
| `src/tapeeq/` | 2026 tape decoder: ZX Spectrum tape WAV → adaptive equaliser → pulse-width slicer → TAP/TZX (see [Tape decoding](#tape-decoding)); tests in `src/tests/test_tapeeq.py` |
| `src/fixes/` | One patch per C bug fix (#10–#13, #17), each with its explanation and issue link; the clang build applies them with `patch` |
| `src/tools/` | Extract the listing, prepare it for modern compilers, apply bug fixes, check the Python ports against the C |
| `scenarios/` | Scripts that run the report's scenarios on every build, compare and plot them; the 2026 study's run/plot scripts and config |
| `results/` | All outputs and write-ups: `rebuild/`, `fixed/`, `pythonic/`, `dos/`, `y2026/`, `fpga/`, and `RESULTS.md`, `RESULTS_FIXED.md`, `WELSTEAD.md` |
| `gateware/` | Fixed-point backprop engine for an Icepi Zero ([ECP5](#glossary)-25F) board; Verilog, C reference model, notes (`RESULTS.md`) |
| `vendor/` | Icepi Zero board files (submodule) |

[PROGRESS.md](PROGRESS.md) logs how each part was built and run.

## Quick start

### Rebuilt 1995 programs and scenarios

The programs read their settings from `*_CON.TXT` files next to the executable and write results such as `ERRORS.TXT`, `BER.TXT` and `FAIL.TXT`; `scenarios/run_scenarios.py` writes these for each job.

```bash
make -C src/clang all fixed
uv run --no-project --with numpy --with matplotlib python scenarios/run_scenarios.py
make -C src/clang variants && uv run --no-project python src/tools/check_pyport.py   # Python ports vs C, byte for byte
make -C src/clang/anneq && uv run --no-project python src/tools/check_cpp.py      # C++ port vs C and Python, byte for byte
```

The Python ports run the same way, in a folder holding the config files: `python src/anneq_orig.py LMS TEST` (or `RNN`, `RB`, `BPBC`), and `src/anneq_fixed.py` for the corrected programs (`scenarios/run_fixed.py` reruns the scenarios with it).

`scenarios/run_dos.py` runs the DOS builds under DOSBox-X; build them first with `src/openwatcom/build.sh`, which needs Open Watcom.

### 2026 study

```bash
uv run --extra test pytest -q
uv run scenarios/run_y2026.py all --jobs 8
uv run scenarios/plot_y2026.py
```

### FPGA

`gateware/run_mini.sh` rebuilds the bitstream with Yosys and nextpnr, checks it against the C model in Verilator, and reruns the board measurements.

## Tape decoding

A second channel for the same question: audio recordings of ZX Spectrum game tapes, many of
them worn ([#26](https://github.com/teknoplop/anneq/issues/26)). The Spectrum saves each block
as a square wave: a pilot tone of 2168 T half-pulses (about 807 Hz; T = 1/3.5 MHz) for 2 to
5 seconds, two short sync pulses, then each bit as two half-pulses of 855 T for a 0 or 1710 T
for a 1, and an XOR parity byte at the end. The tape smears it: the head loses the highs,
the AC coupling makes the baseline droop under long pulses, wow moves the timing, and
dropouts cut the level for a few milliseconds. The pilot is a long known preamble, as in a
modem, and the parity byte shows whether each block came back.

`src/tapeeq/` decodes a recording in four stages:

1. **Slicer** (`slicer.py`): a Schmitt trigger with sub-sample edge times; pilot, sync and
   bits found as the ROM's loader finds them, at the tape speed measured on each pilot. When
   a header gives the next block's length, the reader keeps going through dropouts. If the
   ROM-style pairing of half-pulses fails parity, a Viterbi alignment over the pulses (lost
   edge, extra edge, skipped pulse) is tried.
2. **Equaliser** (`equaliser.py`): RLS, transversal or decision-feedback, on the block's
   stretch of audio. It is trained on the pilot, then on the ideal square wave rebuilt from
   the slicer's decisions, and the slicer reads its output again (two passes).
3. **Retries** (`decode.RETRY_LADDER`): ten equaliser settings in turn until one passes
   parity and looks plausible: right length, nothing left over after it, few close calls.
4. **Repair** (`repair.py`): a block that still fails may have one or two bits flipped, at
   the closest calls in the bit positions the parity syndrome names. It is then reported as
   repaired, never as clean.

What the first attempts taught, each now handled in the code:

- **The pilot alone is a poor training sequence.** A square wave excites only 807 Hz and its
  odd harmonics. With forgetting, RLS loses its regularisation over a long pilot and leaves
  the weights arbitrary where the data are, so the pilot is learnt with λ = 1, a ridge
  regression towards the identity.
- **Sample-by-sample decision direction is unstable on tape data.** A run of 1 bits sends
  nothing near 2 kHz for thousands of samples, P grows in those directions, and the next 0
  bits come out as noise. Targets are rebuilt from bit decisions instead, and trace(P) is
  capped.
- **A straight line through the pilot's edges is not a reference.** Wow moves the phase by a
  quarter period over one pilot; each ideal edge comes from a local fit.
- **The sample-rate DFE copies itself.** One past decision is nearly always the current one,
  so its feedback taps average the decisions over 0.25 ms bins and stay off during the
  (periodic) pilot.

Results on 44 recordings of 18 titles, against tzxtools' `tzxwav`
([results/tape/RESULTS.md](results/tape/RESULTS.md)):

| | Blocks found | Parity-clean | Byte-identical to a reference |
|---|---|---|---|
| `tzxwav` (standard decoder) | 201 | 167 | 161 |
| Slicer alone | 269 | 225 | 199 |
| Equaliser on every block | 271 | 244 | 212 |
| Pipeline (slicer, then equaliser retries, then repair) | 271 | 248 | 214 |

The transversal RLS equaliser won all 23 of the blocks that only the equaliser decoded; the
DFE won none. In the 2026 study the DFE was the best equaliser on the telephone channel. On
tape, every failure checked bit by bit was a dropout that loses or adds bits, not
intersymbol interference: the ROM's 2:1 pulse-width margin is generous. A small trained
network for the remaining dropouts was not tried. Combining recordings of the same title
looks the more direct remedy, since it would fill dropouts that no single take survives;
both are left for later.

```bash
uv run src/tapeeq/decode.py tape.wav -o tape.tzx --json tape.json     # one recording
uv run src/tapeeq/run_library.py <wav dir> <tzxwav dir> <out dir> --jobs 8   # a library
uv run src/tapeeq/report.py <out dir> > results/tape/RESULTS.md
uv run --extra test pytest -q src/tests/test_tapeeq.py
```

The tape recordings and decoded images are copies of commercial software and are not in
this repository; only the counts are.

## Not included

The Welstead disk's contents aren't included: its licence allows use on a single computer only.

## Glossary

| Term | Meaning |
|---|---|
| ADALINE | Adaptive linear neuron: a single linear neuron trained by LMS (Widrow and Hoff, 1960) |
| AI | Artificial intelligence |
| BPBC | The 1995 backpropagation simulator (`BPBC.C`), a multilayer perceptron trained by backpropagation |
| CPU | Central processing unit |
| DFE | Decision-feedback equaliser: a linear equaliser plus feedback of past decisions |
| DOS | MS-DOS, the PC operating system the 1995 programs ran on |
| ECP5 | Lattice ECP5, the FPGA family on the Icepi Zero board |
| Equaliser | A filter in a receiver that undoes the channel's smearing of each symbol into its neighbours (intersymbol interference), so the bits can be read correctly |
| FPGA | Field-programmable gate array |
| LMS | Least mean squares: the stochastic-gradient rule that adapts an ADALINE's weights |
| OCR | Optical character recognition |
| RB | The 1995 RBF simulator (`RB.C`) |
| RBF | Radial basis function (network) |
| RLS | Recursive least squares: a faster-converging, costlier alternative to LMS |
| RNN | Recurrent neural network: a network whose outputs feed back into its inputs |
| RTRL | Real-time recurrent learning: the training rule used for the 1995 RNN |
| T | One cycle of the ZX Spectrum's 3.5 MHz CPU clock (about 0.29 µs), the unit of tape pulse lengths |
| TAP, TZX | ZX Spectrum tape image files: TAP holds each block's bytes; TZX also records how they were sent |
