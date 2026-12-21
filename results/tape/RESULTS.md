# Recovering ZX Spectrum tape recordings with an adaptive equaliser

The 1995 project's question, adaptive equaliser or network, asked again about a different
channel: audio recordings of ZX Spectrum game tapes, many of them worn. Code: `src/tapeeq/`;
the method and its findings are in the README section "Tape decoding". Issue: [#26](https://github.com/teknoplop/anneq/issues/26).

## What was run

44 WAV recordings (44.1 or 96 kHz, mono or stereo, 8 or 16 bit) of 18 titles from the
author's tape library, decoded three ways:

* **tzxwav**: the standard decoder of `tzxtools` 1.9.5 (`tzxwav -o out.tzx in.wav`, default
  settings; stereo files mixed).
* **slicer**: this package's pulse-width slicer on the raw audio (Schmitt trigger, tape
  speed from each pilot, ROM-style pairing with a Viterbi alignment as fallback).
* **equaliser**: every block re-decoded through the RLS/DFE front end, with the retry ladder
  (`decode.RETRY_LADDER`, 10 configurations) when a block fails.

**pipeline** is what `decode.py` delivers: the slicer's block if it passes parity, else the
equaliser's, else a parity repair (single-bit flips at the closest calls; it fired on none).
Run on an M4 Mac mini, 8 recordings in parallel: 46 minutes of CPU for all 44
(`run_library.py`, `report.py`).

Each cell is *parity-clean / blocks found (byte-identical to a reference)*. The references
are the parity-clean blocks of the TZX/TAP files kept beside each recording, some of them
archive images, some earlier decodes; where they are missing or bad (Lunar Jetman, Jasper,
Trap Door's protected blocks) the bracketed count says little. ⚠ counts blocks that pass
parity but differ from a reference block of the same flag and length: here all are short
(3- or 19-byte) blocks that tzxwav and the slicer read identically, so they are differences
between copies of the tape (high-score blocks, a renamed header), not decoding errors.
Blocks under 3 bytes are noise and are not counted.

| Recording | tzxwav | slicer | equaliser | pipeline | repaired | eq config that won |
|---|---|---|---|---|---|---|
| AstroClone/AstroClone.wav | 6/7 (6) | 5/7 (5) | 6/7 (6) | 6/7 (6) |  | rls-w0.25-lam0.999-t5k-agc2-p2-h0.15 |
| AstroClone/AstroClone2.wav | 7/7 (7) | 6/7 (6) | 6/7 (6) | 6/7 (6) |  |  |
| Black Tape/blacktape.wav | 12/12 (12) | 12/12 (12) | 12/12 (12) | 12/12 (12) |  |  |
| ChequeredFlag/cflag.wav | 8/8 (8) | 8/8 (8) | 8/8 (8) | 8/8 (8) |  |  |
| CombatLynx/cl.wav | 5/7 (3) ⚠1 | 5/6 (3) ⚠1 | 6/6 (4) ⚠1 | 6/6 (4) ⚠1 |  | rls-w0.25-lam0.999-t5k-agc2-p2-h0.15 |
| CombatLynx/cl2.wav | 6/8 (3) ⚠2 | 6/7 (3) ⚠2 | 7/7 (4) ⚠2 | 7/7 (4) ⚠2 |  | rls-w0.25-lam0.999-t3k-agc2-p2-h0.15 |
| CombatLynx/cl3.wav | 5/6 (5) | 7/8 (7) | 7/8 (7) | 7/8 (7) |  |  |
| CombatLynx/cl4.wav | 7/8 (7) | 7/8 (7) | 7/8 (7) | 7/8 (7) |  |  |
| CriticalMass/cm.wav | 4/6 (4) | 5/6 (4) | 6/6 (5) | 6/6 (5) |  | rls-w0.5-lam0.999-t5k-agc2-p2-h0.15 |
| CriticalMass/cm2.wav | 5/6 (5) | 6/6 (5) | 6/6 (5) | 6/6 (5) |  |  |
| Cyberun/CR1.wav | 5/6 (5) | 6/6 (6) | 6/6 (6) | 6/6 (6) |  |  |
| Cyberun/CRcmd.wav | 6/6 (6) | 6/6 (6) | 6/6 (6) | 6/6 (6) |  |  |
| Fantasy World Dizzy/fwd.wav | 5/6 (5) | 5/6 (5) | 5/6 (5) | 5/6 (5) |  |  |
| Fantasy World Dizzy/fwd2.wav | 6/6 (6) | 5/6 (5) | 6/6 (6) | 6/6 (6) |  | rls-w0.5-lam0.999-t5k-agc2-p2-h0.15 |
| Fantasy World Dizzy/untitled.wav | 6/6 (6) | 5/6 (5) | 6/6 (6) | 6/6 (6) |  | rls-w0.5-lam0.999-t5k-agc2-p2-h0.15 |
| Gauntlet/gaunlet.wav | 5/5 (5) | 3/4 (3) | 2/4 (2) | 3/4 (3) |  |  |
| GreatEscape/tge.wav | 5/5 (5) | 6/7 (5) | 5/7 (5) | 6/7 (5) |  |  |
| GreatEscape/tge8.wav | 5/5 (5) | 6/7 (5) | 6/7 (5) | 6/7 (5) |  |  |
| Jasper/Jasper1.wav | 0/0 | 0/0 | 0/1 | 0/1 |  |  |
| Jasper/Jasper2.wav | 0/0 | 0/0 | 1/1 | 1/1 |  | rls-w0.5-lam0.999-t5k-agc2-p2-h0.15 |
| JetPac/JetPac1.wav | 6/6 (6) | 10/11 (10) | 10/11 (10) | 10/11 (10) |  |  |
| JetPac/JetPac2.wav | 8/8 (8) | 12/12 (12) | 12/12 (12) | 12/12 (12) |  |  |
| JetPac/untitled.wav | 0/0 (0) | 10/11 (10) | 10/11 (10) | 10/11 (10) |  |  |
| LunarJetman/LJ1.wav | 2/4 (2) | 11/13 (3) ⚠1 | 9/13 (2) ⚠1 | 11/13 (3) ⚠1 |  |  |
| ManicMiner/mm.wav | 3/3 (2) ⚠1 | 5/6 (3) ⚠1 | 6/6 (3) ⚠2 | 6/6 (3) ⚠2 |  | rls-w0.25-lam0.999-t5k-agc2-p2-h0.15 |
| ManicMiner/mm2.wav | 6/6 (6) | 6/6 (6) | 6/6 (6) | 6/6 (6) |  |  |
| Starquake/sq.wav | 3/3 (3) | 3/3 (3) | 3/3 (3) | 3/3 (3) |  |  |
| TrapDoor/td.wav | 4/6 (4) | 4/6 (4) | 6/6 (5) | 6/6 (5) |  | rls-w0.5-lam0.999-t5k-agc2-p2-h0.15, rls-w0.25-lam0.999-t5k-agc2-p2-h0.15 |
| TrapDoor/td8.wav | 0/5 (0) | 4/6 (4) | 6/6 (5) | 6/6 (5) |  | rls-w0.5-lam0.999-t5k-agc2-p2-h0.15, rls-w0.25-lam0.999-t5k-agc2-p2-h0.15 |
| TrapDoor/trapdooer/td.wav | 0/0 (0) | 5/6 (5) | 6/6 (5) | 6/6 (5) |  | rls-w0.5-lam0.999-t5k-agc2-p2-h0.15 |
| TrapDoor/trapdooer/td2.wav | 0/5 (0) | 4/6 (4) | 6/6 (5) | 6/6 (5) |  | rls-w0.5-lam0.999-t5k-agc2-p2-h0.15, rls-w0.25-lam0.999-t5k-agc2-p2-h0.15 |
| TrapDoor/trapdooer/td3.wav | 0/0 (0) | 0/4 (0) | 0/4 (0) | 0/4 (0) |  |  |
| TrapDoor/trapdooer/td3_16.wav | 0/0 (0) | 0/4 (0) | 0/4 (0) | 0/4 (0) |  |  |
| TrapDoor/trapdooer/td4.wav | 1/3 (1) | 6/6 (5) | 6/6 (5) | 6/6 (5) |  |  |
| TrapDoor/trapdooer/td4_16.wav | 5/6 (5) | 6/6 (5) | 6/6 (5) | 6/6 (5) |  |  |
| TrapDoor/trapdooer/td_16.wav | 5/6 (5) | 5/6 (5) | 6/6 (5) | 6/6 (5) |  | rls-w0.25-lam0.99-t5k-agc2-p2-h0.15 |
| TrapDoor/trapdooer/tdprog.wav | 0/1 (0) | 0/1 (0) | 0/1 (0) | 0/1 (0) |  |  |
| TrapDoor/trapdooer/tttd.wav | 0/0 (0) | 2/6 (1) | 6/6 (4) | 6/6 (4) |  | rls-w0.25-lam0.99-t5k-agc2-p2-h0.15, rls-w0.25-lam0.999-t5k-agc2-p2-h0.15 ×3 |
| TrapDoor/trapdooer/tttd2.wav | 0/0 (0) | 5/6 (3) | 6/6 (4) | 6/6 (4) |  | rls-w0.25-lam0.999-t5k-agc2-p2-h0.15 |
| TrapDoor/trapdooer/tttd3.wav | 4/4 (4) | 5/6 (3) | 6/6 (4) | 6/6 (4) |  | rls-w0.25-lam0.999-t5k-agc2-p2-h0.15 |
| TurboEsprit/te.wav | 4/5 (4) | 3/5 (3) | 4/5 (4) | 4/5 (4) |  | rls-w0.25-lam0.999-t5k-agc2-p2-h0.15 |
| TurboEsprit/te2.wav | 2/2 (2) | 2/2 (2) | 2/2 (2) | 2/2 (2) |  |  |
| sb2/sb2.wav | 6/6 (6) | 6/6 (6) | 6/6 (6) | 6/6 (6) |  |  |
| tftune.wav | 0/2 (0) | 2/2 (2) | 2/2 (2) | 2/2 (2) |  |  |
| **All** | 167/201 (161) ⚠4 | 225/269 (199) ⚠5 | 244/271 (212) ⚠6 | 248/271 (214) ⚠6 | 0 | |

Blocks only the equaliser decoded cleanly (pipeline status clean-eq): AstroClone/AstroClone.wav #1 (192 bytes), CombatLynx/cl.wav #3 (49154 bytes), CombatLynx/cl2.wav #3 (49154 bytes), CriticalMass/cm.wav #3 (6914 bytes), Fantasy World Dizzy/fwd2.wav #5 (16385 bytes), Fantasy World Dizzy/untitled.wav #5 (16385 bytes), Jasper/Jasper2.wav #0 (19 bytes), ManicMiner/mm.wav #0 (19 bytes), TrapDoor/td.wav #4 (6915 bytes), TrapDoor/td.wav #5 (35602 bytes), TrapDoor/td8.wav #4 (6915 bytes), TrapDoor/td8.wav #5 (35602 bytes), TrapDoor/trapdooer/td.wav #5 (35602 bytes), TrapDoor/trapdooer/td2.wav #4 (6915 bytes), TrapDoor/trapdooer/td2.wav #5 (35602 bytes), TrapDoor/trapdooer/td_16.wav #5 (28975 bytes), TrapDoor/trapdooer/tttd.wav #0 (19 bytes), TrapDoor/trapdooer/tttd.wav #1 (156 bytes), TrapDoor/trapdooer/tttd.wav #2 (19 bytes), TrapDoor/trapdooer/tttd.wav #3 (52 bytes), TrapDoor/trapdooer/tttd2.wav #5 (32862 bytes), TrapDoor/trapdooer/tttd3.wav #5 (32862 bytes), TurboEsprit/te.wav #4 (38353 bytes).

Winning configurations: rls-w0.25-lam0.999-t5k-agc2-p2-h0.15 ×12, rls-w0.5-lam0.999-t5k-agc2-p2-h0.15 ×8, rls-w0.25-lam0.99-t5k-agc2-p2-h0.15 ×2, rls-w0.25-lam0.999-t3k-agc2-p2-h0.15 ×1

## Findings

* **The equaliser recovers blocks the other decoders lose.** 23 blocks pass parity only
  through the equaliser, 16 of them 6–49 KB (most of a game's code). 15 of the 23 are
  byte-identical to a reference, 7 have no reference of their length, and the last is a
  19-byte header that tzxwav reads the same way. Combat Lynx's 49 KB block comes back
  byte-identical in two of its four recordings. Over the library the pipeline delivers 248
  clean blocks of 271 found; tzxwav finds 201 blocks and 167 of them are clean (it finds
  no blocks at all on eight recordings: two are Jasper's, the other six are 8-bit or
  stereo recordings, where this decoder finds blocks on all six and clean ones on four).
* **The plain RLS transversal equaliser wins; the DFE never does.** RLS took all 23 (window
  ±0.25 ms 12 times, ±0.5 ms 8, faster forgetting 2, a 3 kHz target 1). The DFE, tried
  second in the ladder, never rescued a block that RLS had failed. That turns round the
  2026 study's result on the telephone channel. On tape the bits are read from edge timing,
  and a linear equaliser that keeps the edges sharp is enough.
* **What breaks a tape load is a dropout, not intersymbol interference.** On synthetic tapes
  (`synth.py`) the slicer reads every bit through a 1.6 kHz bandwidth, heavy baseline droop
  and 20 dB SNR: the ROM's 2:1 pulse-width margin is generous. Combat Lynx's four
  recordings, checked bit by bit against the reference, fail only at dropouts of 1–20 ms
  that lose 1 to 20 bits, after which every later bit is out of step. Where the equaliser
  wins, it is by keeping the edges through the dropout (AGC plus the learnt HF boost).
* **Parity is a weak check when a decoder retries.** One XOR byte lets 1 attempt in 256
  through by chance; ten configurations of two passes each on a failing block make a false
  pass likely somewhere in a library. One happened during development (Combat Lynx cl2: one
  extra bit, truncated to the header's length, parity clean, 40 187 bytes wrong). Retries
  are now also required to end at the pause and to have few near-threshold decisions
  (`repair.plausible`); in this run no block passes with wrong contents.
* **Still lost (23 blocks):**
  * dropouts that lose more than the equaliser restores, in blocks with a header: Combat
    Lynx cl3 and cl4 (1 and 10 bits), a Gauntlet, a Lunar Jetman, a Turbo Esprit and two
    JetPac blocks;
  * blocks with no header in front, so no known length: the reader stops at the first
    dropout (AstroClone and AstroClone2's last block, where tzxwav succeeds on AstroClone2;
    Fantasy World Dizzy fwd.wav, Great Escape, Lunar Jetman's 31 KB block, Trap Door td3
    and tdprog);
  * Jasper's custom loader, which writes no standard-speed blocks.
* **Next step, not done here:** several titles were recorded two to four times, and their
  dropouts fall in different places. Aligning the recordings' bit streams and voting would
  fill each dropout from another take; Combat Lynx cl3 and cl4 are the test case.
