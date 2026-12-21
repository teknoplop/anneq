"""Decode every WAV in a tape library three ways and compare them, block by block.

    uv run src/tapeeq/run_library.py <wav root> <tzxwav output root> <out dir> [--jobs 8]

For each recording <rel>.wav under the WAV root:
  * the standard decoder's output is read from <tzxwav output root>/<rel>.wav.tzx (made
    beforehand with `tzxwav -o ... <rel>.wav`, tzxtools 1.9.5, default settings);
  * this package decodes it (plain slicer, equaliser with retries, repair) and writes
    <out>/<rel>.{raw,eq,final}.tzx;
  * every decoded block is compared with the parity-clean blocks of the TZX/TAP files in the
    recording's own folder (the title's references) and the result goes to <out>/<rel>.json.

The decoded tapes are copies of commercial software: keep the out dir out of any repository.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tapeeq.compare import match_blocks, slip_summary  # noqa: E402
from tapeeq.decode import decode_wav  # noqa: E402
from tapeeq.tapefmt import parity_ok, read_tape, write_tzx  # noqa: E402


def references(folder: Path) -> list[tuple[str, bytes]]:
    """Parity-clean blocks of every TZX/TAP in the folder (and below), with their file."""
    out = []
    for path in sorted(list(folder.rglob("*.tzx")) + list(folder.rglob("*.tap"))):
        try:
            blocks = read_tape(path)
        except (ValueError, IndexError):
            continue
        out += [(path.name, b.data) for b in blocks if parity_ok(b.data)]
    return out


def compare(decoded: list[bytes], refs: list[tuple[str, bytes]]) -> list[dict]:
    """Per decoded block: parity, whether some reference block is byte-identical, and for a
    reference of the same flag and length, how many bytes differ and the slip summary."""
    ref_data = [r[1] for r in refs]
    rows = []
    for m, block in zip(match_blocks(decoded, ref_data), decoded):
        identical = [refs[j][0] for j, r in enumerate(ref_data) if r == block]
        row = dict(len=len(block), flag=block[0] if block else None, parity_ok=parity_ok(block),
                   ref_identical=bool(identical), ref_file=identical[0] if identical else
                   (refs[m.ref_index][0] if m.ref_index is not None else None),
                   bytes_wrong=m.bytes_wrong)
        if m.ref_index is not None and m.bytes_wrong:
            bits = np.unpackbits(np.frombuffer(block, np.uint8))
            row.update(slip_summary(bits, ref_data[m.ref_index]))
        rows.append(row)
    return rows


def _plain(value):
    """numpy scalars (np.bool_, np.int64) as plain JSON values."""
    return value.item() if hasattr(value, "item") else str(value)


def run_one(wav: Path, wav_root: Path, baseline_root: Path, out_root: Path) -> dict:
    rel = wav.relative_to(wav_root)
    out = out_root / rel
    out.parent.mkdir(parents=True, exist_ok=True)
    log = io.StringIO()
    started = time.time()
    results = decode_wav(wav, log=lambda line: print(line, file=log))
    seconds = time.time() - started
    raw = [r.raw for r in results if r.raw]
    eq = [r.eq or r.raw for r in results if r.eq or r.raw]
    final = [r.final for r in results if r.final]
    for name, blocks in (("raw", raw), ("eq", eq), ("final", final)):
        write_tzx(out.with_suffix(f".{name}.tzx"), blocks, text=f"anneq tapeeq ({name})")
    baseline_path = baseline_root / (str(rel) + ".tzx")
    baseline = [b.data for b in read_tape(baseline_path)] if baseline_path.exists() else []
    refs = references(wav.parent)
    summary = dict(
        wav=str(rel), seconds=round(seconds, 1), n_refs=len(refs),
        blocks=[r.to_json() for r in results],
        tzxwav=compare(baseline, refs), raw=compare(raw, refs),
        eq=compare([r.eq for r in results if r.eq], refs), final=compare(final, refs),
        final_status=[r.status for r in results], log=log.getvalue())
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1, default=_plain))
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("wav_root", type=Path)
    parser.add_argument("baseline_root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--only", nargs="*", help="relative WAV paths to run")
    args = parser.parse_args(argv)
    wavs = sorted(args.wav_root.rglob("*.wav"))
    if args.only:
        wavs = [w for w in wavs if str(w.relative_to(args.wav_root)) in args.only]
    # longest first, so the pool is not left waiting on one big tape at the end
    wavs.sort(key=lambda w: -w.stat().st_size)
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = {pool.submit(run_one, w, args.wav_root, args.baseline_root, args.out): w
                   for w in wavs}
        for future, wav in futures.items():
            try:
                summary = future.result()
                done = sum(s in ("clean", "clean-raw-only", "clean-eq") for s in
                           summary["final_status"])
                print(f"{summary['wav']:45s} {done}/{len(summary['final_status'])} clean "
                      f"{summary['seconds']:.0f}s", flush=True)
            except Exception as error:      # one bad recording must not stop the run
                print(f"{wav}: FAILED {error!r}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
