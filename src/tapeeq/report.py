"""Results table from run_library.py's per-recording JSON files.

    uv run src/tapeeq/report.py <out dir> > results/tape/RESULTS.md

Counts only: no tape contents. Blocks under 3 bytes (flag, data, parity) are noise and not
counted. Per recording and decoder:
  found     blocks the decoder delivered
  clean     blocks that pass their XOR parity
  = ref     blocks byte-identical to a parity-clean block of a TZX/TAP in the title's folder
  false     blocks that pass parity but differ from a reference block of the same flag and
            length (a chance parity pass, or a different release of the title)
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path


def counts(rows: list[dict]) -> tuple[int, int, int, int]:
    rows = [r for r in rows if r["len"] >= 3]      # shorter "blocks" are noise
    found = len(rows)
    clean = sum(r["parity_ok"] for r in rows)
    same = sum(r["ref_identical"] for r in rows)
    false = sum(r["parity_ok"] and not r["ref_identical"] and (r.get("bytes_wrong") or 0) > 0
                for r in rows)
    return found, clean, same, false


def cell(c: tuple[int, int, int, int], has_refs: bool) -> str:
    found, clean, same, false = c
    text = f"{clean}/{found}"
    if has_refs:
        text += f" ({same})"
    if false:
        text += f" ⚠{false}"
    return text


def main(argv=None) -> int:
    out = Path((argv or sys.argv[1:])[0])
    summaries = [json.loads(p.read_text()) for p in sorted(out.rglob("*.json"))]
    print("| Recording | tzxwav | slicer | equaliser | pipeline | repaired | eq config that won |")
    print("|---|---|---|---|---|---|---|")
    totals = {k: [0, 0, 0, 0] for k in ("tzxwav", "raw", "eq", "final")}
    won, repaired_total, recovered = Counter(), 0, []
    for s in summaries:
        has_refs = s["n_refs"] > 0
        row = []
        for key in ("tzxwav", "raw", "eq", "final"):
            c = counts(s[key])
            totals[key] = [a + b for a, b in zip(totals[key], c)]
            row.append(cell(c, has_refs))
        status = s["final_status"]
        repaired = status.count("repaired")
        repaired_total += repaired
        configs = Counter(b["eq_config"] for b in s["blocks"]
                          if b["status"] == "clean-eq")
        won.update(configs)
        for b in s["blocks"]:
            if b["status"] == "clean-eq":
                recovered.append((s["wav"], b["index"], b["final_len"]))
        print(f"| {s['wav']} | " + " | ".join(row) + f" | {repaired or ''} | "
              + ", ".join(f"{k} ×{v}" if v > 1 else k for k, v in configs.items()) + " |")
    print("| **All** | " + " | ".join(cell(tuple(totals[k]), True) for k in
                                         ("tzxwav", "raw", "eq", "final"))
          + f" | {repaired_total} | |")
    print()
    print("Blocks only the equaliser decoded cleanly (pipeline status clean-eq): "
          + (", ".join(f"{w} #{i} ({n} bytes)" for w, i, n in recovered) or "none") + ".")
    print()
    print("Winning configurations: " + ", ".join(f"{k} ×{v}" for k, v in won.most_common()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
