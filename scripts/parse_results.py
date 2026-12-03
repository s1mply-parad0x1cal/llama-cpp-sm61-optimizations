#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path


def load_jsonl(path: Path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def key_of(r):
    return (
        r.get("type_k", ""),
        r.get("type_v", ""),
        r.get("n_batch", 0),
        r.get("n_ubatch", 0),
        r.get("n_depth", 0),
        r.get("n_prompt", 0),
        r.get("n_gen", 0),
    )


def fmt_case(k):
    tk, tv, nb, nub, nd, np, ng = k
    kv = f"{tk}/{tv}"
    parts = [kv]
    if nd:
        parts.append(f"d={nd}")
    if np:
        parts.append(f"pp={np}")
    if ng:
        parts.append(f"tg={ng}")
    if nub != 512 or nb != 512:
        parts.append(f"b={nb}/ub={nub}")
    return " ".join(parts)


def discover_models(base_dir: Path, new_dir: Path | None):
    slugs = set()
    dirs = [base_dir] + ([new_dir] if new_dir else [])
    for d in dirs:
        if not d.is_dir():
            continue
        for p in d.glob("*_bench.jsonl"):
            slugs.add(p.name[:-12])
        for nmax in (2, 3):
            suffix = f"_mtp{nmax}.json"
            for p in d.glob(f"*{suffix}"):
                slugs.add(p.name[:-len(suffix)])
    preferred = ["ud_q4_k_xl", "ud_q3_k_xl", "ud_iq3_xxs"]
    ordered = [m for m in preferred if m in slugs]
    ordered.extend(sorted(m for m in slugs if m not in preferred))
    return ordered


def compare_dirs(base_dir: Path, new_dir: Path | None, models):
    for m in models:
        print(f"\n### Model: {m}")
        b_rows = {key_of(r): r for r in load_jsonl(base_dir / f"{m}_bench.jsonl")}
        n_rows = {key_of(r): r for r in load_jsonl(new_dir / f"{m}_bench.jsonl")} if new_dir else {}
        all_keys = list(b_rows.keys())
        for k in n_rows:
            if k not in b_rows:
                all_keys.append(k)
        if all_keys:
            if new_dir:
                print("| Case | Baseline tok/s | New tok/s | Speedup |")
                print("|---|---:|---:|---:|")
            else:
                print("| Case | Baseline tok/s | Avg ns/tok | Stddev |")
                print("|---|---:|---:|---:|")
            for k in all_keys:
                br = b_rows.get(k)
                nr = n_rows.get(k)
                bt = br.get("avg_ts", 0.0) if br else 0.0
                if new_dir:
                    nt = nr.get("avg_ts", 0.0) if nr else 0.0
                    sp = (nt / bt) if (bt and nt) else 0.0
                    print(f"| `{fmt_case(k)}` | {bt:.2f} | {nt:.2f} | **{sp:.3f}x** |")
                else:
                    ns = br.get("avg_ns", 0)
                    sd = br.get("stddev_ts", 0.0)
                    print(f"| `{fmt_case(k)}` | {bt:.2f} | {ns} | {sd:.2f} |")

        for nmax in (2, 3):
            bf = base_dir / f"{m}_mtp{nmax}.json"
            nf = (new_dir / f"{m}_mtp{nmax}.json") if new_dir else None
            if bf.exists():
                bdata = json.loads(bf.read_text())
                ndata = json.loads(nf.read_text()) if (nf and nf.exists()) else {}
                print(f"\n#### draft-mtp (n-max={nmax})")
                if ndata:
                    print("| Case | Base tg tok/s (acc) | New tg tok/s (acc) | tg Speedup | Base wall (s) | New wall (s) | Wall Speedup | Parity |")
                    print("|---|---:|---:|---:|---:|---:|---:|---|")
                else:
                    print("| Case | Base pp tok/s | Base tg tok/s | Accept % | Wall (s) |")
                    print("|---|---:|---:|---:|---:|")
                for cname, br in bdata.items():
                    bt = br.get("timings", {})
                    bdn = bt.get("draft_n", 0)
                    bda = bt.get("draft_n_accepted", 0)
                    bacc = (100.0 * bda / bdn) if bdn else 0.0
                    btg = bt.get("predicted_per_second", 0.0)
                    bpp = bt.get("prompt_per_second", 0.0)
                    bw = br.get("wall_s", 0.0)
                    if ndata and cname in ndata:
                        nr = ndata[cname]
                        nt = nr.get("timings", {})
                        ndn = nt.get("draft_n", 0)
                        nda = nt.get("draft_n_accepted", 0)
                        nacc = (100.0 * nda / ndn) if ndn else 0.0
                        ntg = nt.get("predicted_per_second", 0.0)
                        nw = nr.get("wall_s", 0.0)
                        sp = (ntg / btg) if btg else 0.0
                        wsp = (bw / nw) if (bw and nw) else 0.0
                        par = "exact" if br.get("text") == nr.get("text") else "diff(sampling)" if "temp07" in cname else "DIFF!"
                        print(f"| `{cname}` | {btg:.2f} ({bacc:.1f}%) | {ntg:.2f} ({nacc:.1f}%) | **{sp:.3f}x** | {bw:.2f} | {nw:.2f} | **{wsp:.3f}x** | {par} |")
                    else:
                        print(f"| `{cname}` | {bpp:.2f} | {btg:.2f} | {bacc:.1f}% | {bw:.2f} |")


def resolve_dir(arg: str, results_dir: Path) -> Path:
    candidate = Path(arg)
    if candidate.is_dir():
        return candidate
    return results_dir / arg


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <base_tag_or_dir> [new_tag_or_dir|-] [model_slug ...]", file=sys.stderr)
        sys.exit(1)

    default_results = Path(__file__).resolve().parent.parent / "results"
    results_dir = Path(os.environ.get("RESULTS_DIR", str(default_results)))
    base = resolve_dir(sys.argv[1], results_dir)
    new = resolve_dir(sys.argv[2], results_dir) if len(sys.argv) >= 3 and sys.argv[2] != "-" else None
    models = sys.argv[3:] if len(sys.argv) >= 4 else discover_models(base, new)
    if not models:
        print(f"No *_bench.jsonl or *_mtp*.json files found in {base}", file=sys.stderr)
        sys.exit(1)
    compare_dirs(base, new, models)
