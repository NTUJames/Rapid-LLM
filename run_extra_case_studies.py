"""Two extra Project 2 case studies (Gemma 3 4B, one A100 80 GB, window 1024).

Case study 3, local:global ratio: batch 16, prompt 8192, output 128. Gemma's 5:1 is one
point on a curve from 1:1 to all-local.

Case study 4, batch scaling once prefill keeps only the last token's logits. Serving engines
compute the vocabulary head only for the token they sample; RAPID-LLM by default keeps logits
for every prompt token, which dominates the prefill peak (64 GiB at batch 16, prompt 8192).
The opt-in switch is project_param.prefill_logits: last_token (llm_util.multihead_decoder_gemm).

Run:  python run_extra_case_studies.py [--quick]
Output: results/project2/extra/{ratio,capacity,batch_sweep}.csv
"""

import argparse
import csv
from copy import deepcopy
from pathlib import Path
import time

import yaml

from run_project2 import ROOT, evaluate, largest_batch

HW = ROOT / "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
SRC = yaml.safe_load((ROOT / "configs/model-config/course_project/gemma_3_4b_inf.yaml").read_text(encoding="utf-8"))
OUT = ROOT / "results/project2/extra"
RUNS = ROOT / "results/project2/runs/extra"  # git-ignored, like the main runs

# interval N: every Nth layer global. 1000 > 34 layers, so every layer is local.
RATIOS = [("1:1", 2), ("2:1", 3), ("5:1 (Gemma 3)", 6), ("11:1", 12), ("all local", 1000)]
NUM_LAYERS = 34


def source(interval=None, last_token_logits=False):
    data = deepcopy(SRC)
    if interval is not None:
        data["model_param"]["attention"]["window"]["local_global_interval"] = interval
    if last_token_logits:
        data["project_param"] = {"prefill_logits": "last_token"}
    return data


def write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT / name}", flush=True)


def ratio_study():
    rows = []
    cases = [("dense", None, "dense")] + [(label, n, "sliding") for label, n in RATIOS]
    for label, interval, variant in cases:
        t = time.time()
        src = source(interval)
        tag = "dense" if interval is None else f"n{interval}"
        row = evaluate(src, HW, RUNS / "ratio" / tag, variant, 128, 16)
        row["max_batch"] = largest_batch(src, HW, RUNS / "ratio" / f"{tag}_cap", variant, 128)
        row["max_batch_last_token_logits"] = largest_batch(
            source(interval, last_token_logits=True), HW, RUNS / "ratio" / f"{tag}_cap_lt", variant, 128)
        n_global = NUM_LAYERS if interval is None else sum((i + 1) % interval == 0 for i in range(NUM_LAYERS))
        rows.append({"pattern": label, "global_layers": n_global, **row})
        print(f"ratio {label}: TPOT {row['tpot_ms']:.3f} ms, prefill {row['prefill_s']:.3f} s, "
              f"peak {row['peak_gib']:.2f} GiB, max B {row['max_batch']} ({time.time() - t:.0f}s)", flush=True)
    write("ratio.csv", rows)


def capacity_study():
    rows = []
    for prompt in (8192, 32768):
        for logits in ("all_tokens", "last_token"):
            for variant in ("dense", "sliding"):
                src = source(last_token_logits=logits == "last_token")
                folder = RUNS / "capacity" / f"{variant}_{prompt}_{logits}"
                # largest_batch() uses the default 8192 prompt, so search here with this prompt.
                def fits(b):
                    return evaluate(src, HW, folder / f"b{b}", variant, 128, b, memory_only=True,
                                    prompt_tokens=prompt)["fits"]
                lo, hi = 0, 1
                while fits(hi):
                    lo, hi = hi, hi * 2
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    lo, hi = (mid, hi) if fits(mid) else (lo, mid)
                rows.append({"prompt_tokens": prompt, "prefill_logits": logits, "attention": variant,
                             "output_tokens": 128, "max_batch": lo})
                print(f"capacity P={prompt} logits={logits} {variant}: max B {lo}", flush=True)
    write("capacity.csv", rows)
    return {(r["prompt_tokens"], r["prefill_logits"], r["attention"]): r["max_batch"] for r in rows}


def batch_sweep(cap, quick):
    rows = []
    for variant in ("dense", "sliding"):
        limit = cap[(8192, "last_token", variant)]
        batches = [b for b in (1, 4, 16, 32, 64, 128, 256, 512) if b <= limit]
        if limit not in batches:
            batches.append(limit)
        if quick:
            batches = batches[:3]
        for b in batches:
            t = time.time()
            row = evaluate(source(last_token_logits=True), HW, RUNS / "batch" / f"{variant}_b{b}", variant, 128, b)
            row["decode_tokens_per_s"] = b * 1000.0 / row["tpot_ms"]
            row["at_max_batch"] = b == limit
            rows.append(row)
            print(f"batch {variant} B={b}: TPOT {row['tpot_ms']:.3f} ms, "
                  f"{row['decode_tokens_per_s']:.0f} tok/s, peak {row['peak_gib']:.2f} GiB, fits {row['fits']} "
                  f"({time.time() - t:.0f}s)", flush=True)
    write("batch_sweep.csv", rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true", help="few batch points only")
    ap.add_argument("--only", choices=["ratio", "capacity", "batch"], help="run one study")
    a = ap.parse_args()
    if a.only in (None, "ratio"):
        ratio_study()
    if a.only in (None, "capacity", "batch"):
        cap = capacity_study()
        if a.only in (None, "batch"):
            batch_sweep(cap, a.quick)


if __name__ == "__main__":
    main()
