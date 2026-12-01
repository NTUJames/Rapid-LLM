"""Compare native Gemma 2 2B and Gemma 3 4B text-model costs on one A100.

Run: python run_gemma_comparison.py
All generated run configs/logs live in results/project2/runs/gemma_compare/.
Compact CSV and Markdown tables live in results/project2/gemma_compare/.
"""

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import yaml

from run_project2 import ROOT, evaluate


HARDWARE = ROOT / "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
MODELS = (
    ("Gemma 2 2B", "gemma_2_2b_inf.yaml", 8192),
    ("Gemma 3 4B", "gemma_3_4b_inf.yaml", 131072),
)
OUT = ROOT / "results/project2/gemma_compare"
RUNS = ROOT / "results/project2/runs/gemma_compare"


def kv_gib(model, batch, tokens):
    """Resident final-decode BF16 KV, using the same layer rule as the simulator."""
    attn = model["attention"]
    window = attn["window"]
    interval = window["local_global_interval"]
    global_layers = sum(
        interval <= 1 or (i + 1) % interval == 0
        or (window.get("last_layer_global", False) and i == model["num_layers"] - 1)
        for i in range(model["num_layers"])
    )
    local_layers = model["num_layers"] - global_layers
    retained = global_layers * tokens + local_layers * min(tokens, window["window_size"])
    return batch * 2 * attn["kv_heads"] * attn["head_dim"] * 2 * retained / 1024**3


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(rows, parameters, output_tokens):
    lines = [
        "# Gemma 2 2B vs Gemma 3 4B: native model comparison",
        "",
        "Analytical RAPID-LLM estimates, not GPU measurements or model-quality scores.",
        "Both models keep their own dimensions and native local/global attention pattern.",
        "One unchanged A100 80 GiB config, BF16 weights/activations/KV; text-only inputs.",
        f"Output length: {output_tokens} tokens. Prompt + output never exceeds either model's context limit.",
        "Both compute and retain logits for ALL prompt tokens (project_param.prefill_logits: all_tokens, the simulator default).",
        "The prefill vocabulary GEMM produces B x prompt_tokens x vocab_size BF16 logits; decode still produces one position per step.",
        "Decode sampling uses the existing first/last-step approximation (sample_every: -1).",
        "",
        "## Model parameters",
        "",
        "| Parameter | Gemma 2 2B | Gemma 3 4B |",
        "|---|---:|---:|",
    ]
    keys = ["layers", "hidden_dim", "intermediate_size", "query_heads", "kv_heads",
            "head_dim", "vocab_size", "window_size", "local_layers", "global_layers"]
    for key in keys:
        lines.append(f"| {key} | {parameters[0][key]} | {parameters[1][key]} |")
    lines += [
        "",
        "Dimension/pattern source: [Google Gemma reference configs](https://github.com/google/gemma_pytorch/blob/main/gemma/config.py).",
        "Gemma 3 retains the course config's 262208 embedding/output rows; Google's reference tokenizer vocab is 262144.",
        "The existing Gemma 3 config is unchanged. No vision encoder is simulated.",
        "",
        "## Sweep results",
        "",
        "G2 = Gemma 2 2B; G3 = Gemma 3 4B. TPOT is per sequence; KV is resident cache at final decode.",
        "Peak is max(prefill, decode), including weights and modeled transient activations.",
        "TPOT ratio = G3 / G2: >1 means Gemma 3 is slower. KV ratio <1 means Gemma 3 uses less KV.",
        "",
        "| Batch | Prompt | G2 prefill (s) | G3 prefill (s) | G2 TPOT (ms) | G3 TPOT (ms) | TPOT ratio | G2 KV (GiB) | G3 KV (GiB) | G2 peak (GiB) | G3 peak (GiB) | Fits G2/G3 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    comparisons = []
    for a, b in zip(rows[::2], rows[1::2]):
        assert (a["batch_size"], a["prompt_tokens"]) == (b["batch_size"], b["prompt_tokens"])
        ratio = b["tpot_ms"] / a["tpot_ms"]
        comparisons.append({
            "batch_size": a["batch_size"], "prompt_tokens": a["prompt_tokens"],
            "g3_over_g2_prefill": b["prefill_s"] / a["prefill_s"],
            "g3_over_g2_tpot": ratio,
            "g3_over_g2_kv": b["kv_cache_gib"] / a["kv_cache_gib"],
            "g3_over_g2_peak": b["peak_gib"] / a["peak_gib"],
        })
        fits = "/".join("yes" if r["fits"] else "OOM" for r in (a, b))
        lines.append(
            f"| {a['batch_size']} | {a['prompt_tokens']} | {a['prefill_s']:.3f} | {b['prefill_s']:.3f} "
            f"| {a['tpot_ms']:.3f} | {b['tpot_ms']:.3f} | {ratio:.3f} "
            f"| {a['kv_cache_gib']:.3f} | {b['kv_cache_gib']:.3f} "
            f"| {a['peak_gib']:.3f} | {b['peak_gib']:.3f} | {fits} |"
        )
    lines += [
        "",
        "## Interpretation and limits",
        "",
        "This compares two differently sized models; differences include layers, FFN width, embeddings and attention.",
        "At short context Gemma 3 retains KV for more layers. At long context its smaller local windows and fewer global layers can offset that.",
        "Reduced KV alone does not imply lower total memory or latency: weights, projections, FFNs and prefill activations also contribute.",
        "Both use the simulator's existing llama-style three-projection gated MLP as a Gemma GeGLU approximation.",
        "Gemma-specific extra RMSNorms, QK normalization, RoPE differences and Gemma 2 softcapping are not separately priced.",
        "Thus this is a dimensional/attention cost model, not a complete Gemma kernel implementation.",
        "Equal token counts do not imply identical input text because the tokenizers differ.",
        "OOM timings, if any, are theoretical only. No language-quality comparison is made.",
        "",
        "## Figures",
        "",
        "Generate figures from summary.csv with `python plot_gemma_comparison.py` (no simulations are rerun).",
        "",
        "![Batch 16 comparison](figures/gemma_compare_batch16.png)",
        "",
        "![All batches](figures/gemma_compare_all_batches.png)",
        "",
        "Matching SVG files are available in figures/ for presentation editing.",
        "",
        "## Reproduce",
        "",
        "```sh",
        "python run_gemma_comparison.py",
        "```",
        "",
        "summary.csv: individual runs, phase peaks, throughput and final KV; comparison.csv: G3/G2 ratios.",
        "parameters.csv: modeled dimensions. Per-run model.yaml, run.log and results.json are under ../runs/gemma_compare/.",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_csv(OUT / "comparison.csv", comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 4, 16])
    parser.add_argument("--prompts", nargs="+", type=int, default=[512, 2048, 4096, 8064])
    parser.add_argument("--output-tokens", type=int, default=128)
    args = parser.parse_args()
    if min(args.batches + args.prompts + [args.output_tokens]) < 1:
        parser.error("batch, prompt and output lengths must be positive")
    if max(args.prompts) + args.output_tokens > min(m[2] for m in MODELS):
        parser.error("prompt + output exceeds the common 8192-token context limit")
    OUT.mkdir(parents=True, exist_ok=True)
    sources, parameters = [], []
    for label, filename, _ in MODELS:
        src = yaml.safe_load((ROOT / "configs/model-config/course_project" / filename).read_text(encoding="utf-8"))
        src = deepcopy(src)
        src.setdefault("project_param", {})["prefill_logits"] = "all_tokens"
        model, attn = src["model_param"], src["model_param"]["attention"]
        global_layers = model["num_layers"] // attn["window"]["local_global_interval"]
        parameters.append({
            "model": label, "layers": model["num_layers"], "hidden_dim": model["hidden_dim"],
            "intermediate_size": model["intermediate_size"], "query_heads": attn["num_heads"],
            "kv_heads": attn["kv_heads"], "head_dim": attn["head_dim"], "vocab_size": model["vocab_size"],
            "window_size": attn["window"]["window_size"],
            "local_layers": model["num_layers"] - global_layers, "global_layers": global_layers,
        })
        sources.append((label, src))
    write_csv(OUT / "parameters.csv", parameters)
    rows = []
    for batch in args.batches:
        for prompt in args.prompts:
            for label, src in sources:
                folder = RUNS / f"{src['model_param']['model_id']}_b{batch}_p{prompt}_o{args.output_tokens}_all_tokens"
                print(f"Running {label}, batch={batch}, prompt={prompt} ...", flush=True)
                row = evaluate(src, HARDWARE, folder, "sliding", args.output_tokens, batch, prompt_tokens=prompt)
                row = {"model": label, "prefill_logits": "all_tokens", **row}
                row["kv_cache_gib"] = kv_gib(src["model_param"], batch, prompt + args.output_tokens)
                row["decode_tokens_per_s"] = batch * 1000 / row["tpot_ms"] if row["fits"] else None
                row["run_dir"] = folder.relative_to(ROOT).as_posix()
                rows.append(row)
                write_csv(OUT / "summary.csv", rows)
                print(f"  prefill={row['prefill_s']:.3f}s, TPOT={row['tpot_ms']:.3f}ms, "
                      f"peak={row['peak_gib']:.3f}GiB, fits={row['fits']}", flush=True)
    report(rows, parameters, args.output_tokens)
    print(f"Tables: {OUT / 'README.md'}", flush=True)


if __name__ == "__main__":
    main()
