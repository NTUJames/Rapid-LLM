"""Plot the saved all-token-logits Gemma comparison; no simulations are rerun."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results/project2/gemma_compare"
MODELS = ("Gemma 2 2B", "Gemma 3 4B")
COLORS = ("#2673b8", "#e0802b")
METRICS = (
    ("prefill_s", "Prefill time", "Seconds"),
    ("tpot_ms", "Time per output token", "Milliseconds / token"),
    ("peak_gib", "Peak memory (prefill or decode)", "GiB"),
    ("kv_cache_gib", "Resident KV cache at final decode", "GiB"),
)


def panel(ax, rows, batch, metric, title, unit):
    for model, color in zip(MODELS, COLORS):
        selected = sorted(
            (r for r in rows if r["model"] == model and int(r["batch_size"]) == batch),
            key=lambda r: int(r["prompt_tokens"]),
        )
        ax.plot([int(r["prompt_tokens"]) for r in selected],
                [float(r[metric]) for r in selected],
                color=color, marker="o", linewidth=2.2, markersize=6, label=model)
    if metric == "peak_gib":
        capacity = float(rows[0]["capacity_gib"])
        ax.axhline(capacity, color="#9b3745", linestyle="--", linewidth=1.2)
        ax.text(0.02, 0.87, f"GPU capacity: {capacity:g} GiB", color="#9b3745",
                va="top", transform=ax.transAxes, fontsize=9)
        ax.set_ylim(0, capacity * 1.08)
    else:
        ax.set_ylim(bottom=0)
    ticks = sorted({int(r["prompt_tokens"]) for r in rows})
    ax.set_xticks(ticks, [f"{p:,}" for p in ticks])
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel("Prompt length (tokens)")
    ax.set_ylabel(unit)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=10)
    ax.grid(axis="both", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    folder = DATA / "figures"
    folder.mkdir(exist_ok=True)
    for extension in ("png", "svg"):
        fig.savefig(folder / f"{name}.{extension}", dpi=180, facecolor="white")
    plt.close(fig)
    print(folder / f"{name}.png")


def main():
    with (DATA / "summary.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows and all(r["prefill_logits"] == "all_tokens" for r in rows)
    assert {r["model"] for r in rows} == set(MODELS)
    batches = sorted({int(r["batch_size"]) for r in rows})
    prompts = {int(r["prompt_tokens"]) for r in rows}
    assert len(rows) == len(batches) * len(prompts) * len(MODELS)
    assert len({r["output_tokens"] for r in rows}) == 1
    output_tokens = rows[0]["output_tokens"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    batch = max(batches)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    for ax, spec in zip(axes.flat, METRICS):
        panel(ax, rows, batch, *spec)
    fig.suptitle(f"Gemma 2 2B vs Gemma 3 4B | Batch {batch}", fontsize=18, fontweight="bold", y=0.98)
    fig.text(0.5, 0.93, f"A100 80 GiB | BF16 | {output_tokens} output tokens | All prompt-token logits",
             ha="center", fontsize=11, color="#444444")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.91), ncol=2, frameon=False)
    fig.text(0.5, 0.025, "Analytical estimates; lower is better. Native model dimensions and SWA patterns; text backbone only.",
             ha="center", fontsize=9, color="#555555")
    fig.subplots_adjust(left=0.08, right=0.97, top=0.83, bottom=0.11, hspace=0.44, wspace=0.27)
    save(fig, f"gemma_compare_batch{batch}")

    fig, axes = plt.subplots(len(batches), len(METRICS), figsize=(16, 3.1 * len(batches) + 1.3), squeeze=False)
    short_titles = ("Prefill time", "Decode TPOT", "Peak memory", "Final KV cache")
    for i, b in enumerate(batches):
        for ax, spec, short_title in zip(axes[i], METRICS, short_titles):
            metric, title, unit = spec
            panel(ax, rows, b, metric, f"Batch {b}: {short_title}", unit)
    # Use a shared y scale within each metric to keep batch magnitudes comparable.
    for j in range(len(METRICS)):
        high = max(ax.get_ylim()[1] for ax in axes[:, j])
        for ax in axes[:, j]:
            ax.set_ylim(0, high)
    fig.suptitle("Gemma 2 2B vs Gemma 3 4B | Full sweep", fontsize=18, fontweight="bold", y=0.98)
    fig.text(0.5, 0.94, f"A100 80 GiB | BF16 | {output_tokens} output tokens | All prompt-token logits",
             ha="center", fontsize=11, color="#444444")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.93), ncol=2, frameon=False)
    fig.text(0.5, 0.02, "Analytical estimates; shared scales within each metric. Peak memory includes weights, KV and activations.",
             ha="center", fontsize=9, color="#555555")
    fig.subplots_adjust(left=0.055, right=0.98, top=0.86, bottom=0.08, hspace=0.55, wspace=0.32)
    save(fig, "gemma_compare_all_batches")


if __name__ == "__main__":
    main()
