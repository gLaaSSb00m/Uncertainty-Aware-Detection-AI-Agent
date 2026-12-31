"""One figure per graph, comparing finished runs. Run from the project folder: python compare_llms.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = {"Qwen2.5 1.5B": "lemonade_run_v3",
        "Gemma 2 2B": "lemonade_run_gemma2_2b",
        "DeepSeek-R1 1.5B": "lemonade_run_r1_1.5b"}
OUT = Path("comparison_llms")
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
BARS = ["test_accuracy", "macro_f1", "ece", "nll", "brier", "auroc_error_entropy", "aurc", "parameters"]
LOWER_IS_BETTER = {"ece", "nll", "brier", "aurc", "parameters"}


def save(fig, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def new_figure(title, xlabel="", ylabel=""):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=0.3)
    return fig, ax


OUT.mkdir(exist_ok=True)
results = {k: json.loads((Path(d) / "metrics_summary.json").read_text()) for k, d in RUNS.items()}
history = {k: json.loads((Path(d) / "state.json").read_text())["history"] for k, d in RUNS.items()}
final = {k: json.loads((Path(d) / "final_results.json").read_text()) for k, d in RUNS.items()}
preds = {k: np.load(Path(d) / "test_predictions.npz") for k, d in RUNS.items()}

# 1. One bar chart per metric
for metric in BARS:
    values = [results[k][metric] for k in RUNS]
    better = "lower" if metric in LOWER_IS_BETTER else "higher"
    fig, ax = new_figure(f"{metric.replace('_', ' ')} ({better} is better)")
    bars = ax.bar(list(RUNS), values, color=COLORS)
    ax.bar_label(bars, labels=[f"{v / 1e6:.1f}M" if metric == "parameters" else f"{v:.4f}" for v in values])
    ax.margins(y=0.12)
    save(fig, f"bar_{metric}")

# 2. Reliability diagram (15 confidence bins; bins with fewer than 30 images are too noisy to plot)
fig, ax = new_figure("Reliability (test, calibrated)", "confidence", "accuracy")
ax.plot([0, 1], [0, 1], "--", color="gray", label="perfect")
for color, (name, p) in zip(COLORS, preds.items()):
    conf, correct = p["probs"].max(1), p["probs"].argmax(1) == p["labels"]
    bins = np.clip((conf * 15).astype(int), 0, 14)
    used = [b for b in range(15) if (bins == b).sum() >= 30]
    ax.plot([conf[bins == b].mean() for b in used], [correct[bins == b].mean() for b in used],
            "o-", color=color, label=name)
ax.legend()
save(fig, "reliability")

# 3. Risk-coverage
fig, ax = new_figure("Risk-coverage (lower is better)", "fraction of images kept", "error rate")
for color, (name, p) in zip(COLORS, preds.items()):
    order = np.argsort(-p["probs"].max(1), kind="stable")
    wrong = (p["probs"].argmax(1) != p["labels"])[order]
    risk = np.cumsum(wrong) / np.arange(1, len(wrong) + 1)
    coverage = np.arange(1, len(wrong) + 1) / len(wrong)
    ax.plot(coverage[99:], risk[99:], color=color, label=name)
ax.legend()
save(fig, "risk_coverage")

# 4. Best validation accuracy found so far during the search
fig, ax = new_figure("Search: best validation accuracy so far", "iteration", "validation accuracy")
for color, (name, h) in zip(COLORS, history.items()):
    acc = [r.get("val_accuracy") or 0 for r in h]
    ax.step([r["iteration"] for r in h], np.maximum.accumulate(acc), where="post", color=color, label=name)
ax.legend()
save(fig, "search_progress")

# 5. Final training curve
fig, ax = new_figure("Final training: validation accuracy", "epoch", "validation accuracy")
for color, (name, r) in zip(COLORS, final.items()):
    h = r.get("training_history")
    if h:
        ax.plot([e["epoch"] for e in h], [e["val_accuracy"] for e in h], color=color, label=name)
ax.legend()
save(fig, "val_accuracy")

print(f"Saved {len(list(OUT.glob('*.png')))} figures to {OUT}/")
for k in RUNS:
    print(k, {m: round(results[k][m], 4) for m in BARS})
