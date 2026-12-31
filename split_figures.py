"""Save every panel of the notebook's combined graphs as its own image, in <run>/figures/separate/.
Uses the notebook's own plotting functions. Run from the project folder: python split_figures.py"""
import contextlib
import io
import json

import matplotlib
matplotlib.use("Agg")

RUNS = ["lemonade_run_v3", "lemonade_run_gemma2_2b", "lemonade_run_r1_1.5b"]

nb = json.load(open("ai-agentic.ipynb", encoding="utf-8"))
ns = {"__name__": "__main__"}
with contextlib.redirect_stdout(io.StringIO()):
    # Only the imports (1), uncertainty metrics (21) and report functions (37). These cells just define things.
    # Never run other cells here: they start the search and the training.
    for i in (1, 21, 37):
        source = "".join(nb["cells"][i]["source"])
        assert i == 1 or "def calibration_metrics" in source or "def plot_reliability" in source, "notebook cells moved"
        exec(source, ns)

import matplotlib.pyplot as plt
from pathlib import Path


def split(make_figure, panel_names, out, size=(6, 4), count_labels=()):
    for i, name in enumerate(panel_names):
        fig = make_figure()
        ax = fig.axes[i]
        for other in [a for a in fig.axes if a is not ax]:
            other.remove()
        if fig._suptitle:
            fig._suptitle.remove()
            fig._suptitle = None
        ax.set_subplotspec(fig.add_gridspec(1, 1)[0])
        ax.tick_params(labelbottom=True)
        if not ax.get_xlabel():
            ax.set_xlabel("mean confidence in bin")
        if not ax.get_title():
            ax.set_title(name.replace("_", " ").capitalize())
        if name.endswith("counts"):          # the legend is on the curve panel, so repeat it here
            ax.legend(ax.get_lines(), count_labels, loc="upper left")
        fig.set_size_inches(*size)
        fig.tight_layout()
        ns["_save"](fig, out, name, False)


for run_dir in map(Path, RUNS):
    run = ns["_load_run"](run_dir)
    p, res = run["pred"], run["results"]
    history = run["state"]["history"]
    out = run_dir / "figures" / "separate"

    split(lambda: ns["plot_training_curves"](res["training_history"]),
          ["training_loss", "training_accuracy", "learning_rate"], out)
    split(lambda: ns["plot_search_progress"](history),
          ["search_val_accuracy", "search_combined_metric", "search_model_size"], out)
    split(lambda: ns["plot_uncertainty_histograms"](p),
          ["uncertainty_entropy", "uncertainty_mutual_info", "uncertainty_confidence"], out)

    bins, softmax = ns["reliability_bins"], ns["_softmax_np"]
    raw = softmax(p["logits"].astype("float64"))
    curves = {"before temperature scaling": bins(raw, p["labels"]), "calibrated": bins(p["probs"], p["labels"])}
    eces = {k: ns["calibration_metrics"](ns["torch"].from_numpy(v).float(), ns["torch"].from_numpy(p["labels"]))["ece"]
            for k, v in (("before temperature scaling", raw), ("calibrated", p["probs"]))}
    split(lambda: ns["plot_reliability"](curves, eces), ["reliability_curve", "reliability_counts"], out, (5.6, 4.6), list(curves))

    methods, method_eces = {}, {}
    for name, r in res["uncertainty"]["methods"].items():
        d = dict(ns["np"].load(run_dir / f"test_predictions_{name}.npz"))
        methods[name], method_eces[name] = bins(d["probs"], d["labels"]), r["test_mc"]["ece"]
    split(lambda: ns["plot_reliability"](methods, method_eces, "Reliability: MC dropout vs TTA"),
          ["methods_reliability_curve", "methods_reliability_counts"], out, (5.6, 4.6), list(methods))
    print(run_dir, len(list(out.glob("*.png"))), "images in", out)
