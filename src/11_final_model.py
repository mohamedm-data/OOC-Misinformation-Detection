"""Step 11: lock the final model and summarise the whole modelling progression.

Runs from committed files only (outputs/metrics/results.json and outputs/metrics/step9_scores.npz), so it needs no
data download and takes a few seconds.

Final model: swap-aware LightGBM from step 9 (2,049 CLIP pair features + 15 swap-aware features). It is chosen on
stability, not on the single highest test AUC: across 5 seeds it has the smallest spread and the smallest
train-vs-validation gap of all models (step 10), and it is one model instead of the MLP + LightGBM ensemble.
Following the instructor's feedback, about 0.7 on the CLIP text-image swaps is treated as sufficient.

Outputs:
  - results.json key "final_model_lock": selection reasons, test metrics, and decision thresholds fixed on
    validation genuine pairs at 5% and 10% false alarms (the app's operating points), with bootstrap CIs.
  - outputs/figures/fig_progression.png: test ROC-AUC at every modelling stage, overall and on the CLIP
    text-image swaps.
"""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

from common import FIG, METRICS, N_BOOT, SEED, update_results

FINAL = "LightGBM + swap features"
SWAP = "semantics_clip_text_image"
FPR_TARGETS = [0.05, 0.10]


def operating_point(y_val, s_val, y_te, s_te, meth, f, rng):
    thr = float(np.quantile(s_val[y_val == 0], 1 - f))
    pred = s_te >= thr

    def rates(idx):
        yy, pp = y_te[idx], pred[idx]
        tp, fp = (pp & (yy == 1)).sum(), (pp & (yy == 0)).sum()
        return tp / max((yy == 1).sum(), 1), fp / max((yy == 0).sum(), 1), tp / max(tp + fp, 1)

    out = {"threshold": thr}
    for g in ["all"] + sorted(np.unique(meth)):
        rows = np.arange(len(y_te)) if g == "all" else np.where(meth == g)[0]
        tpr, fpr, prec = rates(rows)
        boot = np.array([rates(rng.choice(rows, len(rows)))[0] for _ in range(N_BOOT)])
        out[g] = {"fakes_caught": float(tpr), "fakes_caught_ci95": [float(np.quantile(boot, 0.025)),
                                                                     float(np.quantile(boot, 0.975))],
                  "false_alarms": float(fpr), "precision": float(prec)}
    return out


def main():
    res = json.load(open(METRICS / "results.json"))
    d = np.load(METRICS / "step9_scores.npz", allow_pickle=True)
    y_val, y_te, meth = d["y_val"], d["y_test"], d["method_test"].astype(str)
    s_val, s_te = d["val__" + FINAL], d["test__" + FINAL]
    rng = np.random.default_rng(SEED)

    lg = res["nonlinear_and_swaps"]["swap_aware"]["lightgbm_swapaware"]
    stab = res["stability_roc"]["seed_stability"]
    cv = res["stability_roc"]["grouped_cv"]["models"]
    lock = {
        "model": "swap-aware LightGBM (step 9)",
        "files": ["outputs/models/lgbm_swapaware.txt", "outputs/models/swap_adapters.pt",
                  "outputs/models/swap_feature_banks.npz"],
        "inputs": "CLIP ViT-B/32 image and caption embeddings -> 2,049 pair features + 15 swap-aware features",
        "selected_on": "stability across seeds and grouped CV folds, and train-vs-validation gap (not test AUC)",
        "alternatives": {
            "ensemble_mlp_lightgbm_test_auc_single_run":
                res["nonlinear_and_swaps"]["swap_aware"]["ensemble_swapaware"]["test"]["all"]["roc_auc"],
            "train_minus_val_gap": {k: stab[k]["train_minus_val_auc"]["mean"]
                                    for k in stab if "train_minus_val_auc" in stab[k]},
        },
        "test": {g: {k: lg["test"][g][k] for k in ["roc_auc", "roc_auc_ci95", "accuracy", "f1"]} for g in lg["test"]},
        "seed_test_auc": {g: [stab["lightgbm_swapaware"]["test"][g]["mean"], stab["lightgbm_swapaware"]["test"][g]["sd"]]
                          for g in ["all", SWAP]},
        "grouped_cv_auc": {g: [cv["lightgbm_swapaware"][g]["mean"], cv["lightgbm_swapaware"][g]["sd"]]
                           for g in ["all", SWAP]},
        "test_auc_recomputed": float(roc_auc_score(y_te, s_te)),
        "operating_points": {f"val_fpr_{int(f * 100)}pct": operating_point(y_val, s_val, y_te, s_te, meth, f, rng)
                             for f in FPR_TARGETS},
    }
    update_results("final_model_lock", lock)

    # ---------------- progression figure (same 2,400 curated test pairs throughout)
    stages = [
        ("Cosine\nbaseline", roc_auc_score(y_te, d["test__cosine_baseline"]),
         roc_auc_score(y_te[meth == SWAP], d["test__cosine_baseline"][meth == SWAP])),
        ("LogReg\n19k subset", res["logistic_regression"]["test"]["all"]["roc_auc"],
         res["logistic_regression"]["test"][SWAP]["roc_auc"]),
        ("MLP\n19k subset", res["mlp_draft"]["test"]["all"]["roc_auc"], res["mlp_draft"]["test"][SWAP]["roc_auc"]),
    ]
    for label, key in [("LogReg\nfull 71k", "LogReg full (step 8)"), ("MLP\nfull 71k", "MLP full (step 8)"),
                       ("Swap-aware\nLightGBM", FINAL)]:
        s = d["test__" + key]
        stages.append((label, roc_auc_score(y_te, s), roc_auc_score(y_te[meth == SWAP], s[meth == SWAP])))
    lock_prog = {lab.replace("\n", " "): {"all": float(a), SWAP: float(b)} for lab, a, b in stages}
    update_results("progression", lock_prog)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(len(stages))
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    for vals, lab, c, m in [([s[1] for s in stages], "All methods", "#2a78b5", "o"),
                            ([s[2] for s in stages], "CLIP text-image swaps", "#d1495b", "s")]:
        ax.plot(x, vals, marker=m, c=c, lw=2, label=lab)
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.018, f"{v + 1e-9:.3f}", ha="center", fontsize=8, color=c)
    ax.axhline(0.5, ls=":", c="grey", lw=1)
    ax.axhline(0.7, ls="--", c="#4a9d5b", lw=1, label="0.7 (sufficient per instructor)")
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in stages], fontsize=8)
    ax.set_ylim(0.4, 0.92)
    ax.set_ylabel("test ROC-AUC (2,400 curated pairs)", fontsize=8)
    ax.set_title("Modelling progression: every stage on the same test pairs", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=3)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_progression.png", dpi=200)
    plt.close(fig)

    op = lock["operating_points"]
    print(f"final model test AUC {lock['test_auc_recomputed']:.4f}")
    for k, v in op.items():
        print(f"{k}: threshold {v['threshold']:.3f}, fakes caught {v['all']['fakes_caught']:.3f} "
              f"{v['all']['fakes_caught_ci95']}, false alarms {v['all']['false_alarms']:.3f}, "
              f"precision {v['all']['precision']:.3f}, swaps caught {v[SWAP]['fakes_caught']:.3f}")
    for lab, v in lock_prog.items():
        print(f"{lab:22s} {v['all']:.3f} {v[SWAP]:.3f}")


if __name__ == "__main__":
    main()
