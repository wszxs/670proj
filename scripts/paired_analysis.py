"""Weekly paired uncertainty and figures for stage 07 and the exploratory replay. Generated with OpenAI Codex."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.poisson_experiment import ROOT


OUT = ROOT / "results/paired"
TEAL, BLUE, RED, GREY = "#007467", "#305789", "#b04b32", "#52616a"
METHODS = {"knn_mean": "kNN (primary)", "forest_mean": "Random forest", "training_median": "Training median",
           "poisson_mean": "Poisson", "pool_type_mean": "Pool / type mean"}


def save(fig, name):
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def formal_figure():
    vals = json.loads((ROOT / "results/random_forest/validation.json").read_text())["validation_metrics"]
    test = json.loads((ROOT / "results/final/test.json").read_text())["metrics"]
    table = pd.DataFrame([(label, vals[k]["mae"], test[k]["mae"]) for k, label in METHODS.items()],
                         columns=["method", "validation", "holdout"])
    table.to_csv(OUT / "stage07_plot_data.csv", index=False)
    fig, ax = plt.subplots(figsize=(8.5, 3.8), layout="constrained")
    rows = np.arange(len(table))
    ax.hlines(rows, table.validation, table.holdout, color="#c5cfd2", lw=3)
    for name, color, shift, label in [("validation", BLUE, 0.15, "2025 validation (3,783)"),
                                       ("holdout", TEAL, -0.16, "2026 Jan–Aug test (4,859)")]:
        ax.scatter(table[name], rows, color=color, label=label, s=60, zorder=3)
        for y, value in enumerate(table[name]):
            ax.text(value, y+shift, f"{value:.3f}", ha="center", va="baseline" if shift<0 else "top", fontsize=9, color=color)
    ax.set(yticks=rows, yticklabels=table.method, ylim=(4.55,-.62), xlim=(4.45,5.6),
           xlabel="Mean absolute error (participants per class)  ·  lower is better")
    ax.set_title("The training median led on the 2026 holdout", loc="left", weight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(.5,-.24), ncol=2, frameon=False)
    save(fig, "01_frozen_models.png")


def intervals(f):
    # Each local calendar week receives one independent positive bootstrap weight.
    # Positive weights retain every observed pool in every pool-equal replicate.
    panel = f.groupby(["week","pool"]).gain.agg(["size","sum"])
    counts = panel["size"].unstack(fill_value=0).to_numpy()
    gains = panel["sum"].unstack(fill_value=0).to_numpy()
    rng = np.random.default_rng(670)
    weights = rng.exponential(size=(20000, len(counts)))
    n, g = weights @ counts, weights @ gains
    draws = {"lesson_weighted": g.sum(axis=1)/n.sum(axis=1), "equal_pool": (g/n).mean(axis=1)}
    points = {"lesson_weighted": f.gain.mean(), "equal_pool": f.groupby("pool").gain.mean().mean()}
    return pd.DataFrame([dict(weighting=key, gain=points[key], lower=np.quantile(v,.025),
                              upper=np.quantile(v,.975)) for key,v in draws.items()])


def replay_figures(f, ci, pools):
    months = f.groupby("month").gain.agg(n="size", gain="mean")
    months.to_csv(OUT / "monthly_gain.csv")
    fig, (a,b) = plt.subplots(1,2,figsize=(10,4.1),layout="constrained",
                              gridspec_kw={"width_ratios":[1.3,1]})
    a.bar(months.index, months.gain, color=[TEAL if v>=0 else RED for v in months.gain], width=.67)
    a.axhline(0,color=GREY,lw=.9)
    a.set(xticks=months.index, xticklabels="Jan Feb Mar Apr May Jun Jul Aug".split(),
          ylabel="MAE reduction (participants per class)", ylim=(-.16,.76))
    a.set_title("Improvement by month",loc="left",weight="bold")
    for i,v in months.gain.items():
        a.text(i,v+(.02 if v>=0 else -.018),f"{v:.2f}",ha="center",va="bottom" if v>=0 else "top",fontsize=9)
    b.axvline(0, color=GREY, ls="--", lw=1)
    for i,row in ci.iterrows():
        b.hlines(i,row.lower,row.upper,color=BLUE,lw=3)
        b.scatter(row.gain,i,s=65,color=BLUE,zorder=3)
        b.text(row.gain,i+.17,f"{row.gain:+.3f}  [{row.lower:+.3f}, {row.upper:+.3f}]",ha="center",fontsize=9)
    b.set(yticks=[0,1],yticklabels=["Per class","Per pool"],ylim=(-.45,1.5), xlabel="MAE reduction")
    b.set_title("Paired 95% intervals",loc="left",weight="bold")
    fig.suptitle("Adaptive correction versus rolling median  |  2026 replay",weight="bold")
    fig.supxlabel("Positive values favor correction. Intervals reweight whole calendar weeks.",fontsize=10,color=GREY)
    save(fig,"02_paired_gain.png")

    fig,ax=plt.subplots(figsize=(10,9.2),layout="constrained")
    q=pools.sort_values("gain")
    names=[s.title().replace(" Recreation Center"," Rec. Center") for s in q.index]
    ax.axvline(0,color=GREY,lw=1)
    ax.hlines(range(len(q)),0,q.gain,color="#cbd2d5",lw=2)
    ax.scatter(q.gain,range(len(q)),s=32,color=[TEAL if v>0 else RED if v<0 else GREY for v in q.gain])
    ax.set(yticks=range(len(q)),yticklabels=[f"{s}  ({n:,})" for s,n in zip(names,q.n)],
           xlabel="Baseline MAE minus adaptive-correction MAE (participants per class)")
    ax.set_title("Gains vary across 27 pool labels",loc="left",weight="bold",fontsize=17)
    fig.supxlabel("January–August 2026 replay. Lesson counts appear in parentheses.",fontsize=10,color=GREY)
    save(fig,"03_pool_gains.png")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    p=pd.read_csv(ROOT / "results/median_routes/replay_predictions.csv",index_col="lesson_id")
    targets=pd.read_csv(ROOT / "data/processed/test_targets.csv",index_col="lesson_id")
    if set(p.index)!=set(targets.index) or not np.array_equal(p.actual,targets.loc[p.index,"total_attendance"]):
        raise ValueError("Replay and test outcomes differ")
    dates=pd.to_datetime(targets.loc[p.index,"start_local"].str[:10])
    f=p.assign(week=dates.dt.to_period("W-SUN").dt.start_time, month=dates.dt.month)
    fixed=f.global_median+.5*(f.residual-f.global_median)*(f.coverage!="unseen")
    if not np.allclose(fixed,f.gated_residual,atol=1e-12,rtol=0):
        raise ValueError("Expected identical fixed and adaptive replay forecasts")
    f["gain"]=(f.actual-f.global_median).abs()-(f.actual-f.gated_residual).abs()
    pools=f.groupby("pool").gain.agg(n="size",total_gain="sum",gain="mean")
    pools.to_csv(OUT / "pool_gains.csv")
    ci=intervals(f)
    ci.to_csv(OUT / "paired_intervals.csv",index=False)
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.spines.left":False,"axes.spines.bottom":False,"axes.axisbelow":True,
                         "axes.grid":True,"axes.grid.axis":"x","grid.color":"#e5eaec",
                         "ytick.major.size":0,"xtick.major.size":0,"axes.titlepad":12})
    formal_figure()
    replay_figures(f,ci,pools)
    print(len(f),f.week.nunique(),ci.to_string(index=False))


if __name__=="__main__":
    main()
