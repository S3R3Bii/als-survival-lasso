"""Render the three report figures from aggregate tables, in PNG and vector PDF."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter, PercentFormatter
import numpy as np
import pandas as pd

from cohort import LABELS
from source import ROOT

DATA = ROOT / "results"
OUT = ROOT / "figures"
INK = "#192E42"
MUTED = "#4D6171"
GRID = "#DCE3E7"
TEAL = "#007269"
ORANGE = "#AE5625"
BLUE = "#365F94"
SOURCE = "Source: CReATe Consortium, Dryad 10.5061/dryad.ttdz08ktb."
PALETTE = {"Clinical reference": MUTED, "Clinical LASSO": BLUE, "Clinical + serum LASSO": TEAL,
           "Training Kaplan-Meier": "#71637C"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": MUTED, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.axisbelow": True, "savefig.facecolor": "white"})


def header(fig, title, subtitle):
    fig.text(.055, .945, title, fontsize=21, weight="bold", va="top")
    fig.text(.055, .855, subtitle, fontsize=11.5, color=MUTED, va="top")


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def performance():
    ci = pd.read_csv(DATA / "concordance.csv").set_index("measure")
    brier = pd.read_csv(DATA / "brier_12_month.csv").set_index("model")
    cohort = json.loads((DATA / "cohort.json").read_text())
    fig = plt.figure(figsize=(11, 5.9))
    header(fig, "Blood markers improved risk ranking",
           f"Held-out ALS cohort  ·  {cohort['test_people']} participants  ·  {cohort['test_events']} composite endpoints")
    left = fig.add_axes([.25, .32, .32, .35])
    right = fig.add_axes([.66, .32, .27, .35])
    labels = ["Clinical + serum LASSO", "Clinical LASSO", "Clinical reference", "Training Kaplan-Meier"]
    for ax in [left, right]:
        ax.set_ylim(3.55, -.65)
        ax.grid(axis="x", color=GRID, lw=.8)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=10)
        ax.set_yticks(range(4))
    left.set_yticklabels(["Clinical + serum LASSO", "Clinical LASSO", "Clinical reference", "One cohort probability"])
    right.set_yticklabels([])
    for i, label in enumerate(labels):
        if label in ci.index:
            row = ci.loc[label]
            left.plot([row.lower, row.upper], [i, i], color=PALETTE[label], lw=2.3, solid_capstyle="round")
            left.scatter(row.estimate, i, color=PALETTE[label], s=55, zorder=4)
        value = brier.loc[label, "brier_score"]
        right.scatter(value, i, color=PALETTE[label], s=65, zorder=4)
        right.annotate(f"{value:.3f}", (value,i), xytext=(8,0), textcoords="offset points",
                       va="center", fontsize=10, color=PALETTE[label])
    left.text(.52, 3, "Same score for everyone", fontsize=9.5, va="center", color=MUTED)
    left.axvline(.5, color=MUTED, ls=":", lw=1.1)
    left.set_xlim(.48,.86)
    left.set_xticks([.5,.6,.7,.8])
    left.set_title("Ranking over follow-up", loc="left", weight="bold", fontsize=13, pad=11)
    left.set_xlabel("Concordance (higher is better)", labelpad=6)
    right.set_xlim(.119,.146)
    right.set_xticks([.12,.13,.14])
    right.set_title("12-month prediction error", loc="left", weight="bold", fontsize=13, pad=11)
    right.set_xlabel("Brier score (lower is better)", labelpad=6)
    delta = ci.loc["Serum LASSO minus Clinical LASSO"]
    fig.text(.055,.16, f"Adding serum to clinical LASSO changed concordance by {delta.estimate:+.3f} "
             f"(paired 95% interval {delta.lower:+.3f} to {delta.upper:+.3f}).", fontsize=11, weight="bold")
    fig.text(.055,.095, "Bars show 95% test-participant bootstrap intervals with the fitted models held fixed.", fontsize=10, color=MUTED)
    fig.text(.055,.048, SOURCE, fontsize=9, color=MUTED)
    save(fig, "model-performance")


def shrinkage():
    path = pd.read_csv(DATA / "coefficient_path.csv")
    coef = pd.read_csv(DATA / "coefficients.csv").query("model == 'Clinical + serum LASSO'").sort_values("coefficient_per_sd")
    tuning = pd.read_csv(DATA / "tuning.csv")
    chosen = tuning.loc[(tuning.model == "Clinical + serum LASSO") & tuning.chosen, "penalty"].item()
    colors = {"log2_nfl": TEAL, "log2_pnfh": ORANGE}
    fig = plt.figure(figsize=(11, 6.5))
    header(fig, "What the LASSO penalty retained",
           "Baseline clinical and serum measurements  ·  training participants only")
    a = fig.add_axes([.095,.27,.405,.40])
    b = fig.add_axes([.755,.27,.19,.40])
    for feature, d in path.groupby("feature"):
        serum = feature in colors
        a.plot(d.penalty, d.coefficient, color=colors.get(feature, "#9AA9B5"), lw=2.8 if serum else 1.25,
               zorder=3 if serum else 2, linestyle="--" if feature == "log2_pnfh" else "-")
    a.axhline(0, color=MUTED, lw=.8)
    a.axvline(chosen, color=INK, lw=1.2, linestyle=":")
    a.annotate("Chosen", (chosen,.79), xycoords=("data","axes fraction"), xytext=(-4,0),
               textcoords="offset points", ha="right", fontsize=9)
    a.set_xscale("log")
    a.set_xlim(.35,.0022)
    a.set_xticks([.32,.08,.02,.005], [".32",".08",".02",".005"])
    a.xaxis.set_minor_formatter(NullFormatter())
    a.set_xlabel("Penalty strength (stronger on the left)")
    a.set_ylabel("Cox coefficient per SD")
    a.grid(axis="y", color=GRID, lw=.8)
    a.set_title("Coefficients across penalties", loc="left", weight="bold", fontsize=13, pad=10)
    handles = [Line2D([],[],color=TEAL,lw=2.6,label="Serum NfL"),Line2D([],[],color=ORANGE,lw=2.6,ls="--",label="Serum pNfH"),
               Line2D([],[],color="#8697A5",lw=1.5,label="Clinical")]
    a.legend(handles=handles, loc="upper left", frameon=False, fontsize=9)
    b.axvline(0, color=MUTED, lw=1)
    for i, row in enumerate(coef.itertuples()):
        color = colors.get(row.feature, "#718392")
        b.hlines(i, min(0, row.coefficient_per_sd), max(0,row.coefficient_per_sd), color=color, lw=1.4)
        b.scatter(row.coefficient_per_sd, i, color=color, s=45, zorder=3)
    b.set_yticks(range(len(coef)),[LABELS[f] for f in coef.feature], fontsize=9.4)
    b.tick_params(axis="y", length=0, pad=6)
    b.spines["left"].set_visible(False)
    b.set_xlim(-.38,.78)
    b.set_xticks([-.25,0,.25,.50,.75], ["−.25","0",".25",".50",".75"])
    b.set_xlabel("Cox coefficient per SD")
    b.set_title("At the chosen penalty", loc="center", weight="bold", fontsize=13, pad=10)
    fig.text(.055,.147, f"The selected penalty ({chosen:.4f}) retained {int((coef.coefficient_per_sd != 0).sum())} of {len(coef)} predictors. "
             "Positive coefficients indicate higher fitted risk.", fontsize=10.7)
    fig.text(.055,.093, "SD = one training standard deviation after imputation. Both serum measurements were log-transformed.", fontsize=10, color=MUTED)
    fig.text(.055,.044, SOURCE, fontsize=9, color=MUTED)
    save(fig, "lasso-coefficients")


def survival():
    curves = pd.read_csv(DATA / "survival_curves.csv")
    counts = pd.read_csv(DATA / "at_risk.csv")
    fig = plt.figure(figsize=(9.3,7))
    header(fig, "Event-free follow-up by model score",
           "Held-out participants grouped using the median score from training")
    ax = fig.add_axes([.245,.41,.68,.32])
    table = fig.add_axes([.245,.205,.68,.105], sharex=ax)
    for i, (name,color,style) in enumerate([("Lower model score",BLUE,"-"),("Higher model score",ORANGE,"--")]):
        g = curves[curves.group.eq(name)]
        ax.fill_between(g.month, g.lower, g.upper, step="post", color=color, alpha=.13, linewidth=0)
        ax.step(g.month, g.event_free, where="post", color=color, lw=2.5, ls=style, label=name)
        table.text(-.03, 1-i,name, transform=table.get_yaxis_transform(),ha="right",va="center",fontsize=10,color=color)
        for row in counts[counts.group.eq(name)].itertuples():
            table.text(row.month,1-i,str(row.at_risk),ha="center",va="center",color=color)
    ax.set_ylim(0,1.05)
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_ylabel("Estimated event-free proportion")
    ax.set_xlim(-.25,24.3)
    ax.set_xticks([0,6,12,18,24])
    ax.set_xlabel("Months since baseline")
    ax.grid(axis="y",color=GRID,lw=.8)
    ax.legend(frameon=False,loc="lower left",fontsize=10)
    table.set_ylim(-.55,2)
    table.axis("off")
    table.text(-.03,1.8,"Number at risk",transform=table.get_yaxis_transform(),ha="right",fontsize=10,weight="bold")
    fig.text(.055,.146,"Endpoint: permanent assisted ventilation, tracheostomy, or death. Shading shows pointwise 95% intervals.",fontsize=10)
    fig.text(.055,.096,"Few higher-score participants remained under observation at 24 months. The tail is especially uncertain.",fontsize=10,color=MUTED)
    fig.text(.055,.045,SOURCE,fontsize=9,color=MUTED)
    save(fig, "event-free-survival")


if __name__ == "__main__":
    performance()
    shrinkage()
    survival()
    print("Rendered PNG and vector PDF versions of three figures.")
