"""The data figures of the paper, drawn at their printed width (129 mm) with 8 pt lettering. Called from notebook/paper07_analysis.ipynb."""
import matplotlib.pyplot as plt, numpy as np
WIDTH = 129 / 25.4; COL = ["#0072b2", "#d55e00", "#009e73"]; GREY = "#777777"; MARK = ["o", "s", "^"]
STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"], "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "lines.linewidth": 1.2, "legend.frameon": False, "pdf.fonttype": 42, "mathtext.fontset": "dejavusans"}

def panel(ax, s): ax.text(-.02, 1.03, s, transform=ax.transAxes, fontweight="bold", va="bottom", ha="right")
def finish(fig, path):
    if path: fig.savefig(path)
    return fig

def ties(shared, operational, options, path=None):
    """shared, operational: percent of tied groups per year; options: per year, the number of further options of every tied group."""
    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.15), gridspec_kw={"width_ratios": [1, 1.25]}, layout="constrained"); x = np.arange(3)
        for d, v, c, l in ((-.19, shared, "#404040", "Shared-topic"), (.19, operational, "#b0b0b0", "Operational")):
            a.bar(x + d, v, .36, color=c, label=l)
            for i, q in enumerate(v): a.text(i + d, q + 1.5, f"{q:.0f}", ha="center", va="bottom", fontsize=7)
        a.set_xticks(x, ["Year 1", "Year 2", "Year 3"]); a.set(ylabel="Tied groups (%)", ylim=(0, 125), yticks=range(0, 101, 25)); a.legend(ncol=2, loc="upper center", columnspacing=.8, handlelength=1.0, handletextpad=.4, borderaxespad=0, fontsize=7.5); a.tick_params(axis="x", length=0)
        m = max(max(o) for o in options)
        for o, c, k, i in zip(options, COL, MARK, (1, 2, 3)): b.plot(range(1, m + 1), [100 * sum(z == q for z in o) / len(o) for q in range(1, m + 1)], color=c, marker=k, ms=3.2, label=f"Year {i}", clip_on=False)
        b.set(xlabel="Other options of a tied group", ylabel="Share of tied groups (%)", xticks=range(1, m + 1), ylim=(0, 55)); b.legend(); panel(a, "a"); panel(b, "b"); return finish(fig, path)

def ratings(rows, items, path=None):
    """rows: list of (label, estimate, low, high, bold) in percent or None for a gap; items: per year, arrays (rank, share, low, high) in percent."""
    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 3.5), gridspec_kw={"width_ratios": [1, 1.25]}, layout="constrained"); y, tk = 0, []
        for r in rows:
            if r is None: y -= .5; continue
            y -= 1; c = "#000000" if r[4] else COL[0]; a.plot(r[2:4], [y, y], color=c, lw=1.9 if r[4] else 1.1); a.plot(r[1], y, "D" if r[4] else "o", color=c, ms=4.4 if r[4] else 3.2); tk.append((y, r[0]))
        a.axvline(50, color=GREY, ls="--", lw=.8, zorder=0); a.set_yticks([t[0] for t in tk], [t[1] for t in tk]); a.tick_params(axis="y", length=0); a.set(xlabel="Model's project chosen (%)", xlim=(22, 68), xticks=(30, 40, 50, 60))
        for (r, s, lo, hi), c, k, i in zip(items, COL, MARK, (1, 2, 3)): b.vlines(r, lo, hi, color=c, lw=.7, alpha=.55); b.plot(r, s, k, ms=2.8, color=c, label=f"Year {i}")
        b.axhline(50, color=GREY, ls="--", lw=.8, zorder=0); b.set(xlabel="Items, ordered by share", ylabel="Model's project chosen (%)", ylim=(0, 100), xlim=(-1, 75)); b.legend(loc="upper left", handletextpad=.3); panel(a, "a"); panel(b, "b"); return finish(fig, path)

def position(mid, low, high, path=None):
    """Three curves in percent over the positions: model's project chosen, agreement with the others, no real difference."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(WIDTH, 2.3), layout="constrained"); x = range(1, len(mid[0]) + 1)
        for j, c, l, ls in ((1, COL[1], "Agreement with the other participants", "-"), (0, COL[0], "Model's project chosen", "--"), (2, COL[2], "No real difference", ":")): ax.fill_between(x, low[j], high[j], color=c, alpha=.18, lw=0); ax.plot(x, mid[j], color=c, ls=ls, lw=1.5, label=l)
        ax.axhline(50, color=GREY, lw=.6, zorder=0); ax.set(xlabel="Position of the item in the task", ylabel="Ratings (%)", xlim=(1, len(mid[0])), ylim=(0, 100), xticks=(1, 4, 8, 12, 16, 20, 24, 28)); fig.legend(ncol=3, loc="outside upper center", columnspacing=1.2, handlelength=1.8); return finish(fig, path)
