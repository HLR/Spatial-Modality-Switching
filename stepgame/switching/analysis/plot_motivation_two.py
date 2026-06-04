"""
Motivation plots (test set, val-best thresholds).

Reads the new test_results.jsonl (one JSON per line) produced by
run_switchstep_qwen32b.py. Grid baseline = grid_unified (84% pipeline).

Threshold:  tau_t = 0.95,  tau_c = 0.65  (val-best on extended 0.01 grid).
"""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SWITCH_FILE = "/home/ubuntu/switch/qwen32b_vllm_run/test_results.jsonl"

TEXT_COLOR   = "#9ED5A8"   # lightest visible green
GRID_COLOR   = "#3F9168"   # medium green
ADAPT_COLOR  = "#0E3B27"   # boldest / darkest green
THRESH_COLOR = "#C44E52"
LABEL_COLOR  = "#18453B"


def load_records(path):
    """Read JSONL OR concatenated-JSON files."""
    with open(path, encoding="utf-8") as f:
        blob = f.read()
    # Try JSONL first (one JSON per line)
    out = []
    looks_jsonl = True
    for line in blob.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except Exception:
            looks_jsonl = False
            out = []
            break
    if looks_jsonl and out:
        return out
    # Fallback to concatenated-JSON
    dec = json.JSONDecoder()
    out, i = [], 0
    while i < len(blob):
        rest = blob[i:].lstrip()
        if not rest:
            break
        i = len(blob) - len(rest)
        obj, end = dec.raw_decode(blob, i)
        out.append(obj)
        i = end
    return out


def extract(records, tau_t, tau_c):
    """Handle both schemas: new (scores.trust, text_correct) and old
    (scores.trustworthiness_score, lm_correct.baseline_symbolic_text_only)."""
    trust, cmpx, text_ok, grid_ok, adapt_ok = [], [], [], [], []
    for r in records:
        sc = r.get("scores") or {}
        # trust value
        if "trust" in sc:
            t = sc["trust"]
        elif "trustworthiness_score" in sc:
            t = sc["trustworthiness_score"]
        else:
            continue
        # complexity value
        if "complexity" in sc:
            c = sc["complexity"]
        elif "complexity_score" in sc:
            c = sc["complexity_score"]
        else:
            continue
        # text_correct
        if "text_correct" in r:
            txt = bool(r.get("text_correct"))
        else:
            lm = r.get("lm_correct") or {}
            txt = bool(lm.get("baseline_symbolic_text_only", False))
        # grid_correct
        gv = r.get("grid_correct", None)
        if isinstance(gv, bool):
            grd = gv
        elif isinstance(gv, str):
            grd = gv.strip().lower() == "true"
        else:
            grd = False
        would_switch = not (c < tau_c and t >= tau_t)
        ad = grd if would_switch else txt
        trust.append(t); cmpx.append(c)
        text_ok.append(txt); grid_ok.append(grd); adapt_ok.append(ad)
    return (np.asarray(trust), np.asarray(cmpx),
            np.asarray(text_ok, dtype=float),
            np.asarray(grid_ok, dtype=float),
            np.asarray(adapt_ok, dtype=float))


def bin_accuracy(signal, edges, text_ok, grid_ok, adapt_ok):
    centers, n_per, text_acc, grid_acc, adapt_acc = [], [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi == edges[-1]:
            mask = (signal >= lo) & (signal <= hi)
        else:
            mask = (signal >= lo) & (signal < hi)
        if mask.sum() == 0:
            continue
        centers.append((lo + hi) / 2)
        n_per.append(int(mask.sum()))
        text_acc.append(text_ok[mask].mean() * 100)
        grid_acc.append(grid_ok[mask].mean() * 100)
        adapt_acc.append(adapt_ok[mask].mean() * 100)
    return (np.asarray(centers), np.asarray(n_per),
            np.asarray(text_acc), np.asarray(grid_acc), np.asarray(adapt_acc))


# Adjusted for the new test data distribution (trust ∈ {0, 0.5, 0.67, 0.73, 0.80, 0.93, 1.0},
# cmplx range 0.09-0.69)
TRUST_EDGES = np.array([0.0, 0.50, 0.70, 0.95, 1.0001])
CMPX_EDGES  = np.array([0.05, 0.30, 0.42, 0.50, 0.58, 0.70])


def panel(ax, xs, ns, text_a, grid_a, adapt_a, title, xlabel,
          thresh, thresh_label, switch_side, switch_label):
    ax.set_facecolor("white")
    # Shade the "switch zone" — region where the policy decides to switch to grid.
    #   trust panel:      switch when trust < tau_t  (left of threshold)
    #   complexity panel: switch when complexity >= tau_c (right of threshold)
    xlo, xhi = (None, None)
    if switch_side == "left":
        xlo, xhi = ax.get_xlim()[0] if False else -1.0, thresh
    else:
        xlo, xhi = thresh, 2.0
    ax.axvspan(xlo, xhi, color="#F4C7A1", alpha=0.30, zorder=0)
    # zone label, anchored in axes (not data) coords so it always stays inside
    ax.text(0.5, 0.97, switch_label, transform=ax.transAxes,
            fontsize=7.5, color="#8A4A1F",
            ha="center", va="top", style="italic",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1.5))
    ax.plot(xs, text_a,  marker="o", lw=1.8, color=TEXT_COLOR,
            markeredgecolor="#5FAE78", markeredgewidth=0.8,
            markersize=7, label="Text-only")
    ax.plot(xs, grid_a,  marker="s", lw=2.2, color=GRID_COLOR,
            markeredgecolor=GRID_COLOR, markersize=6.5, label="Grid-only")
    ax.plot(xs, adapt_a, marker="D", lw=2.8, color=ADAPT_COLOR,
            markeredgecolor=ADAPT_COLOR, markersize=7.0,
            label="Adaptive switch")
    ax.axvline(thresh, color=THRESH_COLOR, lw=1.0, ls="--", alpha=0.7)
    ax.text(thresh, 6, thresh_label, color=THRESH_COLOR, fontsize=8,
            ha="center", va="bottom",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    for x, n in zip(xs, ns):
        ax.annotate(f"n={n}", xy=(x, 0), xycoords=("data", "axes fraction"),
                    xytext=(0, -22), textcoords="offset points",
                    ha="center", va="top", fontsize=7, color="#666")
    ax.set_ylim(0, 104)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 20)],
                       fontsize=8, color=LABEL_COLOR)
    ax.set_xlabel(xlabel, fontsize=9, color=LABEL_COLOR, labelpad=18)
    ax.tick_params(axis="x", labelsize=8, colors=LABEL_COLOR, length=0)
    ax.tick_params(axis="y", length=0)
    ax.yaxis.grid(True, color="#18453B", alpha=0.12, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=9.5, fontweight="bold",
                 color="white", pad=6,
                 bbox=dict(facecolor=LABEL_COLOR, edgecolor="none",
                           boxstyle="round,pad=0.35"))


def make_figure(records, tau_t, tau_c, suptitle, out_png):
    trust, cmpx, text_ok, grid_ok, adapt_ok = extract(records, tau_t, tau_c)
    N = len(trust)
    overall = (text_ok.mean(), grid_ok.mean(), adapt_ok.mean())
    sw_rate = float(np.mean([
        0.0 if (c < tau_c and t >= tau_t) else 1.0
        for t, c in zip(trust, cmpx)
    ]))
    print(f"\n[{out_png}]  tau_t={tau_t}  tau_c={tau_c}")
    print(f"  N={N}  text={overall[0]*100:.2f}  grid={overall[1]*100:.2f} "
          f"adaptive={overall[2]*100:.2f}  switch_rate={sw_rate*100:.2f}")

    t_x, t_n, t_text, t_grid, t_adapt = bin_accuracy(
        trust, TRUST_EDGES, text_ok, grid_ok, adapt_ok)
    c_x, c_n, c_text, c_grid, c_adapt = bin_accuracy(
        cmpx, CMPX_EDGES, text_ok, grid_ok, adapt_ok)

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.95), sharey=True)
    fig.patch.set_facecolor("white")

    panel(axes[0], t_x, t_n, t_text, t_grid, t_adapt,
          title="Accuracy vs. Trustworthiness",
          xlabel="Trustworthiness score (binned)",
          thresh=tau_t, thresh_label=f"$\\tau_t$={tau_t}",
          switch_side="left",
          switch_label="low trust  →  switch to grid")
    axes[0].set_ylabel("Accuracy", fontsize=9, color=LABEL_COLOR)
    axes[0].set_xlim(-0.02, 1.02)
    panel(axes[1], c_x, c_n, c_text, c_grid, c_adapt,
          title="Accuracy vs. Complexity",
          xlabel="Complexity score (binned)",
          thresh=tau_c, thresh_label=f"$\\tau_c$={tau_c}",
          switch_side="right",
          switch_label="high complexity  →  switch to grid")
    axes[1].set_xlim(0.0, 0.72)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               fontsize=8.5, frameon=False, labelcolor=LABEL_COLOR,
               bbox_to_anchor=(0.5, 0.01))

    fig.suptitle(suptitle, fontsize=9.5, color=LABEL_COLOR, y=0.97)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.84, bottom=0.30,
                        wspace=0.04)
    plt.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white",
                pad_inches=0.05)
    plt.close(fig)
    print(f"  saved -> {out_png}")


if __name__ == "__main__":
    records = load_records(SWITCH_FILE)
    print(f"Loaded {len(records)} records from {SWITCH_FILE}")
    # Recommended balanced threshold: both trust + complexity contribute
    make_figure(records, tau_t=0.95, tau_c=0.50,
                suptitle="Qwen3-32B / StepGame  (test n=1000, $\\tau_t$=0.95, $\\tau_c$=0.50)",
                out_png="/home/ubuntu/switch/motivation_t095_c050.png")
