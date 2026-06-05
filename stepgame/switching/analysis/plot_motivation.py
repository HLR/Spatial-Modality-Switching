"""
Motivation plot for the switching paper.

Uses the Qwen3-32B StepGame trust-eval run (same file the notebook loads as
SWITCH_FILE):
    metric/t1rust_eval_finalqwen3_32b_v2.json

For each binned slice of trustworthiness / complexity, we report three numbers:
  - text-only accuracy       (lm_correct.baseline_symbolic_text_only)
  - grid-only accuracy       (grid_correct)
  - adaptive-switch accuracy (text if rule says don't switch, else grid)

Switching rule (matches the notebook):
    switch UNLESS (complexity < tau_c) AND (trust >= tau_t)
    tau_t = 0.7, tau_c = 0.55
"""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── Config ──────────────────────────────────────────────────────────────────
SWITCH_FILE = "/home/ubuntu/switch/metric/t1rust_eval_finalqwen3_32b_v2.json"
OUT_PNG     = "/home/ubuntu/switch/motivation_trust_complexity.png"
TAU_T       = 0.7
TAU_C       = 0.55

# Colors (match notebook palette)
TEXT_COLOR    = "#B1D8B7"
GRID_COLOR    = "#18453B"
ADAPT_COLOR   = "#1E6B5A"
THRESH_COLOR  = "#C44E52"
LABEL_COLOR   = "#18453B"

# ── Load multi-object JSON stream ───────────────────────────────────────────
def load_records(path):
    with open(path, encoding="utf-8") as f:
        blob = f.read()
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


records = load_records(SWITCH_FILE)

# ── Extract per-instance signals ────────────────────────────────────────────
trust, cmpx, text_ok, grid_ok, adapt_ok = [], [], [], [], []
for r in records:
    sc = r.get("scores") or {}
    lm = r.get("lm_correct") or {}
    if "trustworthiness_score" not in sc:
        continue
    t = sc["trustworthiness_score"]
    c = sc["complexity_score"]
    txt = bool(lm.get("baseline_symbolic_text_only", False))
    grd = bool(r.get("grid_correct", False))
    would_switch = not (c < TAU_C and t >= TAU_T)
    ad = grd if would_switch else txt

    trust.append(t); cmpx.append(c)
    text_ok.append(txt); grid_ok.append(grd); adapt_ok.append(ad)

trust   = np.asarray(trust)
cmpx    = np.asarray(cmpx)
text_ok = np.asarray(text_ok, dtype=float)
grid_ok = np.asarray(grid_ok, dtype=float)
adapt_ok = np.asarray(adapt_ok, dtype=float)
N = len(trust)
print(f"loaded {N} records  |  text={text_ok.mean():.3f}  "
      f"grid={grid_ok.mean():.3f}  adaptive={adapt_ok.mean():.3f}")

# ── Bin by signal, compute accuracy per bin ─────────────────────────────────
def bin_accuracy(signal, edges):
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


trust_edges = np.array([0.30, 0.50, 0.70, 0.85, 1.0001])
cmpx_edges  = np.array([0.15, 0.30, 0.42, 0.52, 0.65])

t_x, t_n, t_text, t_grid, t_adapt = bin_accuracy(trust, trust_edges)
c_x, c_n, c_text, c_grid, c_adapt = bin_accuracy(cmpx,  cmpx_edges)

print("\nTrust bins:")
for x, n, a, b, c in zip(t_x, t_n, t_text, t_grid, t_adapt):
    print(f"  center={x:.2f}  n={n:3d}  text={a:5.1f}  grid={b:5.1f}  adapt={c:5.1f}")
print("\nComplexity bins:")
for x, n, a, b, c in zip(c_x, c_n, c_text, c_grid, c_adapt):
    print(f"  center={x:.2f}  n={n:3d}  text={a:5.1f}  grid={b:5.1f}  adapt={c:5.1f}")

# ── Plot ────────────────────────────────────────────────────────────────────
plt.rcParams["font.family"] = "DejaVu Sans"
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
fig.patch.set_facecolor("white")

def panel(ax, xs, ns, text_a, grid_a, adapt_a, title, xlabel,
         thresh=None, thresh_label=None):
    ax.set_facecolor("white")
    ax.plot(xs, text_a,  marker="o", lw=2.0, color=TEXT_COLOR,
            markeredgecolor="#6FAE78", markersize=7, label="Text-only")
    ax.plot(xs, grid_a,  marker="s", lw=2.0, color=GRID_COLOR,
            markersize=6, label="Grid-only")
    ax.plot(xs, adapt_a, marker="D", lw=2.4, color=ADAPT_COLOR,
            markersize=6.5, label="Adaptive switch")
    if thresh is not None:
        ax.axvline(thresh, color=THRESH_COLOR, lw=1.0, ls="--", alpha=0.7)
        ax.text(thresh, 6, thresh_label, color=THRESH_COLOR, fontsize=8,
                ha="center", va="bottom",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5))

    # bin counts above x ticks
    for x, n in zip(xs, ns):
        ax.text(x, -8, f"n={n}", ha="center", va="top",
                fontsize=7, color="#666")

    ax.set_ylim(0, 104)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 20)],
                       fontsize=8, color=LABEL_COLOR)
    ax.set_xlabel(xlabel, fontsize=9, color=LABEL_COLOR, labelpad=14)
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


panel(axes[0], t_x, t_n, t_text, t_grid, t_adapt,
      title="Accuracy vs. Trustworthiness",
      xlabel="Trustworthiness score (binned)",
      thresh=TAU_T, thresh_label=f"$\\tau_t$={TAU_T}")
axes[0].set_ylabel("Accuracy", fontsize=9, color=LABEL_COLOR)

panel(axes[1], c_x, c_n, c_text, c_grid, c_adapt,
      title="Accuracy vs. Complexity",
      xlabel="Complexity score (binned)",
      thresh=TAU_C, thresh_label=f"$\\tau_c$={TAU_C}")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3,
           fontsize=8.5, frameon=False, labelcolor=LABEL_COLOR,
           bbox_to_anchor=(0.5, -0.04))

fig.suptitle("Qwen3-32B on StepGame: when text reasoning fails, "
             "complexity and trust predict it",
             fontsize=10, color=LABEL_COLOR, y=1.02)

plt.tight_layout(rect=[0, 0.06, 1, 1])
plt.savefig(OUT_PNG, dpi=300, bbox_inches="tight", facecolor="white")
print(f"\nsaved -> {OUT_PNG}")
