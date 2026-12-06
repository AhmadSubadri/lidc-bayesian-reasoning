"""
Re-plot seluruh grafik hasil eksperimen v4 dalam Bahasa Inggris (300 DPI, Times New Roman IEEE)
langsung dari file CSV asli hasil run Google Colab di folder ini.
"""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

RES_DIR = Path(__file__).resolve().parent
FIG_DIR = RES_DIR / "figures_EN"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.5,
})

# Fig 1: copy English proposed framework if present
pf_en = RES_DIR / "gambar0_proposed_framework_EN.png"
if pf_en.exists():
    shutil.copy(pf_en, FIG_DIR / "fig1_proposed_framework_EN.png")

COLORS = {
    "TAN": "#0F766E",
    "HC-BIC-KBrev": "#1D4ED8",
    "HC-BIC": "#2563EB",
    "LogReg": "#DC2626",
    "RandForest": "#D97706",
    "NaiveBayes": "#6B7280",
}
MARKERS = {
    "TAN": "o",
    "HC-BIC-KBrev": "s",
    "HC-BIC": "^",
    "LogReg": "D",
    "RandForest": "v",
    "NaiveBayes": "x",
}
LABELS_MAP = {
    "TAN": "TAN (BN)",
    "HC-BIC-KBrev": "HC-BIC-KBrev (BN)",
    "HC-BIC": "HC-BIC (BN)",
    "LogReg": "Logistic Regression",
    "RandForest": "Random Forest",
    "NaiveBayes": "Naive Bayes",
}

# Fig 2: Missing Evidence (AUC & ECE on Protocol A1 and B)
M = pd.read_csv(RES_DIR / "missing_evidence_results.csv")
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), dpi=300)
models_plot = ["TAN", "HC-BIC-KBrev", "HC-BIC", "LogReg", "RandForest", "NaiveBayes"]
panels = [
    (axes[0], "A1", "auc", "(a) Protocol A1: ROC AUC"),
    (axes[1], "B",  "auc", "(b) Protocol B (Nodule): ROC AUC"),
    (axes[2], "A1", "ece", "(c) Protocol A1: Calibration (ECE)"),
]
for ax, proto, met, title in panels:
    sub = M[M.protocol == proto]
    for m in models_plot:
        g = sub[sub.model == m].groupby("k_missing")[met].mean()
        ls = "-" if m in ("TAN", "HC-BIC-KBrev", "HC-BIC") else "--"
        ax.plot(g.index, g.values, marker=MARKERS[m], markersize=4.5, ls=ls, lw=1.6,
                color=COLORS[m], label=LABELS_MAP[m])
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel("Number of Missing Attributes ($k$)")
    ax.set_ylabel("ROC AUC" if met == "auc" else "Expected Calibration Error (ECE)")
    ax.set_title(title, fontweight="bold")
    ax.grid(alpha=0.28, linestyle=":")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.06))
plt.tight_layout(rect=[0, 0.06, 1, 1])
fig.savefig(FIG_DIR / "fig2_missing_evidence_EN.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

# Fig 3: Protocol C 3-Class Predictive Entropy Boxplot
PC_df = pd.read_csv(RES_DIR / "cv_predictions_protokolC.csv")
sub_c = PC_df[PC_df.model == "HC-BIC-KBrev"]
fig, ax = plt.subplots(figsize=(4.8, 3.2), dpi=300)
groups_ent = [sub_c[sub_c.malignancy_raw == s]["entropy"].values for s in [1, 2, 3, 4, 5]]
bp = ax.boxplot(
    groups_ent,
    labels=["Score 1\n(Benign)", "Score 2\n(Benign)", "Score 3\n(Indet.)", "Score 4\n(Malig.)", "Score 5\n(Malig.)"],
    patch_artist=True,
    medianprops=dict(color="#111827", linewidth=1.6),
    flierprops=dict(marker="o", markersize=2.5, alpha=0.35),
)
for patch, c in zip(bp["boxes"], ["#DBEAFE", "#BFDBFE", "#FDE68A", "#FECACA", "#FCA5A5"]):
    patch.set_facecolor(c)
    patch.set_edgecolor("#334155")

ax.axhline(np.log2(3), ls="--", c="#64748B", lw=1.1, label=f"Max entropy ({np.log2(3):.2f} bits)")
ax.set_ylabel("Predictive Entropy $H(Y \\mid X)$ (bits)")
ax.set_title("3-Class Predictive Entropy by LIDC Malignancy Score (HC-BIC-KBrev)", fontweight="bold", fontsize=8.5)
ax.text(3, 1.48, "Peak uncertainty\n(Mann-Whitney $p = 2.59\\times 10^{-92}$)", ha="center", va="top",
        fontsize=7.3, color="#92400E", bbox=dict(boxstyle="round,pad=0.25", fc="#FFFBEB", ec="#D97706", lw=0.8))
ax.legend(loc="lower right", frameon=True, fontsize=7.5)
ax.grid(axis="y", alpha=0.28, linestyle=":")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig3_entropy_3class_EN.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

# Fig 4: Consensus Structure HC-BIC-KBrev (Protocol A1)
sd = pd.read_csv(RES_DIR / "stabilitas_sisi_dir_A1.csv")
keep = sd[(sd.algo == "HC-BIC-KBrev") & (sd.edge_conf >= 0.70)]
FEATS = ["subtlety", "internalStructure", "calcification", "sphericity", "margin", "lobulation", "spiculation", "texture"]
G = nx.DiGraph()
G.add_nodes_from(FEATS + ["malignant"])
for _, r in keep.iterrows():
    G.add_edge(r.src, r.dst, conf=r.edge_conf, dconf=r.dir_conf)

pos = {
    "malignant":         (0.0,  0.05),
    "spiculation":       (-1.05, 0.70),
    "lobulation":        (-1.15, -0.25),
    "calcification":     (0.0,  1.02),
    "subtlety":          (1.05, 0.65),
    "texture":           (1.12, -0.30),
    "margin":            (0.10, -0.95),
    "sphericity":        (1.05, -1.05),
    "internalStructure": (-1.05, -1.05),
}
fig, ax = plt.subplots(figsize=(5.4, 4.1), dpi=300)
nx.draw_networkx_nodes(
    G, pos,
    node_color=["#FCA5A5" if n == "malignant" else "#DBEAFE" for n in G.nodes()],
    edgecolors="#1E3A8A", linewidths=1.3, node_size=1850, ax=ax
)
pretty = {
    "malignant": "Malignancy", "internalStructure": "Internal\nStruct.", "calcification": "Calcification",
    "spiculation": "Spiculation", "lobulation": "Lobulation", "subtlety": "Subtlety",
    "texture": "Texture", "margin": "Margin", "sphericity": "Sphericity",
}
nx.draw_networkx_labels(G, pos, labels=pretty, font_size=7.6, font_weight="bold", ax=ax)
nx.draw_networkx_edges(
    G, pos,
    width=[1.0 + 2.2 * G[u][v]["conf"] for u, v in G.edges()],
    edge_color=["#B91C1C" if u == "malignant" else "#334155" for u, v in G.edges()],
    arrowsize=13, node_size=1850, connectionstyle="arc3,rad=0.08", ax=ax
)
edge_lbls = {(u, v): f"{G[u][v]['conf']:.2f} ({G[u][v]['dconf']:.0%})" for u, v in G.edges()}
nx.draw_networkx_edge_labels(
    G, pos, edge_labels=edge_lbls, font_size=6.6, label_pos=0.48,
    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), ax=ax
)
ax.set_title("Consensus Structure: HC-BIC-KBrev on Protocol A1 (Edge ≥ 0.70; Dir. Conf. in Parentheses)",
             fontweight="bold", fontsize=8.3)
ax.set_xlim(-1.50, 1.50)
ax.set_ylim(-1.38, 1.35)
ax.axis("off")
plt.tight_layout()
fig.savefig(FIG_DIR / "fig4_consensus_graph_EN.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

# Fig 5: Active Feature Acquisition (VoI) & DCA Protocol A2
voi_seq = pd.read_csv(RES_DIR / "tabel_voi_sequential_A1.csv")
dca_a2  = pd.read_csv(RES_DIR / "dca_A2.csv")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.4), dpi=300)
ax1.plot(voi_seq["step"], voi_seq["mean_entropy"], marker="o", lw=1.8, color="#1D4ED8", markersize=5)
ax1.axvline(4, ls="--", c="#D97706", lw=1.1, label="Top-4 Markov Blanket (-55.8% H)")
en_names = ["Prior", "Spic.", "Lob.", "Calc.", "Subt.", "Marg.", "Spher.", "Text.", "Int.Str."]
offsets = [(6, 5), (6, 5), (6, 5), (6, 5), (4, 8), (3, -13), (3, 7), (3, -13), (-16, 7)]
for i, r in voi_seq.iterrows():
    dx, dy = offsets[i]
    ax1.annotate(en_names[i], (r["step"], r["mean_entropy"]),
                 textcoords="offset points", xytext=(dx, dy), fontsize=7.3, color="#1E293B")
ax1.set_xticks(range(9))
ax1.set_ylim(0.30, 1.05)
ax1.set_xlabel("Number of Observed Attributes (Greedy VoI Order)")
ax1.set_ylabel("Mean Entropy $H(\\mathrm{Malignant} \\mid E)$ (bits)")
ax1.set_title("(a) Active Feature Acquisition (Value of Information, A1)", fontweight="bold")
ax1.legend(loc="upper right", fontsize=7.5)
ax1.grid(alpha=0.28, linestyle=":")

pts = np.sort(dca_a2["pt"].unique())
prev_a2 = 1653 / 6858
nb_all = [prev_a2 - (1.0 - prev_a2) * (pt / (1.0 - pt)) for pt in pts]
ax2.plot(pts, nb_all, ls="--", c="black", lw=1.1, label="Treat All")
ax2.axhline(0.0, ls=":", c="#64748B", lw=1.1, label="Treat None")
for m in ["HC-BIC-KBrev", "TAN", "LogReg", "RandForest", "NaiveBayes"]:
    sub = dca_a2[dca_a2.model == m].sort_values("pt")
    ls = "-" if m in ("HC-BIC-KBrev", "TAN") else "-."
    ax2.plot(sub["pt"], sub["net_benefit"], lw=1.5, ls=ls, color=COLORS[m], label=LABELS_MAP[m])
ax2.set_xlim(0.05, 0.70)
ax2.set_ylim(-0.04, 0.24)
ax2.set_xlabel("Clinical Threshold Probability ($p_t$)")
ax2.set_ylabel("Net Benefit")
ax2.set_title("(b) Decision Curve Analysis (Protocol A2)", fontweight="bold")
ax2.legend(loc="upper right", fontsize=7.0, ncol=2)
ax2.grid(alpha=0.28, linestyle=":")

plt.tight_layout()
fig.savefig(FIG_DIR / "fig5_voi_dca_EN.png", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

print("All English IEEE figures successfully regenerated in:", FIG_DIR)
