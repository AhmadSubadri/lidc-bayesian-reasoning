"""
Membuat diagram Proposed Framework minimalis (300 DPI) versi Bahasa Indonesia dan Bahasa Inggris.
"""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from pathlib import Path

RES_DIR = Path(__file__).resolve().parent

NAVY  = "#1B365D"
BLUE  = "#2B6CB0"
TEAL  = "#0D9488"
AMBER = "#D97706"
SLATE = "#475569"

def draw_framework(lang, out_path):
    if lang == "EN":
        t_main = "Proposed Bayesian Reasoning Framework for Pulmonary Nodule Malignancy Classification"
        s1_t, s1_b = "1. Data Preprocessing", "LIDC-IDRI XML\n(1,319 → 6,858 valid)\n8 Semantic Attributes\n(6 Ordinal, 2 Nominal)"
        s2_t, s2_b = "2. Labeling Protocols", "A1: Binary (excl. 3)\nA2: Binary (incl. 3)\nB: Nodule Panel\nC: 3-Class Uncertainty"
        s3_t, s3_b = "3. Group-Level Split", "StratifiedGroupKFold\n(Series-Grouped)\n5-Fold × 3 Seeds\nZero Leakage"
        s4_t, s4_b = "4. BN Learning (pgmpy)", "Structure Learning:\nHC · TAN · PC · MMHC\n+ Causal Constraints\nBDeu + Exact VE"
        b_lbl = "Baselines (Same Folds):  Naive Bayes  ·  Logistic Regression  ·  Random Forest"
        o1_t, o1_b = "A. Predictive & Clinical Evaluation", "AUC · Brier · Log-loss · ECE\nCorrected t-test & DeLong's Test\nThreshold Tuning & DCA"
        o2_t, o2_b = "B. Reasoning Under Uncertainty", "Missing Evidence (k = 0..4)\nExact Marginalization vs Imputation\n3-Class Predictive Entropy H(Y|X)"
        o3_t, o3_b = "C. Structural & Formal Reasoning", "Bootstrap Stability & Dir. Confidence\nValue of Information (Active Acquisition)\nOOF Queries · Abductive · Explaining Away"
        sec_out = "5. Multi-Dimensional Evaluation & Probabilistic Reasoning"
    else:
        t_main = "Kerangka Kerja Penalaran Bayesian yang Diusulkan untuk Klasifikasi Malignansi Nodul Paru"
        s1_t, s1_b = "1. Praproses Data", "XML LIDC-IDRI\n(1.319 → 6.858 valid)\n8 Atribut Semantik\n(6 Ordinal, 2 Nominal)"
        s2_t, s2_b = "2. Protokol Label", "A1: Biner (tanpa 3)\nA2: Biner (skor 3 jinak)\nB: Panel per Nodul\nC: 3-Kelas (Entropi)"
        s3_t, s3_b = "3. Pemisahan Data", "StratifiedGroupKFold\n(Kelompok Seri CT)\n5-Fold × 3 Seed\nAnti Data-Leakage"
        s4_t, s4_b = "4. Pelatihan BN (pgmpy)", "Structure Learning:\nHC · TAN · PC · MMHC\n+ Batasan Kausal\nBDeu + VE Eksak"
        b_lbl = "Pembanding (Fold Identik):  Naive Bayes  ·  Regresi Logistik  ·  Random Forest"
        o1_t, o1_b = "A. Evaluasi Prediktif & Klinis", "AUC · Brier · Log-loss · ECE\nCorrected t-test & Uji DeLong\nOptimasi Ambang & DCA"
        o2_t, o2_b = "B. Penalaran di Bawah Ketidakpastian", "Missing Evidence (k = 0..4)\nExact Marginalization vs Imputasi\nEntropi Prediktif 3-Kelas H(Y|X)"
        o3_t, o3_b = "C. Audit Struktur & Penalaran Formal", "Stabilitas Bootstrap & Direction Conf.\nValue of Information (Akuisisi Aktif)\nKueri OOF · Abductive · Explaining Away"
        sec_out = "5. Evaluasi Multi-Dimensi & Penalaran Probabilistik"

    fig, ax = plt.subplots(figsize=(12.2, 5.4), dpi=300)
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    ax.text(6.1, 5.14, t_main, fontsize=12.0, fontweight="bold", color=NAVY, ha="center", va="center")

    def card(x, y, w, h, title, body, edge, fill, hdr_bg, title_fs=9.0, body_fs=8.1):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.14",
            lw=1.4, edgecolor=edge, facecolor=fill, zorder=2
        ))
        hh = 0.36
        ax.add_patch(FancyBboxPatch(
            (x, y + h - hh), w, hh, boxstyle="round,pad=0.03,rounding_size=0.12",
            lw=0, facecolor=hdr_bg, zorder=3
        ))
        ax.text(x + w / 2, y + h - hh / 2, title, color="white", fontsize=title_fs,
                fontweight="bold", ha="center", va="center", zorder=4)
        ax.text(x + w / 2, y + (h - hh) / 2, body, color="#1E293B", fontsize=body_fs,
                ha="center", va="center", linespacing=1.38, zorder=4)

    def arrow(x1, y1, x2, y2, color=SLATE):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.24,head_length=0.38", lw=1.6, color=color),
            zorder=5
        )

    y1, h1, w1, gap = 3.12, 1.68, 2.55, 0.45
    xs = [0.35 + i * (w1 + gap) for i in range(4)]

    card(xs[0], y1, w1, h1, s1_t, s1_b, NAVY, "#F8FAFC", NAVY)
    card(xs[1], y1, w1, h1, s2_t, s2_b, BLUE, "#EFF6FF", BLUE)
    card(xs[2], y1, w1, h1, s3_t, s3_b, NAVY, "#F8FAFC", NAVY)
    card(xs[3], y1, w1, h1, s4_t, s4_b, TEAL, "#F0FDFA", TEAL)

    for i in range(3):
        arrow(xs[i] + w1 + 0.04, y1 + h1 / 2, xs[i + 1] - 0.04, y1 + h1 / 2)

    bx, by, bw, bh = xs[1] + 0.85, 2.42, (xs[2] + w1) - (xs[1] + 0.85), 0.42
    ax.add_patch(FancyBboxPatch(
        (bx, by), bw, bh, boxstyle="round,pad=0.03,rounding_size=0.10",
        lw=1.1, edgecolor="#64748B", facecolor="#F1F5F9", linestyle="--", zorder=2
    ))
    ax.text(bx + bw / 2, by + bh / 2, b_lbl, fontsize=7.6, fontweight="bold",
            color="#334155", ha="center", va="center", zorder=3)

    arrow(xs[2] + w1 / 2, y1 - 0.04, xs[2] + w1 / 2, by + bh + 0.04, color="#64748B")

    y2, h2 = 0.22, 1.88
    ax.add_patch(FancyBboxPatch(
        (0.35, y2), 11.50, h2, boxstyle="round,pad=0.04,rounding_size=0.16",
        lw=1.4, edgecolor=NAVY, facecolor="#F8FAFC", zorder=1
    ))
    ax.text(6.1, y2 + h2 - 0.20, sec_out, fontsize=9.2, fontweight="bold",
            color=NAVY, ha="center", va="center", zorder=3)

    arrow(bx + bw / 2, by - 0.04, bx + bw / 2, y2 + h2 + 0.04, color="#64748B")
    arrow(xs[3] + w1 / 2, y1 - 0.04, xs[3] + w1 / 2, y2 + h2 + 0.04, color=TEAL)

    ow, oh, ogap = 3.52, 1.32, 0.27
    oxs = [0.55 + i * (ow + ogap) for i in range(3)]
    oy = y2 + 0.14

    card(oxs[0], oy, ow, oh, o1_t, o1_b, BLUE, "white", BLUE, title_fs=8.6, body_fs=7.9)
    card(oxs[1], oy, ow, oh, o2_t, o2_b, TEAL, "white", TEAL, title_fs=8.6, body_fs=7.9)
    card(oxs[2], oy, ow, oh, o3_t, o3_b, AMBER, "white", AMBER, title_fs=8.6, body_fs=7.9)

    plt.tight_layout(pad=0.15)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", out_path)

if __name__ == "__main__":
    draw_framework("ID", RES_DIR / "gambar0_proposed_framework_ID.png")
    draw_framework("EN", RES_DIR / "gambar0_proposed_framework_EN.png")
