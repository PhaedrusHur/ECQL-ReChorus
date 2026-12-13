# -*- coding: utf-8 -*-
"""Generate the figures used in the report."""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "report", "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

COLORS = {"ECQL": "#C0392B", "GRU4Rec": "#2E86C1", "SASRec": "#27AE60",
          "Caser": "#8E44AD", "ECQL_noEvi": "#E67E22", "ECQL_noCons": "#16A085"}


def load_results():
    rows = []
    path = os.path.join(RES, "results.csv")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    return rows


def fig_architecture():
    fig, ax = plt.subplots(figsize=(12, 6.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#EAF2F8", ec="#2C3E50", fs=10.5, bold=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.10",
                           linewidth=1.3, edgecolor=ec, facecolor=fc)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2, text="", color="#34495E", dx=0.0, dy=0.12):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=15, linewidth=1.5, color=color))
        if text:
            ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, text, ha="center",
                    fontsize=9, color=color)

    box(0.6, 5.2, 2.8, 1.3, "用户交互序列 $H_u$\n（滑动窗口 $W_t$）", fc="#FDEBD0")
    box(4.2, 5.2, 2.6, 1.3, "序列状态编码器 SSE\n（GRU）→ $s_t$", fc="#D6EAF8", bold=True)
    box(7.8, 5.2, 3.5, 1.3, "动作网络 $\\pi(a|s_t)$\n$a_t\\sim\\mathcal{N}(\\mu,\\sigma^2)$",
        fc="#D5F5E3", bold=True)
    box(0.6, 3.3, 2.8, 1.1, "物品池 $\\mathcal{I}$\n（全部物品嵌入）", fc="#F2F3F4")
    box(4.2, 3.3, 2.6, 1.1, "证据网络（Dirichlet）\n$e=\\mathrm{softplus}(f([a_t,e_i]))$",
        fc="#E8DAEF", bold=True)
    box(7.8, 3.3, 3.5, 1.1, "评分 $s_{u,i}=\\hat r_{u,i}+\\lambda U$ → Top-K", fc="#FADBD8", bold=True)
    box(0.6, 1.3, 2.8, 1.0, "行为动作 $a_\\beta$（最近交互）", fc="#FDEBD0", fs=10)
    box(4.2, 1.3, 2.6, 1.0, "保守正则 $\\|a_t-a_\\beta\\|^2$", fc="#F9E79F", fs=10)
    box(7.8, 1.3, 3.5, 1.0, "训练目标：BPR + 证据损失 + 保守正则", fc="#F9E79F", fs=10)

    arrow(3.4, 5.85, 4.2, 5.85, "序列")
    arrow(6.8, 5.85, 7.8, 5.85, "状态 $s_t$")
    arrow(9.5, 5.2, 9.5, 4.4, "$a_t$")
    arrow(3.4, 3.85, 4.2, 3.85, "候选物品")
    arrow(6.8, 3.85, 7.8, 3.85, "$\\hat r,\\ U$")
    arrow(3.4, 1.8, 4.2, 1.8)
    arrow(6.8, 1.8, 7.8, 1.8)
    arrow(11.55, 5.2, 11.55, 2.3)
    ax.text(11.78, 3.75, "训练损失", rotation=90, va="center", fontsize=8.5, color="#34495E")

    # recent-interaction route around the left edge (behaviour action)
    ax.plot([0.6, 0.25, 0.25, 0.6], [5.5, 5.5, 1.8, 1.8], color="#34495E", linewidth=1.4)
    ax.add_patch(FancyArrowPatch((0.25, 1.8), (0.6, 1.8), arrowstyle="-|>",
                                 mutation_scale=15, linewidth=1.4, color="#34495E"))
    ax.text(0.33, 3.5, "最近交互", rotation=90, va="center", fontsize=8.5, color="#34495E")

    ax.text(0.6, 6.75, "ECQL 在 ReChorus Top-k 设置下的模型结构", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_architecture.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_curves():
    curves = {}
    for name in os.listdir(os.path.join(RES, "curves")) if os.path.isdir(os.path.join(RES, "curves")) else []:
        if name.endswith(".csv"):
            with open(os.path.join(RES, "curves", name), encoding="utf-8") as f:
                curves[name[:-4]] = list(csv.DictReader(f))
    if not curves:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, ds, title in [(axes[0], "grocery", "(a) Grocery_and_Gourmet_Food"), (axes[1], "ml1m", "(b) MovieLens-1M")]:
        for name in ["GRU4Rec", "Caser", "SASRec", "ECQL"]:
            key = name + "_" + ds
            if key not in curves:
                continue
            c = curves[key]
            ax.plot([int(x["epoch"]) for x in c], [float(x["NDCG@5"]) for x in c],
                    marker="o", markersize=3, label=name, color=COLORS.get(name))
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Dev NDCG@5")
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_training_curves.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_bars(rows):
    models = ["GRU4Rec", "Caser", "SASRec", "ECQL"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, ds, title in [(axes[0], "grocery", "(a) Grocery_and_Gourmet_Food"),
                          (axes[1], "ml1m", "(b) MovieLens-1M")]:
        data = {m: [r for r in rows if r["model"] == m and
                    r["dataset"] == ("Grocery_and_Gourmet_Food" if ds == "grocery" else "MovieLens_1M")]
                for m in models}
        x = np.arange(2)
        width = 0.18
        for i, m in enumerate(models):
            if not data[m]:
                continue
            r = data[m][0]
            vals = [float(r["NDCG@5"]), float(r["HR@5"])]
            ax.bar(x + (i - 1.5) * width, vals, width, label=m,
                   color=COLORS.get(m), edgecolor="white")
            for xi, v in zip(x + (i - 1.5) * width, vals):
                ax.text(xi, v + 0.005, f"{v:.3f}", ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(["NDCG@5", "HR@5"])
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_test_bars.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_lambda(rows):
    lam = {"ECQL_lam002": 0.02, "ECQL": 0.05, "ECQL_lam01": 0.1}
    pts = []
    for tag, v in lam.items():
        for r in rows:
            if r["tag"] == tag + "_grocery":
                pts.append((v, float(r["NDCG@5"]), float(r["HR@5"])))
    if len(pts) < 2:
        return
    pts.sort()
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label="NDCG@5", color="#C0392B")
    ax.plot([p[0] for p in pts], [p[2] for p in pts], marker="s", label="HR@5", color="#2E86C1")
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel("Test metric")
    ax.set_title("探索权重 $\\lambda$ 的敏感性（Grocery）", fontsize=11)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_lambda.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    rows = load_results()
    fig_architecture()
    fig_curves()
    fig_bars(rows)
    fig_lambda(rows)
    print("figures saved to", FIG)
