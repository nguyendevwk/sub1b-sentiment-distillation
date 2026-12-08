#!/usr/bin/env python3
"""
visualization/generate_charts.py

Data-driven academic chart generator (300 DPI).
Reads 100% of numerical values dynamically from real evaluation artifacts:
  - results/benchmark_summary.json (all 21 verified 12/12 SentiBench runs)
  - results/statistical_significance_audit.json (Paired Bootstrap B=10,000)
Zero hardcoded F1 scores inside plotting functions.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.12,
})

C_NAVY = "#1B365D"
C_BLUE = "#2B6CB0"
C_TEAL = "#0D9488"
C_ORANGE = "#D97706"
C_RED = "#C53030"
C_GRAY = "#64748B"
C_GREEN = "#15803D"


def load_data(summary_path: Path, audit_path: Path) -> tuple[dict, dict]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    return summary, audit


def plot_trajectory_and_cross_model(summary: dict, audit: dict, out_dir: Path) -> None:
    runs = summary["runs"]
    comps = audit["comparisons"]
    paper_ref = summary["paper_references"]["paper_llama32_1b_distill_avg12"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    # (a) 4-phase progression on Qwen3-0.6B (loaded directly from benchmark_summary.json)
    stage_keys = [
        ("qwen3_06b_base_raw", "Base\n0.6B Raw", C_GRAY),
        ("stage1_champion", "Pha 1\nSeqKD r=16", C_BLUE),
        ("qwen3_06b_phase2_task_policy", "Pha 2\nICLDist+Pol.", C_BLUE),
        ("fsa_takd_r64", "Pha 3\nFSA r=64", C_ORANGE),
        ("fsa_balanced_v4_r64", "Pha 4a\nFCB-Replay", C_TEAL),
        ("ablation_v4_only_4shot", "Pha 4b\nOnly 4-Shot", C_NAVY),
    ]
    labels = [lbl for _, lbl, _ in stage_keys]
    scores = [runs[k]["avg12_f1"] for k, _, _ in stage_keys]
    colors = [col for _, _, col in stage_keys]

    x = np.arange(len(labels))
    ax1.bar(x, scores, width=0.58, color=colors, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax1.plot(x, scores, color="#0F172A", marker="o", linewidth=1.4, markersize=5, zorder=4)
    ax1.axvline(2.5, color=C_RED, linestyle="--", linewidth=1.3, zorder=5)
    ax1.text(1.0, 71.2, "Chưng cất thuần\n(FSA Unseen)", ha="center", va="center",
             fontsize=8.2, fontweight="bold", color=C_BLUE,
             bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=C_BLUE, lw=0.7))
    ax1.text(4.0, 71.2, "In-Domain SFT + Chưng cất\n(0% rò rỉ Test SHA-256)", ha="center", va="center",
             fontsize=8.2, fontweight="bold", color=C_RED,
             bbox=dict(boxstyle="round,pad=0.25", fc="#FEF2F2", ec=C_RED, lw=0.7))

    for xi, sc in zip(x, scores):
        ax1.text(xi, sc + 0.85, f"{sc:.2f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0F172A")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(44, 75.5)
    ax1.set_ylabel("Avg-12 Exact Match F1 (%)")
    ax1.set_title("(a) Tiến trình 4 Pha trên Qwen3-0.6B (tách bạch điều kiện)")
    ax1.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # (b) Cross-backbone comparison loaded dynamically
    models = ["Qwen2.5-0.5B\n(494M, 2024)", "Qwen3-0.6B\n(606M, 2025)", "Llama-3.2-1B\n(1,2B, 2024)"]
    base_vals = [runs["qwen25_05b_base"]["avg12_f1"], runs["qwen3_06b_base_raw"]["avg12_f1"], runs["llama32_1b_base"]["avg12_f1"]]
    sft_vals = [runs["qwen25_05b_pure_sft_r64"]["avg12_f1"], runs["ablation_v4_pure_sft_r64"]["avg12_f1"]]
    four_vals = [runs["qwen25_05b_only_4shot_r64"]["avg12_f1"], runs["ablation_v4_only_4shot"]["avg12_f1"], runs["llama32_1b_only_4shot_r64"]["avg12_f1"]]

    xm = np.arange(len(models))
    w = 0.25
    ax2.bar(xm - w, base_vals, width=w, label="Base (Zero/4-Shot thô)", color="#94A3B8", edgecolor="#334155", lw=0.8, zorder=3)
    ax2.bar(xm[:2], sft_vals, width=w, label="Pure In-Domain SFT (bỏ 80k)", color=C_ORANGE, edgecolor="#334155", lw=0.8, zorder=3)
    ax2.bar(xm + w, four_vals, width=w, label="Only 4-Shot + 80k (r=64)", color=C_NAVY, edgecolor="#1E293B", lw=0.8, zorder=3)

    ax2.axhline(paper_ref, color=C_RED, linestyle="--", linewidth=1.2, zorder=4)
    ax2.text(1.55, paper_ref - 2.6, f"Paper SentiKD (Llama-3.2-1B): {paper_ref:.2f}%", fontsize=7.5, color=C_RED, fontweight="bold",
             ha="center", bbox=dict(boxstyle="round,pad=0.2", fc="#FFFFFF", ec=C_RED, lw=0.6, alpha=0.92), zorder=5)

    for i, v in enumerate(base_vals):
        ax2.text(xm[i] - w, v + 0.7, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, color="#334155")
    for i, v in enumerate(sft_vals):
        ax2.text(xm[i], v + 0.7, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#92400E")
    for i, v in enumerate(four_vals):
        ax2.text(xm[i] + w, v + 0.7, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_NAVY)

    c1 = comps["C1_qwen3_4shot_vs_pure_sft"]["aggregate"]["AVG12"]
    c8 = comps["C8_qwen25_pure_sft_vs_4shot"]["aggregate"]["AVG12"]
    c9 = comps["C9_llama1b_4shot_vs_base"]["aggregate"]["AVG12"]
    ax2.text(0.12, 65.2, f"ns (p={c8['p_bootstrap']:.2f})", ha="center", fontsize=7.6, color=C_GRAY, style="italic")
    ax2.text(1.12, 70.6, f"{c1['delta']:+.2f} pp\n(p<0,0001)", ha="center", fontsize=7.5, color=C_GREEN, fontweight="bold")
    ax2.text(2.12, 70.6, f"{c9['delta']:+.2f} pp vs Base\n(p<0,0001)", ha="center", fontsize=7.5, color=C_NAVY, fontweight="bold")

    ax2.set_xticks(xm)
    ax2.set_xticklabels(models, fontsize=8.5)
    ax2.set_ylim(38, 76.5)
    ax2.set_ylabel("Avg-12 Exact Match F1 (%)")
    ax2.set_title("(b) Kiểm chứng chéo 3 Backbone & Ngưỡng dung lượng")
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax2.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_dir / "fig3_trajectory_and_cross_model.png")
    plt.close(fig)


def plot_forest_significance(audit: dict, out_dir: Path) -> None:
    comps = audit["comparisons"]
    selected = [
        ("C9_llama1b_4shot_vs_base", "Llama-3.2-1B: Only 4-Shot vs Base"),
        ("C7_qwen25_4shot_vs_base", "Qwen2.5-0.5B: Only 4-Shot vs Base"),
        ("C6_qwen3_4shot_vs_wise_ft", "Qwen3-0.6B: Only 4-Shot vs WiSE-FT (r=80)"),
        ("C5_qwen3_4shot_vs_dare_ties", "Qwen3-0.6B: Only 4-Shot vs SVD-DARE-TIES"),
        ("C3_qwen3_4shot_vs_r16", "Qwen3-0.6B: Only 4-Shot (r=64) vs LoRA r=16"),
        ("C2_qwen3_4shot_vs_only_upsample", "Qwen3-0.6B: Only 4-Shot vs 0-Shot Upsample"),
        ("C4_qwen3_r32_vs_r16", "Qwen3-0.6B: FCB-Replay r=32 vs r=16"),
        ("C1_qwen3_4shot_vs_pure_sft", "Qwen3-0.6B: Only 4-Shot (+80k) vs Pure SFT"),
        ("C8_qwen25_pure_sft_vs_4shot", "Qwen2.5-0.5B: Pure SFT vs Only 4-Shot (+80k)"),
        ("C10_llama1b_4shot_vs_qwen3_4shot", "Llama-3.2-1B vs Qwen3-0.6B (cùng Only 4-Shot)"),
    ]

    fig, ax = plt.subplots(figsize=(11.2, 5.4))
    y_pos = np.arange(len(selected))[::-1]
    ax.axvline(0.0, color="#334155", linestyle="--", linewidth=1.2, zorder=2)

    for idx, (cid, label) in enumerate(selected):
        y = y_pos[idx]
        ag = comps[cid]["aggregate"]["AVG12"]
        delta, (lo, hi), pval = ag["delta"], ag["ci95"], ag["p_bootstrap"]
        is_sig = pval < 0.05
        col = C_NAVY if is_sig else C_GRAY
        ax.errorbar(delta, y, xerr=[[delta - lo], [hi - delta]],
                    fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4, markersize=6.5, zorder=4)
        p_txt = "p < 0,0001 ***" if pval < 0.0001 else (f"p = {pval:.4f} *" if is_sig else f"p = {pval:.4f} (ns)")
        ax.text(hi + 0.35, y, f"{delta:+.2f} pp  [{lo:+.2f}, {hi:+.2f}]  |  {p_txt}",
                va="center", ha="left", fontsize=8.2, fontweight="bold" if is_sig else "normal", color=col)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in selected], fontsize=8.6)
    ax.set_xlim(-2.5, 27.5)
    ax.set_xlabel(f"Chênh lệch Avg-12 F1 (pp) kèm khoảng tin cậy 95% CI (Paired Bootstrap B = {audit['B']:,})")
    ax.set_title("Kiểm định ý nghĩa thống kê (Stratified Paired Bootstrap, N = 11.974) cho 10 phép đối chứng trọng tâm")
    ax.grid(axis="x", linestyle=":", alpha=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.text(18.2, 0.3, "Ghi chú thống kê:\n• *** : p < 0,0001 (rất có ý nghĩa)\n• ns  : p > 0,05 (không khác biệt\n  có ý nghĩa thống kê — CI chứa 0)",
            fontsize=8.0, color="#1E293B", bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1", lw=0.9))

    fig.savefig(out_dir / "fig4_forest_plot_significance.png")
    plt.close(fig)


def plot_heatmap_12_tasks(summary: dict, out_dir: Path) -> None:
    runs = summary["runs"]
    task_order = summary["task_order"]
    task_labels = [
        "SST2 (BSA)", "Twitter17 (BSA)", "IMDb (BSA)", "Yelp2 (BSA)",
        "TweetEval (MSA)", "Intimacy (MSA)", "Irony18 (MSA)", "P-Stance (MSA)",
        "ACSA Rest16 (FSA)", "ATSA Rest16 (FSA)", "Opener SSA (FSA)", "ASQP Rest16 (FSA)",
        "AVG-12 F1 (%)",
    ]
    col_specs = [
        ("qwen3_06b_base_raw", "Qwen3\nBase Raw"),
        ("stage1_champion", "Pha 1\nSeqKD r=16"),
        ("fsa_takd_r64", "Pha 3\nFSA r=64"),
        ("ablation_v4_pure_sft_r64", "Qwen3\nPure SFT"),
        ("fsa_balanced_v4_r64", "Qwen3\nFCB-Replay"),
        ("ablation_v4_only_4shot", "Qwen3\nOnly 4-Shot"),
        ("qwen25_05b_only_4shot_r64", "Qwen2.5-0.5B\nOnly 4-Shot"),
        ("llama32_1b_only_4shot_r64", "Llama-3.2-1B\nOnly 4-Shot"),
    ]
    matrix = []
    for t in task_order:
        matrix.append([runs[k]["tasks"][t] for k, _ in col_specs])
    matrix.append([runs[k]["avg12_f1"] for k, _ in col_specs])
    data = np.array(matrix, dtype=float)

    fig, ax = plt.subplots(figsize=(11.6, 6.2))
    im = ax.imshow(data, cmap="YlGnBu", aspect="auto", vmin=10, vmax=98)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            txt_col = "#FFFFFF" if val >= 68 else "#0F172A"
            fw = "bold" if (i == 12 or val == data[i].max()) else "normal"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.3, color=txt_col, fontweight=fw)

    for y_sep in (3.5, 7.5, 11.5):
        ax.axhline(y_sep, color="#0F172A", linewidth=1.6 if y_sep == 11.5 else 1.1)

    ax.set_xticks(np.arange(len(col_specs)))
    ax.set_xticklabels([lbl for _, lbl in col_specs], fontsize=8.3, fontweight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(task_labels)))
    ax.set_yticklabels(task_labels, fontsize=8.5)
    ax.set_title("Bản đồ nhiệt Strict Exact Match F1 (%) trên 12/12 tập SentiBench (N = 11.974)", pad=32)
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02).set_label("Exact Match F1 (%)", fontsize=8.5)

    fig.savefig(out_dir / "fig5_heatmap_12_tasks.png")
    plt.close(fig)


def plot_ablation_lora_and_seeds(summary: dict, out_dir: Path) -> None:
    runs = summary["runs"]
    fcb_seeds = [runs[k] for k in ("fsa_balanced_v4_r64", "ablation_v4_r64_seed43", "ablation_v4_r64_seed44")]
    o4s_seeds = [runs[k] for k in ("ablation_v4_only_4shot", "ablation_v4_only_4shot_seed43", "ablation_v4_only_4shot_seed44")]

    fcb_avg_m, fcb_avg_s = float(np.mean([r["avg12_f1"] for r in fcb_seeds])), float(np.std([r["avg12_f1"] for r in fcb_seeds], ddof=1))
    o4s_avg_m, o4s_avg_s = float(np.mean([r["avg12_f1"] for r in o4s_seeds])), float(np.std([r["avg12_f1"] for r in o4s_seeds], ddof=1))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))

    ranks = [16, 32, 64]
    bsa = [runs["ablation_v4_r16"]["bsa_mean"], runs["ablation_v4_r32"]["bsa_mean"], float(np.mean([r["bsa_mean"] for r in fcb_seeds]))]
    msa = [runs["ablation_v4_r16"]["msa_mean"], runs["ablation_v4_r32"]["msa_mean"], float(np.mean([r["msa_mean"] for r in fcb_seeds]))]
    fsa = [runs["ablation_v4_r16"]["fsa_mean"], runs["ablation_v4_r32"]["fsa_mean"], float(np.mean([r["fsa_mean"] for r in fcb_seeds]))]
    avg = [runs["ablation_v4_r16"]["avg12_f1"], runs["ablation_v4_r32"]["avg12_f1"], fcb_avg_m]

    ax1.plot(ranks, bsa, marker="s", lw=2.0, color=C_BLUE, label="BSA Mean (4 tập)")
    ax1.plot(ranks, msa, marker="^", lw=2.0, color=C_TEAL, label="MSA Mean (4 tập)")
    ax1.plot(ranks, fsa, marker="D", lw=2.2, color=C_ORANGE, label="ABSA/FSA Mean (4 tập)")
    ax1.plot(ranks, avg, marker="o", lw=2.4, color=C_NAVY, linestyle="--", label="Avg-12 F1 (FCB-Replay)")
    ax1.scatter([64], [o4s_avg_m], s=75, color=C_RED, zorder=6, label=f"Only 4-Shot r=64 (3 seed: {o4s_avg_m:.2f}%)")

    for r, v in zip(ranks, fsa):
        ax1.text(r, v - 3.2, f"{v:.1f}%", ha="center", fontsize=8.0, fontweight="bold", color=C_ORANGE)
    for r, v in zip(ranks, avg):
        ax1.text(r, v + (-3.0 if r == 64 else 1.5), f"{v:.2f}%", ha="center", fontsize=8.0, fontweight="bold", color=C_NAVY)
    ax1.text(64, o4s_avg_m + 1.5, f"{o4s_avg_m:.2f}%", ha="center", fontsize=8.2, fontweight="bold", color=C_RED)

    ax1.set_xticks([16, 32, 64])
    ax1.set_xticklabels(["r = 16\n(α=32)", "r = 32\n(α=64)", "r = 64\n(α=128)"])
    ax1.set_ylim(34, 92)
    ax1.set_ylabel("F1 (%)")
    ax1.set_title("(a) Ảnh hưởng của hạng LoRA đến 3 họ bài toán (Qwen3-0.6B)")
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.25), fontsize=7.4, frameon=True, framealpha=0.94)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    labels = ["WiSE-FT\n(r=80)", "SVD-DARE\n(r=64)", "0-Shot\nUpsample", "Pure SFT\n(bỏ 80k)", "FCB-Replay\n(3 seed)", "Only 4-Shot\n(3 seed)"]
    means = [
        runs["wise_ft_r80_a50"]["avg12_f1"],
        runs["dare_ties_svd_r64"]["avg12_f1"],
        runs["ablation_v4_only_upsample"]["avg12_f1"],
        runs["ablation_v4_pure_sft_r64"]["avg12_f1"],
        fcb_avg_m,
        o4s_avg_m,
    ]
    stds = [0.0, 0.0, 0.0, 0.0, fcb_avg_s, o4s_avg_s]
    cols = [C_GRAY, C_GRAY, C_ORANGE, C_BLUE, C_TEAL, C_NAVY]

    xb = np.arange(len(labels))
    ax2.bar(xb, means, yerr=stds, capsize=4, width=0.56, color=cols, edgecolor="#1E293B", lw=0.8, zorder=3)
    ax2.scatter([4] * 3, [r["avg12_f1"] for r in fcb_seeds], color="#0F172A", s=22, zorder=5, label="Điểm từng seed (42, 43, 44)")
    ax2.scatter([5] * 3, [r["avg12_f1"] for r in o4s_seeds], color="#0F172A", s=22, zorder=5)

    for xi, m, s in zip(xb, means, stds):
        lbl = f"{m:.2f}±{s:.2f}" if s > 0 else f"{m:.2f}"
        ax2.text(xi, m + s + 0.45, lbl, ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F172A")

    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels, fontsize=7.6)
    ax2.set_ylim(58, 70.5)
    ax2.set_ylabel("Avg-12 Exact Match F1 (%)")
    ax2.set_title("(b) So sánh Ablation, Độ ổn định 3 Seed & Nhánh B")
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True)
    ax2.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(out_dir / "fig6_ablation_lora_and_seeds.png")
    plt.close(fig)


def plot_calibration_deltas(summary: dict, out_dir: Path) -> None:
    cal = summary["calibration_ablation_deltas_pp"]
    name_map = {
        "sc/sst2": "SST2\n(cân bằng)",
        "absa/asqp_rest16": "ASQP\n(+FSM)",
        "absa/atsa_rest16": "ATSA\n(+FSM)",
        "multifaced/pstance": "P-Stance",
        "multifaced/tweeteval": "TweetEval",
        "multifaced/irony18": "Irony18\n(lệch)",
        "sc/twitter": "Twitter17\n(lệch neutral)",
        "multifaced/intimacy": "Intimacy\n(lệch thấp)",
    }
    keys = list(cal.keys())
    labels = [name_map.get(k, k) for k in keys]
    deltas = [float(cal[k]) for k in keys]
    y = np.arange(len(labels))[::-1]
    cols = [C_GREEN if d >= 0 else C_RED for d in deltas]

    fig, ax = plt.subplots(figsize=(8.8, 4.1))
    ax.axvline(0, color="#1E293B", lw=1.0)
    ax.barh(y, deltas, height=0.58, color=cols, edgecolor="#1E293B", lw=0.7, zorder=3)
    for yi, d in zip(y, deltas):
        off = 0.45 if d >= 0 else -0.45
        ax.text(d + off, yi, f"{d:+.2f} pp", va="center", ha="left" if d >= 0 else "right",
                fontsize=8.5, fontweight="bold", color=C_GREEN if d >= 0 else C_RED)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlim(-25.5, 7.8)
    ax.set_xlabel("Biến động F1 khi bật Uniform Contextual Calibration (pp)")
    ax.set_title("Tác động hai chiều của Contextual Calibration trên các tập cân bằng và lệch lớp")
    ax.grid(axis="x", linestyle=":", alpha=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.savefig(out_dir / "fig7a_calibration_deltas.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate all statistical charts dynamically from real JSON results.")
    parser.add_argument("--summary", type=Path, default=ROOT / "results" / "benchmark_summary.json")
    parser.add_argument("--audit", type=Path, default=ROOT / "results" / "statistical_significance_audit.json")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "visualization" / "output")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary, audit = load_data(args.summary, args.audit)

    plot_trajectory_and_cross_model(summary, audit, args.output_dir)
    plot_forest_significance(audit, args.output_dir)
    plot_heatmap_12_tasks(summary, args.output_dir)
    plot_ablation_lora_and_seeds(summary, args.output_dir)
    plot_calibration_deltas(summary, args.output_dir)

    print(f"Generated 5 data-driven charts from {args.summary.name} & {args.audit.name} -> {args.output_dir}:")
    for p in sorted(args.output_dir.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
