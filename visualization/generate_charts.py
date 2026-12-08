#!/usr/bin/env python3
"""
tools/generate_thesis_figures.py

Generates 7 publication-grade, concrete, example-grounded academic figures
(300 DPI) for the 35-40 page HUIT postgraduate thesis. All numerical values
are sourced directly from locked results and artifacts/statistical_significance_audit.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "visualization" / "output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic typography (DejaVu Sans supports full Vietnamese diacritics cleanly)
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

# Colorblind-safe Okabe-Ito / Academic palette
C_NAVY = "#1B365D"
C_BLUE = "#2B6CB0"
C_TEAL = "#0D9488"
C_ORANGE = "#D97706"
C_RED = "#C53030"
C_GRAY = "#64748B"
C_LGRAY = "#E2E8F0"
C_BG_LIGHT = "#F8FAFC"
C_GREEN = "#15803D"
C_PURPLE = "#6D28D9"


def _draw_box(ax, x, y, w, h, title, body, edge=C_NAVY, fill="#FFFFFF", title_bg=C_NAVY, title_color="#FFFFFF", fontsize=8.3):
    rect = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.015",
        linewidth=1.1, edgecolor=edge, facecolor=fill, zorder=2
    )
    ax.add_patch(rect)
    th = min(0.055, h * 0.28)
    header = patches.FancyBboxPatch(
        (x, y + h - th), w, th, boxstyle="round,pad=0.012,rounding_size=0.015",
        linewidth=0.8, edgecolor=edge, facecolor=title_bg, zorder=3
    )
    ax.add_patch(header)
    ax.text(x + w / 2, y + h - th / 2, title, ha="center", va="center",
            fontsize=fontsize + 0.3, fontweight="bold", color=title_color, zorder=4)
    ax.text(x + 0.015, y + (h - th) / 2, body, ha="left", va="center",
            fontsize=fontsize, color="#1E293B", linespacing=1.32, zorder=4)


def fig1_unified_examples_overview():
    """Concrete real-example diagram of Unified Sentiment Analysis on SentiBench (no abstract boxes)."""
    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.965, "Minh họa trực quan 3 họ bài toán SentiBench (N = 11.974) trên đơn mô hình Qwen3-0.6B (không Router)",
            ha="center", va="center", fontsize=11.2, fontweight="bold", color=C_NAVY)

    # Left column: 3 REAL SentiBench input sentences
    _draw_box(
        ax, 0.01, 0.66, 0.34, 0.24,
        "1. BSA — Phân loại cơ bản (Twitter17)",
        'Đầu vào thực tế (mẫu #1):\n"@user Bull vs Corbin is the gold standard\n for bad no DQ matches, this was a close..."\nNhãn chuẩn: neutral  (4 tập, N=4.821)',
        edge=C_BLUE, fill="#EFF6FF", title_bg=C_BLUE
    )
    _draw_box(
        ax, 0.01, 0.35, 0.34, 0.24,
        "2. MSA — Cảm xúc đa diện (Irony18)",
        'Đầu vào thực tế (mẫu #1):\n"Just walked in to #Starbucks and asked\n for a \'tall blonde\' Hahahaha #irony"\nNhãn chuẩn: irony  (4 tập, N=4.758)',
        edge=C_TEAL, fill="#F0FDFA", title_bg=C_TEAL
    )
    _draw_box(
        ax, 0.01, 0.04, 0.34, 0.24,
        "3. ABSA/FSA — Cấu trúc bộ tứ (ASQP)",
        'Đầu vào thực tế (mẫu #0):\n"I waited for 10-15 minutes for service\n ordered a beer & was never served again."\nChuẩn: [(\'service general\', \'service\', ...)]',
        edge=C_ORANGE, fill="#FFFBEB", title_bg=C_ORANGE
    )

    # Center: Single Unified Model
    _draw_box(
        ax, 0.40, 0.24, 0.21, 0.50,
        "ĐƠN MÔ HÌNH DUY NHẤT",
        "Qwen3-0.6B (606M)\n+ 1 LoRA Adapter (r=64)\n\n• Không dùng bộ định tuyến\n• Định dạng 4-Shot ICL\n• Chunked Target-Only CE\n• Stop Strings chống tràn\n\nVRAM suy luận: ~2,4 GB\nChi phí API: $0 (Tesla T4)",
        edge=C_NAVY, fill="#F1F5F9", title_bg=C_NAVY, fontsize=8.2
    )

    # Right column: Base vs Proposed real outputs
    _draw_box(
        ax, 0.66, 0.66, 0.33, 0.24,
        "Đầu ra BSA (Twitter17: 48,73% → 66,58%)",
        "• Base 0.6B: positive (SAI — thiên kiến từ\n  'gold standard')\n• Only 4-Shot r=64: neutral (ĐÚNG)\n  Cả nhóm BSA: 77,26% → 85,86%",
        edge=C_BLUE, fill="#FFFFFF", title_bg="#1E40AF"
    )
    _draw_box(
        ax, 0.66, 0.35, 0.33, 0.24,
        "Đầu ra MSA (Irony18 & Intimacy)",
        "• Pure SFT (bỏ 80k): non-irony (SAI)\n• Only 4-Shot + 80k: irony (ĐÚNG)\n  Nhóm MSA: +5,97 pp so với Pure SFT\n  (p < 0,0001; vẫn còn lệch lớp trên 0.6B)",
        edge=C_TEAL, fill="#FFFFFF", title_bg="#0F766E"
    )
    _draw_box(
        ax, 0.66, 0.04, 0.33, 0.24,
        "Đầu ra FSA (ASQP: 9,59% → 40,58%)",
        "• Base 0.6B: sinh văn xuôi tự do, lỗi cú pháp\n  (Exact Match F1 chỉ 9,59%)\n• Only 4-Shot r=64: [('service general', ...)]\n  Cả nhóm FSA: 25,34% → 55,44% (+30,1 pp)",
        edge=C_ORANGE, fill="#FFFFFF", title_bg="#B45309"
    )

    # Arrows
    arrow_kw = dict(arrowstyle="-|>,head_width=0.28,head_length=0.45", lw=1.6, color="#475569")
    for y_mid in (0.78, 0.47, 0.16):
        ax.annotate("", xy=(0.398, 0.49 + (y_mid - 0.47) * 0.45), xytext=(0.353, y_mid), arrowprops=arrow_kw)
        ax.annotate("", xy=(0.658, y_mid), xytext=(0.612, 0.49 + (y_mid - 0.47) * 0.45), arrowprops=arrow_kw)

    fig.savefig(OUT_DIR / "fig1_unified_examples_overview.png")
    plt.close(fig)


def fig2_chunked_loss_and_4shot_mechanism():
    """Two-row concrete technical diagram: (a) Chunked Target-Only CE VRAM savings, (b) 0-shot vs 4-shot alignment."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.5, 7.5), gridspec_kw={"height_ratios": [1.05, 1.0]})
    for ax in (ax1, ax2):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # Panel A: Chunked Target-Only CE
    ax1.text(0.5, 0.955, "(a) Cơ chế Chunked Target-Only CE trên Tesla T4 (15 GB VRAM)",
             ha="center", va="center", fontsize=10.8, fontweight="bold", color=C_NAVY)

    ax1.text(0.02, 0.865, "Chuỗi đầu vào thực tế (L = 2.048 tokens, bộ từ điển V = 151.936):", fontsize=8.8, fontweight="bold", color="#1E293B")
    r_p = patches.Rectangle((0.02, 0.72), 0.72, 0.105, facecolor="#CBD5E1", edgecolor="#475569", lw=1.0)
    ax1.add_patch(r_p)
    ax1.text(0.38, 0.772, "Prompt 4-Shot + Câu cần phân tích (~1.960 tokens)  —  Nhãn mask = -100 (KHÔNG tính loss)",
             ha="center", va="center", fontsize=8.4, color="#1E293B")
    r_t = patches.Rectangle((0.74, 0.72), 0.24, 0.105, facecolor="#DBEAFE", edgecolor=C_BLUE, lw=1.4)
    ax1.add_patch(r_t)
    ax1.text(0.86, 0.772, "Token đích (~20–80 tok)\n[('service general', ...)]", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_NAVY)

    _draw_box(
        ax1, 0.02, 0.30, 0.46, 0.33,
        "Cách tính chuẩn (Ép toàn bộ logits sang fp32)",
        "• Tensor logits toàn chuỗi: [B=4, L=2.048, V=151.936]\n"
        "• Riêng bản sao fp32 của logits: ~4,98 GB (+ đồ thị gradient > 15 GB)\n"
        "• Kết quả thực tế trên Tesla T4: TRÀN BỘ NHỚ (CUDA OOM)",
        edge=C_RED, fill="#FEF2F2", title_bg=C_RED, fontsize=8.3
    )
    _draw_box(
        ax1, 0.52, 0.30, 0.46, 0.33,
        "Chunked Target-Only CE (Đề xuất trong train_distill_v2.py)",
        "• Lọc riêng vị trí token đích y ≠ -100 (~3% chiều dài chuỗi)\n"
        "• Cắt từng khối 128 token, tính Cross-Entropy ở fp32 & chuẩn hóa 1/|T_i|\n"
        "• VRAM đỉnh chỉ ~12,4 GB / 15 GB → mở khóa LoRA r=64 (7 module)",
        edge=C_GREEN, fill="#F0FDF4", title_bg=C_GREEN, fontsize=8.3
    )

    ax1.annotate("", xy=(0.25, 0.64), xytext=(0.38, 0.715), arrowprops=dict(arrowstyle="-|>", color=C_RED, lw=1.5))
    ax1.annotate("", xy=(0.75, 0.64), xytext=(0.86, 0.715), arrowprops=dict(arrowstyle="-|>", color=C_GREEN, lw=1.7))

    r_f = patches.FancyBboxPatch((0.02, 0.04), 0.96, 0.20, boxstyle="round,pad=0.01", facecolor="#F8FAFC", edgecolor=C_NAVY, lw=1.0)
    ax1.add_patch(r_f)
    ax1.text(0.50, 0.18, "Hàm mục tiêu chuẩn hóa theo từng mẫu (PM-SN-SeqKD, Clean Cross-Entropy):",
             ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_NAVY)
    ax1.text(0.50, 0.095, r"$\mathcal{L}(\theta) = \frac{1}{B}\sum_{i=1}^{B}\left[\frac{1}{|T_i|}\sum_{t \in T_i} \left(-\log P_\theta(y_{i,t} \mid x_i, y_{i,<t})\right)\right]$   (tính fp32 theo khối 128 token đích; nhãn ngắn không bị FSA lấn át)",
             ha="center", va="center", fontsize=9.0, color="#0F172A")

    # Panel B: Format-Aligned 4-Shot vs 0-Shot Mismatch
    ax2.text(0.5, 0.955, "(b) Giải quyết lệch định dạng giữa Huấn luyện và Suy luận: 0-Shot (Pha 3) vs 4-Shot (Pha 4b)",
             ha="center", va="center", fontsize=10.8, fontweight="bold", color=C_NAVY)

    _draw_box(
        ax2, 0.02, 0.54, 0.96, 0.34,
        "Pha 3 — Lệch định dạng (Huấn luyện hồi tưởng 0-Shot, Đánh giá 4-Shot) → Suy giảm mạnh mạng xã hội",
        "• Mẫu hồi tưởng lúc huấn luyện:  Sentence: 'Great match!' → Label: positive   (KHÔNG kèm 4 ví dụ dẫn nhập)\n"
        "• Mẫu khi đánh giá SentiBench:   [4 ví dụ 4-Shot] + Sentence: '@user Bull vs Corbin...' → ?\n"
        "• Hệ quả thực đo: Twitter17 tụt từ 60,96% xuống 49,04% (-11,92 pp); Intimacy tụt từ 38,05% xuống 35,49%.",
        edge=C_RED, fill="#FEF2F2", title_bg=C_RED, fontsize=8.4
    )

    _draw_box(
        ax2, 0.02, 0.11, 0.96, 0.35,
        "Pha 4b (Only 4-Shot) — Đồng bộ 4-Shot & Giữ phân phối lớp tự nhiên → Đạt 67,28% Avg-12 F1",
        "• Cấu trúc 11.095 mẫu: 5.595 FSA-Gold + 3.700 mẫu 4-Shot từ train gốc (0% rò rỉ SHA-256) + 1.800 mẫu chưng cất 80k.\n"
        "• Khớp 100% định dạng 4-Shot ICL giữa lúc học và lúc thi; KHÔNG bóp méo phân phối tiên nghiệm bằng upsampling.\n"
        "• Hệ quả thực đo: Twitter17 tăng vọt lên 66,58% (+17,54 pp); Intimacy 48,99% (+13,50 pp); thắng 0-Shot Upsample +3,83 pp (p < 0,0001).",
        edge=C_GREEN, fill="#F0FDF4", title_bg=C_GREEN, fontsize=8.4
    )

    ax2.annotate("", xy=(0.50, 0.47), xytext=(0.50, 0.535),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.45", color=C_NAVY, lw=2.2))

    plt.tight_layout(h_pad=1.0)
    fig.savefig(OUT_DIR / "fig2_chunked_loss_and_4shot_mechanism.png")
    plt.close(fig)


def fig3_trajectory_and_cross_model():
    """Two-panel chart: (a) 4-phase progression with strict boundary line, (b) Cross-backbone 0.5B/0.6B/1.2B."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    # Panel (a): Qwen3-0.6B progression
    stages = [
        "Base\n0.6B Raw",
        "Pha 1\nSeqKD r=16",
        "Pha 2\nICLDist+Pol.",
        "Pha 3\nFSA r=64",
        "Pha 4a\nFCB-Replay",
        "Pha 4b\nOnly 4-Shot",
    ]
    scores = [52.36, 57.80, 59.06, 63.82, 65.76, 67.28]
    colors = [C_GRAY, C_BLUE, C_BLUE, C_ORANGE, C_TEAL, C_NAVY]

    x = np.arange(len(stages))
    bars = ax1.bar(x, scores, width=0.58, color=colors, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax1.plot(x, scores, color="#0F172A", marker="o", linewidth=1.4, markersize=5, zorder=4)

    # Strict boundary line between Pure Distillation (Pha 1-2) and In-Domain SFT + Distill (Pha 3-4)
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
    ax1.set_xticklabels(stages, fontsize=8.0)
    ax1.set_ylim(44, 75.5)
    ax1.set_ylabel("Avg-12 Exact Match F1 (%)")
    ax1.set_title("(a) Tiến trình 4 Pha trên Qwen3-0.6B (tách bạch điều kiện)")
    ax1.grid(axis="y", linestyle=":", alpha=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Cross-model generalization (3 backbones)
    models = ["Qwen2.5-0.5B\n(494M, 2024)", "Qwen3-0.6B\n(606M, 2025)", "Llama-3.2-1B\n(1,2B, 2024)"]
    base_vals = [45.72, 52.36, 50.11]
    sft_vals = [61.73, 65.50, None]
    four_vals = [61.53, 67.28, 67.44]

    xm = np.arange(len(models))
    w = 0.25
    ax2.bar(xm - w, base_vals, width=w, label="Base (Zero/4-Shot thô)", color="#94A3B8", edgecolor="#334155", lw=0.8, zorder=3)
    # Pure SFT bars for first 2 models
    ax2.bar(xm[:2], [61.73, 65.50], width=w, label="Pure In-Domain SFT (bỏ 80k)", color=C_ORANGE, edgecolor="#334155", lw=0.8, zorder=3)
    ax2.bar(xm + w, four_vals, width=w, label="Only 4-Shot + 80k (r=64)", color=C_NAVY, edgecolor="#1E293B", lw=0.8, zorder=3)

    # Paper reference line for Llama-3.2-1B SentiKD
    ax2.axhline(60.77, color=C_RED, linestyle="--", linewidth=1.2, zorder=4)
    ax2.text(1.55, 58.2, "Paper SentiKD (Llama-3.2-1B): 60,77%", fontsize=7.5, color=C_RED, fontweight="bold",
             ha="center", bbox=dict(boxstyle="round,pad=0.2", fc="#FFFFFF", ec=C_RED, lw=0.6, alpha=0.92), zorder=5)

    # Value labels + delta annotations
    for i, v in enumerate(base_vals):
        ax2.text(xm[i] - w, v + 0.7, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, color="#334155")
    for i, v in enumerate([61.73, 65.50]):
        ax2.text(xm[i], v + 0.7, f"{v:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#92400E")
    for i, v in enumerate(four_vals):
        ax2.text(xm[i] + w, v + 0.7, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_NAVY)

    # Significance callouts
    ax2.text(0.12, 65.2, "ns (p=0,54)", ha="center", fontsize=7.6, color=C_GRAY, style="italic")
    ax2.text(1.12, 70.6, "+1,78 pp\n(p<0,0001)", ha="center", fontsize=7.5, color=C_GREEN, fontweight="bold")
    ax2.text(2.12, 70.6, "+17,34 pp vs Base\n(p<0,0001)", ha="center", fontsize=7.5, color=C_NAVY, fontweight="bold")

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
    fig.savefig(OUT_DIR / "fig3_trajectory_and_cross_model.png")
    plt.close(fig)


def fig4_forest_plot_significance():
    """Forest plot of Paired Bootstrap (B=10,000) Delta Avg-12 F1 with 95% CI and p-values."""
    audit = json.loads((ROOT / "results" / "statistical_significance_audit.json").read_text(encoding="utf-8"))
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
        delta = ag["delta"]
        lo, hi = ag["ci95"]
        pval = ag["p_bootstrap"]
        is_sig = pval < 0.05
        col = C_NAVY if is_sig else C_GRAY

        ax.errorbar(
            delta, y, xerr=[[delta - lo], [hi - delta]],
            fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4, markersize=6.5, zorder=4
        )
        p_txt = "p < 0,0001 ***" if pval < 0.0001 else (f"p = {pval:.4f} *" if is_sig else f"p = {pval:.4f} (ns)")
        ax.text(
            hi + 0.35, y,
            f"{delta:+.2f} pp  [{lo:+.2f}, {hi:+.2f}]  |  {p_txt}",
            va="center", ha="left", fontsize=8.2,
            fontweight="bold" if is_sig else "normal",
            color=col
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in selected], fontsize=8.6)
    ax.set_xlim(-2.5, 27.5)
    ax.set_xlabel("Chênh lệch Avg-12 F1 (điểm phần trăm, pp) kèm khoảng tin cậy 95% CI (Paired Bootstrap B = 10.000)")
    ax.set_title("Kiểm định ý nghĩa thống kê (Stratified Paired Bootstrap, N = 11.974) cho 10 phép đối chứng trọng tâm")
    ax.grid(axis="x", linestyle=":", alpha=0.6, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend box
    ax.text(
        18.2, 0.3,
        "Ghi chú thống kê:\n• *** : p < 0,0001 (rất có ý nghĩa)\n• ns  : p > 0,05 (không khác biệt\n  có ý nghĩa thống kê — CI chứa 0)",
        fontsize=8.0, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1", lw=0.9)
    )

    fig.savefig(OUT_DIR / "fig4_forest_plot_significance.png")
    plt.close(fig)


def fig5_heatmap_12_tasks():
    """12-task exact F1 heatmap across key Qwen3-0.6B stages, Pure SFT, and Llama-3.2-1B."""
    tasks_lbl = [
        "SST2 (BSA)", "Twitter17 (BSA)", "IMDb (BSA)", "Yelp2 (BSA)",
        "TweetEval (MSA)", "Intimacy (MSA)", "Irony18 (MSA)", "P-Stance (MSA)",
        "ACSA Rest16 (FSA)", "ATSA Rest16 (FSA)", "Opener SSA (FSA)", "ASQP Rest16 (FSA)",
        "AVG-12 F1 (%)"
    ]
    cols = [
        "Qwen3\nBase Raw",
        "Pha 1\nSeqKD r=16",
        "Pha 3\nFSA r=64",
        "Qwen3\nPure SFT",
        "Qwen3\nFCB-Replay",
        "Qwen3\nOnly 4-Shot",
        "Qwen2.5-0.5B\nOnly 4-Shot",
        "Llama-3.2-1B\nOnly 4-Shot",
    ]
    data = np.array([
        [87.37, 89.20, 91.37, 91.98, 90.61, 91.27, 90.49, 92.86],
        [48.73, 60.96, 49.04, 67.98, 63.16, 66.58, 68.96, 70.78],
        [82.75, 89.29, 88.88, 89.19, 90.10, 90.40, 88.31, 91.99],
        [90.20, 96.00, 95.50, 96.00, 95.80, 95.20, 94.60, 97.60],
        [59.75, 68.93, 66.40, 71.60, 69.10, 73.89, 72.19, 75.17],
        [34.01, 38.05, 35.49, 40.15, 46.63, 48.99, 26.05, 40.42],
        [62.54, 68.15, 66.27, 39.98, 64.45, 51.43, 37.63, 66.37],
        [61.55, 65.55, 65.40, 66.55, 72.18, 67.84, 62.51, 64.58],
        [36.73, 41.69, 68.26, 70.09, 64.49, 69.83, 62.91, 65.26],
        [36.57, 42.63, 59.53, 63.54, 57.54, 64.56, 55.48, 63.02],
        [18.47, 20.59, 45.04, 46.10, 41.89, 46.77, 39.78, 42.31],
        [9.59,  12.58, 34.69, 42.84, 33.17, 40.58, 39.45, 38.96],
        [52.36, 57.80, 63.82, 65.50, 65.76, 67.28, 61.53, 67.44],
    ])

    fig, ax = plt.subplots(figsize=(11.6, 6.2))
    im = ax.imshow(data, cmap="YlGnBu", aspect="auto", vmin=10, vmax=98)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            txt_col = "#FFFFFF" if val >= 68 else "#0F172A"
            fw = "bold" if (i == 12 or val == data[i].max()) else "normal"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8.3, color=txt_col, fontweight=fw)

    # Horizontal group separators
    for y_sep in (3.5, 7.5, 11.5):
        ax.axhline(y_sep, color="#0F172A", linewidth=1.6 if y_sep == 11.5 else 1.1)

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, fontsize=8.3, fontweight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(tasks_lbl)))
    ax.set_yticklabels(tasks_lbl, fontsize=8.5)
    ax.set_title("Bản đồ nhiệt Strict Exact Match F1 (%) trên 12/12 tập SentiBench (N = 11.974)", pad=32)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Exact Match F1 (%)", fontsize=8.5)

    fig.savefig(OUT_DIR / "fig5_heatmap_12_tasks.png")
    plt.close(fig)


def fig6_ablation_lora_and_seeds():
    """Two-panel chart: (a) LoRA rank scaling across task families, (b) 3-seed stability & Branch B merging."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6))

    # Panel (a): LoRA rank scaling (r=16, r=32, r=64 FCB-Replay vs Only 4-Shot r=64)
    ranks = [16, 32, 64]
    bsa = [81.91, 82.86, 84.17]
    msa = [61.65, 62.98, 59.87]
    fsa = [43.63, 47.50, 52.22]
    avg = [62.40, 64.45, 65.42]

    ax1.plot(ranks, bsa, marker="s", lw=2.0, color=C_BLUE, label="BSA Mean (4 tập)")
    ax1.plot(ranks, msa, marker="^", lw=2.0, color=C_TEAL, label="MSA Mean (4 tập)")
    ax1.plot(ranks, fsa, marker="D", lw=2.2, color=C_ORANGE, label="ABSA/FSA Mean (4 tập)")
    ax1.plot(ranks, avg, marker="o", lw=2.4, color=C_NAVY, linestyle="--", label="Avg-12 F1 (FCB-Replay)")
    # Highlight Only 4-Shot r=64 (3-seed mean)
    ax1.scatter([64], [66.68], s=75, color=C_RED, zorder=6, label="Only 4-Shot r=64 (TB 3 seed: 66,68%)")

    for r, v in zip(ranks, fsa):
        ax1.text(r, v - 3.2, f"{v:.1f}%", ha="center", fontsize=8.0, fontweight="bold", color=C_ORANGE)
    for r, v in zip(ranks, avg):
        y_off = -3.0 if r == 64 else 1.5
        ax1.text(r, v + y_off, f"{v:.2f}%", ha="center", fontsize=8.0, fontweight="bold", color=C_NAVY)
    ax1.text(64, 68.2, "66,68%", ha="center", fontsize=8.2, fontweight="bold", color=C_RED)

    ax1.set_xticks([16, 32, 64])
    ax1.set_xticklabels(["r = 16\n(α=32)", "r = 32\n(α=64)", "r = 64\n(α=128)"])
    ax1.set_ylim(34, 92)
    ax1.set_ylabel("F1 (%)")
    ax1.set_title("(a) Ảnh hưởng của hạng LoRA đến 3 họ bài toán (Qwen3-0.6B)")
    ax1.legend(loc="center left", bbox_to_anchor=(0.01, 0.25), fontsize=7.4, frameon=True, framealpha=0.94)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): 3-seed stability + Branch B comparison
    labels = [
        "WiSE-FT\n(r=80)",
        "SVD-DARE\n(r=64)",
        "0-Shot\nUpsample",
        "Pure SFT\n(bỏ 80k)",
        "FCB-Replay\n(3 seed)",
        "Only 4-Shot\n(3 seed)",
    ]
    means = [62.07, 62.33, 63.45, 65.50, 65.42, 66.68]
    stds = [0.0, 0.0, 0.0, 0.0, 0.85, 0.57]
    cols = [C_GRAY, C_GRAY, C_ORANGE, C_BLUE, C_TEAL, C_NAVY]

    xb = np.arange(len(labels))
    ax2.bar(xb, means, yerr=stds, capsize=4, width=0.56, color=cols, edgecolor="#1E293B", lw=0.8, zorder=3)
    # Plot individual seed dots for the 3-seed runs
    ax2.scatter([4, 4, 4], [65.76, 66.04, 64.45], color="#0F172A", s=22, zorder=5, label="Điểm từng seed (42, 43, 44)")
    ax2.scatter([5, 5, 5], [67.28, 66.60, 66.16], color="#0F172A", s=22, zorder=5)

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
    fig.savefig(OUT_DIR / "fig6_ablation_lora_and_seeds.png")
    plt.close(fig)


def fig7_calibration_and_stopstring_cases():
    """Two-panel concrete inference analysis: (a) Diverging Calibration deltas, (b) Real Stop-String example."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), gridspec_kw={"width_ratios": [1.0, 1.32]})

    # Panel (a): Diverging bar chart of Uniform Calibration vs WiSE-FT Raw (from BENCHMARK_LEDGER.md)
    tasks = ["SST2\n(cân bằng)", "ASQP\n(+FSM)", "ATSA\n(+FSM)", "P-Stance", "TweetEval", "Irony18\n(lệch)", "Twitter17\n(lệch neutral)", "Intimacy\n(lệch thấp)"]
    deltas = [+1.49, +0.27, +3.75, -0.32, -0.78, -9.70, -16.32, -20.55]
    y = np.arange(len(tasks))[::-1]
    cols = [C_GREEN if d >= 0 else C_RED for d in deltas]

    ax1.axvline(0, color="#1E293B", lw=1.0)
    ax1.barh(y, deltas, height=0.58, color=cols, edgecolor="#1E293B", lw=0.7, zorder=3)
    for yi, d in zip(y, deltas):
        offset = 0.55 if d >= 0 else -0.55
        ha = "left" if d >= 0 else "right"
        ax1.text(d + offset, yi, f"{d:+.2f} pp", va="center", ha=ha, fontsize=8.0, fontweight="bold",
                 color=C_GREEN if d >= 0 else C_RED)

    ax1.set_yticks(y)
    ax1.set_yticklabels(tasks, fontsize=8.2)
    ax1.set_xlim(-27.0, 9.0)
    ax1.set_xlabel("Biến động F1 khi bật Uniform Calibration (pp)")
    ax1.set_title("(a) Tác động 2 chiều của Contextual Calibration")
    ax1.grid(axis="x", linestyle=":", alpha=0.6, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Concrete real example of Stop Strings preventing Prompt Bleeding
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.text(0.5, 0.955, "(b) Minh họa thực tế cơ chế Stop Strings trên Opener / ASQP",
             ha="center", va="center", fontsize=10.2, fontweight="bold", color=C_NAVY)

    _draw_box(
        ax2, 0.02, 0.49, 0.96, 0.40,
        "KHÔNG dùng Stop Strings → Sinh tràn ngữ cảnh (Prompt Bleeding)",
        "Đầu ra thô thực tế trên tập Opener (mẫu kiểm thử thật):\n"
        "[('NULL', 'NULL', 'NULL', 'NULL')]\n"
        'Now, let\'s analyze the sentiment of "It is very dirty."\n'
        "Sentiment: negative ... tuple: (NULL, 'It', 'very dirty', 'negative')\n"
        "→ Parser trích nhầm tuple giả, làm giảm Precision & tốn 3× thời gian.",
        edge=C_RED, fill="#FEF2F2", title_bg=C_RED, fontsize=7.9
    )

    _draw_box(
        ax2, 0.02, 0.06, 0.96, 0.35,
        "CÓ Stop Strings (']\\n', '\\n\\n', '\\nSentence:') → Dừng đúng biên",
        "Đầu ra thực tế sau khi kích hoạt Stop Strings:\n"
        "[('NULL', 'NULL', 'NULL', 'NULL')]   <STOP>\n"
        "• Triệt tiêu >97% lỗi Prompt Bleeding trên cả 4 bài ABSA/FSA\n"
        "• Loại bỏ hoàn toàn nhiễu chuỗi hậu kiểm và giảm độ trễ suy luận.",
        edge=C_GREEN, fill="#F0FDF4", title_bg=C_GREEN, fontsize=8.0
    )

    ax2.annotate("", xy=(0.5, 0.42), xytext=(0.5, 0.485),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.4", color=C_NAVY, lw=1.8))

    plt.tight_layout(w_pad=1.5)
    fig.savefig(OUT_DIR / "fig7_calibration_and_stopstring_cases.png")
    plt.close(fig)


def main():
    fig1_unified_examples_overview()
    fig2_chunked_loss_and_4shot_mechanism()
    fig3_trajectory_and_cross_model()
    fig4_forest_plot_significance()
    fig5_heatmap_12_tasks()
    fig6_ablation_lora_and_seeds()
    fig7_calibration_and_stopstring_cases()
    print(f"Generated 7 figures in {OUT_DIR}:")
    for p in sorted(OUT_DIR.glob("*.png")):
        print(f"  - {p.name} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
