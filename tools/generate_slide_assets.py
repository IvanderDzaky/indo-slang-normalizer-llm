#!/usr/bin/env python3
"""Generate and stage all editorial visual assets for presentasi/assets/."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DECK = ROOT / "presentasi"
ASSETS = DECK / "assets"

# Locked Editorial Design Tokens
BG_CANVAS = "#F7F5F0"
BG_SURFACE = "#EFECE5"
BG_WHITE = "#FFFFFF"
BORDER = "#DCD5C8"
INK_PRIMARY = "#141923"
INK_SECONDARY = "#434B59"
INK_MUTED = "#5F6878"
ACCENT = "#B51A2B"
ACCENT_DARK = "#8C1220"
ACCENT_SOFT = "#F8E8EA"
BASELINE = "#8C95A6"
SLATE_DARK = "#2B3445"


def setup_dirs() -> None:
    for sub in ("logos", "icons", "charts", "diagrams", "images"):
        (ASSETS / sub).mkdir(parents=True, exist_ok=True)


def stage_static_assets() -> None:
    shutil.copyfile(ROOT / "laporan/Tel-U-Logo.png", ASSETS / "logos/tel-u-logo.png")
    shutil.copyfile(ROOT / "docs/assets/gradio_demo.png", ASSETS / "images/gradio_demo.png")
    shutil.copyfile(
        ROOT / "docs/assets/ollama_eval_terminal.png",
        ASSETS / "images/ollama_eval_terminal.png",
    )


def write_lucide_icons() -> None:
    """Consistent single-library Lucide SVGs with locked stroke-width=1.75."""
    svg_wrap = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" '
        'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.75" '
        'stroke-linecap="round" stroke-linejoin="round">{body}</svg>\n'
    )
    icons = {
        "alert-triangle": (
            ACCENT,
            '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>'
            '<path d="M12 9v4"/><path d="M12 17h.01"/>',
        ),
        "shield-check": (
            INK_PRIMARY,
            '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/>'
            '<path d="m9 12 2 2 4-4"/>',
        ),
        "database": (
            INK_PRIMARY,
            '<ellipse cx="12" cy="5" rx="9" ry="3"/>'
            '<path d="M3 5v14a9 3 0 0 0 18 0V5"/>'
            '<path d="M3 12a9 3 0 0 0 18 0"/>',
        ),
        "filter": (
            ACCENT,
            '<polygon points="22 3 2 3 10 12.46 10 19 14 21 14 12.46 22 3"/>',
        ),
        "git-compare": (
            ACCENT,
            '<circle cx="18" cy="18" r="3"/><circle cx="6" cy="6" r="3"/>'
            '<path d="M13 6h3a2 2 0 0 1 2 2v7"/><path d="M11 18H8a2 2 0 0 1-2-2V9"/>',
        ),
        "trending-up": (
            ACCENT,
            '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/>'
            '<polyline points="16 7 22 7 22 13"/>',
        ),
        "check-circle": (
            INK_PRIMARY,
            '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/>'
            '<path d="m9 11 3 3L22 4"/>',
        ),
        "message-square": (
            ACCENT,
            '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
        ),
        "search": (
            ACCENT,
            '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
        ),
        "arrow-up-right": (
            INK_PRIMARY,
            '<path d="M7 7h10v10"/><path d="M7 17 17 7"/>',
        ),
    }
    for name, (color, body) in icons.items():
        (ASSETS / "icons" / f"{name}.svg").write_text(
            svg_wrap.format(color=color, body=body), encoding="utf-8"
        )


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["IBM Plex Sans", "Segoe UI", "DejaVu Sans"],
            "axes.facecolor": BG_CANVAS,
            "figure.facecolor": BG_CANVAS,
            "axes.edgecolor": BORDER,
            "axes.linewidth": 1.0,
            "axes.labelcolor": INK_PRIMARY,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_PRIMARY,
            "text.color": INK_PRIMARY,
            "grid.color": "#DFD9CE",
            "grid.linestyle": "--",
            "grid.linewidth": 0.8,
        }
    )


def generate_loss_curve() -> None:
    """300 DPI Training vs Validation Loss from real checkpoint-208/trainer_state.json."""
    state_path = ROOT / "outputs/qwen25-qlora/checkpoint-208/trainer_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    history = state["log_history"]

    train_steps = [h["step"] for h in history if "loss" in h]
    train_loss = [h["loss"] for h in history if "loss" in h]
    eval_steps = [h["step"] for h in history if "eval_loss" in h]
    eval_loss = [h["eval_loss"] for h in history if "eval_loss" in h]

    fig, ax = plt.subplots(figsize=(9.8, 5.4), dpi=300)
    fig.patch.set_facecolor(BG_CANVAS)
    ax.set_facecolor(BG_CANVAS)

    # Subtle epoch boundary dividers (52 steps/epoch)
    for ep, step in enumerate((52, 104, 156, 208), start=1):
        ax.axvline(step, color="#E4DED2", linestyle=":", linewidth=1.1, zorder=1)
        ax.text(
            step - 2,
            1.23,
            f"Epoch {ep}",
            fontsize=8.5,
            color=INK_MUTED,
            ha="right",
            va="top",
        )

    ax.grid(axis="y", zorder=0, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Plot curves
    ax.plot(
        train_steps,
        train_loss,
        color=SLATE_DARK,
        linewidth=2.4,
        marker="o",
        markersize=4.5,
        label="Training Loss (assistant-only masking)",
        zorder=3,
    )
    ax.plot(
        eval_steps,
        eval_loss,
        color=ACCENT,
        linewidth=2.7,
        marker="s",
        markersize=5.2,
        label="Validation Loss (52 sampel held-out val)",
        zorder=4,
    )

    # Highlight key points with non-overlapping editorial annotations
    ax.scatter([104], [0.6897], color=ACCENT, s=75, zorder=5, edgecolors=BG_WHITE, linewidths=1.5)
    ax.annotate(
        "Min Val Loss: 0,6897\n(Step 104 / Akhir Epoch 2)",
        xy=(104, 0.6897),
        xytext=(116, 0.96),
        fontsize=9.2,
        fontweight="bold",
        color=ACCENT_DARK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor=ACCENT_SOFT, edgecolor=ACCENT, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.2, connectionstyle="arc3,rad=-0.15"),
    )

    ax.scatter([200], [0.1198], color=SLATE_DARK, s=70, zorder=5, edgecolors=BG_WHITE, linewidths=1.5)
    ax.annotate(
        "Train Loss Final: 0,1198\n(Step 200)",
        xy=(200, 0.1198),
        xytext=(174, 0.34),
        ha="center",
        fontsize=9.0,
        fontweight="bold",
        color=INK_PRIMARY,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=BG_SURFACE, edgecolor=BORDER, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=SLATE_DARK, lw=1.2, connectionstyle="arc3,rad=-0.16"),
    )

    ax.scatter([208], [0.7451], color=ACCENT_DARK, s=70, zorder=5, edgecolors=BG_WHITE, linewidths=1.5)
    ax.annotate(
        "Checkpoint Dipilih: Step 208\n(Val 0,7451 | Teruji Unggul di test.jsonl)",
        xy=(208, 0.7451),
        xytext=(124, 0.50),
        fontsize=8.8,
        color=INK_PRIMARY,
        bbox=dict(boxstyle="round,pad=0.32", facecolor=BG_WHITE, edgecolor=BORDER, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=INK_SECONDARY, lw=1.1, connectionstyle="arc3,rad=-0.18"),
    )

    ax.set_xlim(4, 216)
    ax.set_ylim(0.0, 1.28)
    ax.set_xlabel("Langkah Optimasi (Global Step, Batch Efektif = 8)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.set_ylabel("Cross-Entropy Loss (Assistant Tokens)", fontsize=10.5, fontweight="bold", labelpad=8)
    ax.tick_params(labelsize=9.5)
    ax.legend(
        loc="lower left",
        frameon=True,
        facecolor=BG_WHITE,
        edgecolor=BORDER,
        fontsize=9.5,
        borderpad=0.55,
    )

    fig.tight_layout(pad=0.8)
    fig.savefig(ASSETS / "charts/loss_curve_editorial.png", dpi=300, facecolor=BG_CANVAS)
    plt.close(fig)


def generate_ablation_progression() -> None:
    """300 DPI horizontal progression of ChrF++ across all 7 tested configurations."""
    labels = [
        "Base PyTorch (4-bit NF4)",
        "Base Ollama (qwen2.5:1.5b)",
        "v2 Step 104 (GGUF, non-imatrix)",
        "v2 Step 208 (PyTorch NF4)",
        "v2 Final (GGUF + imatrix, llama-srv)",
        "v2 Final (Resmi Ollama, eval script)",
        "v2 Final (Ollama, opsi temp=0.1)",
    ]
    values = [36.12, 37.03, 56.40, 58.80, 59.05, 60.05, 60.62]
    colors = [
        BASELINE,
        BASELINE,
        "#6D7686",
        "#4E5768",
        SLATE_DARK,
        ACCENT,
        ACCENT_DARK,
    ]

    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=300)
    fig.patch.set_facecolor(BG_CANVAS)
    ax.set_facecolor(BG_CANVAS)

    y = np.arange(len(labels))
    bars = ax.barh(y, values, height=0.60, color=colors, edgecolor="none", zorder=3)

    ax.grid(axis="x", zorder=0, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.8)
    ax.set_xlim(0, 72)
    ax.set_xlabel("Skor ChrF++ pada 52 Sampel Held-Out test.jsonl (Lebih Tinggi = Lebih Baik)", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_title("Progresi Skor ChrF++ Lintas Checkpoint & Kuantisasi", fontsize=11.5, fontweight="bold", loc="left", pad=12, color=INK_PRIMARY)

    # Bold winner tick labels
    for idx, tick in enumerate(ax.get_yticklabels()):
        if idx in (5, 6):
            tick.set_fontweight("bold")
            tick.set_color(ACCENT_DARK if idx == 6 else ACCENT)

    for idx, (bar, val) in enumerate(zip(bars, values)):
        suffix = "  (+23,02 vs Base)" if idx == 5 else ""
        weight = "bold" if idx in (5, 6) else "normal"
        col = ACCENT if idx == 5 else (ACCENT_DARK if idx == 6 else INK_PRIMARY)
        ax.text(
            val + 0.9,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}".replace(".", ",") + suffix,
            va="center",
            ha="left",
            fontsize=9.4,
            fontweight=weight,
            color=col,
        )

    fig.tight_layout(pad=0.8)
    fig.savefig(ASSETS / "charts/ablation_progression_editorial.png", dpi=300, facecolor=BG_CANVAS)
    plt.close(fig)


def generate_error_reduction_chart() -> None:
    """300 DPI grouped bar chart for WER and CER (Base Ollama vs Fine-Tuned Ollama)."""
    metrics = ["Word Error Rate\n(WER, ↓)", "Character Error Rate\n(CER, ↓)"]
    base_vals = [1.0443, 0.7737]
    ft_vals = [0.5011, 0.3743]
    deltas = ["-52,0%", "-51,6%"]

    x = np.arange(len(metrics))
    width = 0.32

    fig, ax = plt.subplots(figsize=(5.8, 5.2), dpi=300)
    fig.patch.set_facecolor(BG_CANVAS)
    ax.set_facecolor(BG_CANVAS)

    b1 = ax.bar(x - width / 2, base_vals, width, label="qwen2.5:1.5b (Base)", color=BASELINE, zorder=3)
    b2 = ax.bar(x + width / 2, ft_vals, width, label="qwen2.5-gaul-ft (Fine-Tuned)", color=ACCENT, zorder=3)

    ax.grid(axis="y", zorder=0, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10.2, fontweight="bold")
    ax.set_ylim(0, 1.24)
    ax.set_ylabel("Tingkat Kesalahan (Lebih Rendah = Lebih Baik)", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_title("Penurunan Kesalahan Kata & Karakter (Resmi Ollama)", fontsize=11.0, fontweight="bold", loc="left", pad=12, color=INK_PRIMARY)

    for bar, val in zip(b1, base_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.025,
            f"{val:.4f}".replace(".", ","),
            ha="center",
            va="bottom",
            fontsize=9.4,
            color=INK_SECONDARY,
        )

    for bar, val, delta in zip(b2, ft_vals, deltas):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.025,
            f"{val:.4f}\n({delta})".replace(".", ","),
            ha="center",
            va="bottom",
            fontsize=9.4,
            fontweight="bold",
            color=ACCENT_DARK,
        )

    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor=BG_WHITE,
        edgecolor=BORDER,
        fontsize=9.0,
    )

    fig.tight_layout(pad=0.8)
    fig.savefig(ASSETS / "charts/benchmark_ollama_editorial.png", dpi=300, facecolor=BG_CANVAS)
    plt.close(fig)


def write_architecture_svg() -> None:
    """Clean token-matched editorial 6-stage horizontal architecture SVG (concise labels)."""
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1680 356" width="1680" height="356">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{INK_SECONDARY}"/>
    </marker>
    <marker id="arrow-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{ACCENT}"/>
    </marker>
  </defs>

  <rect width="1680" height="356" fill="{BG_CANVAS}"/>

  <!-- Shared Config Backbone Bar -->
  <rect x="24" y="274" width="1632" height="62" rx="10" fill="{BG_SURFACE}" stroke="{BORDER}" stroke-width="1.5"/>
  <text x="52" y="311" font-family="IBM Plex Mono, Consolas, monospace" font-size="16" font-weight="700" fill="{ACCENT}">configs/model_config.yaml:</text>
  <text x="336" y="311" font-family="IBM Plex Sans, Segoe UI, sans-serif" font-size="16" fill="{INK_SECONDARY}">System Prompt EYD · LoRA r=16/α=16 · OOV Pre-Grounding · Retry=1</text>

  <!-- Vertical connector ticks -->
  <line x1="152" y1="242" x2="152" y2="274" stroke="{BORDER}" stroke-width="1.5" stroke-dasharray="4 4"/>
  <line x1="428" y1="242" x2="428" y2="274" stroke="{BORDER}" stroke-width="1.5" stroke-dasharray="4 4"/>
  <line x1="704" y1="242" x2="704" y2="274" stroke="{BORDER}" stroke-width="1.5" stroke-dasharray="4 4"/>
  <line x1="980" y1="242" x2="980" y2="274" stroke="{BORDER}" stroke-width="1.5" stroke-dasharray="4 4"/>
  <line x1="1256" y1="242" x2="1256" y2="274" stroke="{ACCENT}" stroke-width="1.5" stroke-dasharray="4 4"/>
  <line x1="1532" y1="242" x2="1532" y2="274" stroke="{BORDER}" stroke-width="1.5" stroke-dasharray="4 4"/>

  <!-- Stage 1 -->
  <g transform="translate(24, 18)">
    <rect width="256" height="224" rx="12" fill="{BG_WHITE}" stroke="{BORDER}" stroke-width="1.5"/>
    <text x="22" y="40" font-family="IBM Plex Mono, Consolas, monospace" font-size="14" font-weight="700" fill="{INK_MUTED}">01</text>
    <text x="22" y="74" font-family="Bricolage Grotesque, Segoe UI, sans-serif" font-size="22" font-weight="700" fill="{INK_PRIMARY}">Korpus</text>
    <line x1="22" y1="92" x2="234" y2="92" stroke="{BORDER}" stroke-width="1"/>
    <text x="22" y="130" font-family="IBM Plex Sans, Segoe UI, sans-serif" font-size="16.5" fill="{INK_SECONDARY}">500 seed + CSUI</text>
    <text x="22" y="162" font-family="IBM Plex Sans, Segoe UI, sans-serif" font-size="16.5" fill="{INK_SECONDARY}">143 entri RAG</text>
  </g>

  <line x1="280" y1="130" x2="298" y2="130" stroke="{INK_SECONDARY}" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- Stage 2 -->
  <g transform="translate(300, 18)">
    <rect width="256" height="224" rx="12" fill="{BG_WHITE}" stroke="{BORDER}" stroke-width="1.5"/>
    <text x="22" y="40" font-family="IBM Plex Mono, Consolas, monospace" font-size="14" font-weight="700" fill="{INK_MUTED}">02</text>
    <text x="22" y="74" font-family="Bricolage Grotesque, Segoe UI, sans-serif" font-size="22" font-weight="700" fill="{INK_PRIMARY}">Split Data</text>
    <line x1="22" y1="92" x2="234" y2="92" stroke="{BORDER}" stroke-width="1"/>
    <text x="22" y="130" font-family="IBM Plex Sans, Segoe UI, sans-serif" font-size="16.5" fill="{INK_SECONDARY}">416/52/52 ChatML</text>
    <text x="22" y="162" font-family="IBM Plex Sans, Segoe UI, sans-serif" font-size="16.5" fill="{INK_SECONDARY}">40 OOD (0 leak)</text>
  </g>

  <line x1="556" y1="130" x2="574" y2="130" stroke="{INK_SECONDARY}" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- Stage 3 -->
  <g transform="translate(576, 18)">
    <rect width="256" height="224" rx="12" fill="{BG_WHITE}" stroke="{BORDER}" stroke-width="1.5"/>
    <text x="22" y="40" font-family="IBM Plex Mono, Consolas, monospace" font-size="14" font-weight="700" fill="{INK_MUTED}">03</text>
    <text x="22" y="74" font-family="Bricolage Grotesque, Segoe UI, sans-serif" font-size="22" font-weight="700" fill="{INK_PRIMARY}">QLoRA 4-Bit</text>
    <line x1="22" y1="92" x2="234" y2="92" stroke="{BORDER}" stroke-width="1"/>
    <text x="22" y="130" font-family="IBM Plex Sans, Segoe UI, sans-serif" font-size="16.5" fill="{INK_SECONDARY}">NF4 bf16, 4 ep</text>
    <text x="22" y="162" font-family="IBM Plex Mono, Consolas, monospace" font-size="14.5" fill="{INK_MUTED}">VRAM 1,61 GB</text>
  </g>

  <line x1="832" y1="130" x2="850" y2="130" stroke="{INK_SECONDARY}" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- Stage 4 -->
  <g transform="translate(852, 18)">
    <rect width="256" height="224" rx="12" fill="{BG_WHITE}" stroke="{BORDER}" stroke-width="1.5"/>
    <text x="22" y="40" font-family="IBM Plex Mono, Consolas, monospace" font-size="14" font-weight="700" fill="{INK_MUTED}">04</text>
    <text x="22" y="74" font-family="Bricolage Grotesque, Segoe UI, sans-serif" font-size="22" font-weight="700" fill="{INK_PRIMARY}">GGUF Imatrix</text>
    <line x1="22" y1="92" x2="234" y2="92" stroke="{BORDER}" stroke-width="1"/>
    <text x="22" y="130" font-family="IBM Plex Sans, Segoe UI, sans-serif" font-size="16.5" fill="{INK_SECONDARY}">Q4_K_M + imatrix</text>
    <text x="22" y="162" font-family="IBM Plex Mono, Consolas, monospace" font-size="14.5" fill="{INK_MUTED}">940,4 MB</text>
  </g>

  <line x1="1108" y1="130" x2="1126" y2="130" stroke="{ACCENT}" stroke-width="2.2" marker-end="url(#arrow-accent)"/>

  <!-- Stage 5 (Accent Differentiator) -->
  <g transform="translate(1128, 18)">
    <rect width="256" height="224" rx="12" fill="{ACCENT_SOFT}" stroke="{ACCENT}" stroke-width="2"/>
    <text x="22" y="40" font-family="IBM Plex Mono, Consolas, monospace" font-size="14" font-weight="700" fill="{ACCENT}">05 PEMBEDA</text>
    <text x="22" y="74" font-family="Bricolage Grotesque, Segoe UI, sans-serif" font-size="22" font-weight="700" fill="{INK_PRIMARY}">RAG + Guardrail</text>
    <line x1="22" y1="92" x2="234" y2="92" stroke="{ACCENT}" stroke-opacity="0.35" stroke-width="1"/>
    <text x="22" y="128" font-family="IBM Plex Sans, Segoe UI, sans-serif" font-size="16" fill="{INK_PRIMARY}">Pre-ground OOV</text>
    <text x="22" y="156" font-family="IBM Plex Sans, Segoe UI, sans-serif" font-size="16" fill="{INK_PRIMARY}">EYD &amp; retry</text>
    <rect x="22" y="176" width="166" height="30" rx="6" fill="{ACCENT}"/>
    <text x="34" y="196" font-family="IBM Plex Mono, Consolas, monospace" font-size="13.5" font-weight="700" fill="{BG_WHITE}">Zero-Retrain</text>
  </g>

  <line x1="1384" y1="130" x2="1402" y2="130" stroke="{INK_SECONDARY}" stroke-width="2" marker-end="url(#arrow)"/>

  <!-- Stage 6 -->
  <g transform="translate(1404, 18)">
    <rect width="252" height="224" rx="12" fill="{BG_WHITE}" stroke="{BORDER}" stroke-width="1.5"/>
    <text x="22" y="40" font-family="IBM Plex Mono, Consolas, monospace" font-size="14" font-weight="700" fill="{INK_MUTED}">06</text>
    <text x="22" y="74" font-family="Bricolage Grotesque, Segoe UI, sans-serif" font-size="22" font-weight="700" fill="{INK_PRIMARY}">Dual Serving</text>
    <line x1="22" y1="92" x2="230" y2="92" stroke="{BORDER}" stroke-width="1"/>
    <text x="22" y="130" font-family="IBM Plex Sans, Segoe UI, sans-serif" font-size="16" fill="{INK_SECONDARY}">Ollama + Docker</text>
    <text x="22" y="162" font-family="IBM Plex Sans, Segoe UI, sans-serif" font-size="16" fill="{INK_SECONDARY}">Gradio 4-Tab</text>
  </g>
</svg>
'''
    (ASSETS / "diagrams/architecture_pipeline.svg").write_text(svg, encoding="utf-8")


def write_cover_motif_svg() -> None:
    """Conceptual normalization visual for Cover Slide 01 (ZERO validation numbers, concise!)."""
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 720" width="640" height="720">
  <defs>
    <marker id="c-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="{ACCENT}"/>
    </marker>
  </defs>

  <rect width="640" height="720" rx="20" fill="{BG_SURFACE}" stroke="{BORDER}" stroke-width="1.5"/>

  <text x="36" y="48" font-family="IBM Plex Mono, Consolas, monospace" font-size="14" font-weight="700" letter-spacing="1.2" fill="{INK_MUTED}">ALUR TRANSFORMASI TEKS</text>

  <!-- Input Card -->
  <g transform="translate(36, 76)">
    <rect width="568" height="190" rx="14" fill="{BG_WHITE}" stroke="{BORDER}" stroke-width="1.5"/>
    <text x="24" y="36" font-family="IBM Plex Mono, Consolas, monospace" font-size="13.5" font-weight="700" fill="{INK_MUTED}">INPUT GAUL / SINGKATAN</text>

    <rect x="24" y="56" width="520" height="50" rx="8" fill="{BG_CANVAS}" stroke="{BORDER}" stroke-width="1"/>
    <text x="42" y="87" font-family="IBM Plex Mono, Consolas, monospace" font-size="17.5" fill="{INK_PRIMARY}">"gw gbs ikut kls bsk"</text>

    <rect x="24" y="118" width="520" height="50" rx="8" fill="{BG_CANVAS}" stroke="{BORDER}" stroke-width="1"/>
    <text x="42" y="149" font-family="IBM Plex Mono, Consolas, monospace" font-size="17.5" fill="{INK_PRIMARY}">"dia yapping mulu dari tadi"</text>
  </g>

  <line x1="320" y1="266" x2="320" y2="314" stroke="{ACCENT}" stroke-width="2.5" marker-end="url(#c-arrow)"/>

  <!-- Model Engine Pill -->
  <g transform="translate(56, 320)">
    <rect width="528" height="110" rx="14" fill="{INK_PRIMARY}"/>
    <text x="264" y="46" text-anchor="middle" font-family="Bricolage Grotesque, Segoe UI, sans-serif" font-size="22" font-weight="700" fill="{BG_WHITE}">QLoRA + Dynamic RAG + Guardrail</text>
    <text x="264" y="80" text-anchor="middle" font-family="IBM Plex Mono, Consolas, monospace" font-size="14" fill="#E6B8BE">Qwen2.5-1.5B · Ollama &amp; HF Spaces</text>
  </g>

  <line x1="320" y1="430" x2="320" y2="478" stroke="{ACCENT}" stroke-width="2.5" marker-end="url(#c-arrow)"/>

  <!-- Output Card -->
  <g transform="translate(36, 484)">
    <rect width="568" height="196" rx="14" fill="{BG_WHITE}" stroke="{ACCENT}" stroke-width="1.8"/>
    <text x="24" y="36" font-family="IBM Plex Mono, Consolas, monospace" font-size="13.5" font-weight="700" fill="{ACCENT}">OUTPUT BAKU (EYD V)</text>

    <rect x="24" y="56" width="520" height="52" rx="8" fill="{ACCENT_SOFT}"/>
    <text x="42" y="88" font-family="IBM Plex Sans, Segoe UI, sans-serif" font-size="17.5" font-weight="600" fill="{INK_PRIMARY}">"Saya tidak bisa mengikuti kelas besok."</text>

    <rect x="24" y="120" width="520" height="52" rx="8" fill="{ACCENT_SOFT}"/>
    <text x="42" y="152" font-family="IBM Plex Sans, Segoe UI, sans-serif" font-size="17.5" font-weight="600" fill="{INK_PRIMARY}">"Dia terus-terusan berbicara sejak tadi."</text>
  </g>
</svg>
'''
    (ASSETS / "diagrams/cover_motifs.svg").write_text(svg, encoding="utf-8")


def generate_hybrid_ablation_chart() -> None:
    """300 DPI grouped bar chart: 4-way ablation In-Domain vs OOD (ChrF++ & Semantic)."""
    data = json.loads((ROOT / "docs/benchmarks/hybrid_ablation_results.json").read_text(encoding="utf-8"))
    order = ["base", "base_rag", "qlora", "hybrid"]
    labels = ["Base\n1.5B", "Base +\nRAG", "QLoRA\nMurni", "Hybrid\n(QLoRA+RAG\n+Guardrail)"]

    id_chrf = [data["benchmarks"]["in_domain"][k]["metrics"]["chrf"] for k in order]
    ood_chrf = [data["benchmarks"]["ood"][k]["metrics"]["chrf"] for k in order]
    id_sem = [data["benchmarks"]["in_domain"][k]["metrics"]["semantic_similarity"] * 100 for k in order]
    ood_sem = [data["benchmarks"]["ood"][k]["metrics"]["semantic_similarity"] * 100 for k in order]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.9), dpi=300)
    fig.patch.set_facecolor(BG_CANVAS)
    x = np.arange(len(order))
    w = 0.34

    panels = [
        (axes[0], "ChrF++ (↑ lebih baik)", id_chrf, ood_chrf, 86, ""),
        (axes[1], "Semantic Similarity ×100 (↑)", id_sem, ood_sem, 108, "%"),
    ]
    for ax, title, v_id, v_ood, ylim, suf in panels:
        ax.set_facecolor(BG_CANVAS)
        ax.grid(axis="y", zorder=0, alpha=0.85)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        b_id = ax.bar(x - w / 2, v_id, w, label="In-Domain (52)", color=SLATE_DARK, zorder=3)
        b_ood = ax.bar(x + w / 2, v_ood, w, label="OOD Zero-Leak (40)", color=[BASELINE, "#7C8698", "#5A6577", ACCENT], zorder=3)

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8)
        ax.get_xticklabels()[-1].set_fontweight("bold")
        ax.get_xticklabels()[-1].set_color(ACCENT_DARK)
        ax.set_ylim(0, ylim)
        ax.set_title(title, fontsize=10.8, fontweight="bold", loc="left", pad=10, color=INK_PRIMARY)

        for bar, val in zip(b_id, v_id):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}".replace(".", ","), ha="center", va="bottom", fontsize=7.8, color=INK_SECONDARY)
        for idx, (bar, val) in enumerate(zip(b_ood, v_ood)):
            col = ACCENT_DARK if idx == 3 else INK_PRIMARY
            wt = "bold" if idx == 3 else "normal"
            ax.text(bar.get_x() + bar.get_width() / 2, val + 1.2, f"{val:.1f}".replace(".", ","), ha="center", va="bottom", fontsize=7.9, fontweight=wt, color=col)

    axes[0].legend(loc="upper left", frameon=True, facecolor=BG_WHITE, edgecolor=BORDER, fontsize=8.2)
    fig.tight_layout(pad=0.9)
    out_slide = ASSETS / "charts/hybrid_ablation_ood_editorial.png"
    fig.savefig(out_slide, dpi=300, facecolor=BG_CANVAS)
    plt.close(fig)
    shutil.copyfile(out_slide, ROOT / "docs/assets/hybrid_ablation_ood.png")
    shutil.copyfile(out_slide, ROOT / "laporan/hybrid_ablation_ood.png")


def generate_ood_category_chart() -> None:
    """300 DPI horizontal comparison QLoRA vs Hybrid across 4 OOD categories (ChrF++)."""
    data = json.loads((ROOT / "docs/benchmarks/hybrid_ablation_results.json").read_text(encoding="utf-8"))
    cats = [
        ("slang_oov_2025", "Slang OOV 2025\n(0 di train)"),
        ("kampus_akademik", "Kampus &\nAkademik"),
        ("chat_real_codemix", "Chat Real &\nCode-Mix"),
        ("jebakan_guardrail", "Jebakan EYD &\nGuardrail"),
    ]
    labels = [lbl for _, lbl in cats]
    q_vals = [data["benchmarks"]["ood"]["qlora"]["by_category"][k]["chrf"] for k, _ in cats]
    h_vals = [data["benchmarks"]["ood"]["hybrid"]["by_category"][k]["chrf"] for k, _ in cats]
    h_pass = [data["benchmarks"]["ood"]["hybrid"]["by_category"][k]["guardrail_pass_rate"] for k, _ in cats]

    fig, ax = plt.subplots(figsize=(6.4, 4.9), dpi=300)
    fig.patch.set_facecolor(BG_CANVAS)
    ax.set_facecolor(BG_CANVAS)

    y = np.arange(len(cats))
    h = 0.34
    b1 = ax.barh(y - h / 2, q_vals, h, label="QLoRA Murni", color=BASELINE, zorder=3)
    b2 = ax.barh(y + h / 2, h_vals, h, label="Hybrid (RAG+Guardrail)", color=ACCENT, zorder=3)

    ax.grid(axis="x", zorder=0, alpha=0.85)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.2, fontweight="bold")
    ax.set_xlim(0, 102)
    ax.set_xlabel("Skor ChrF++ per Kategori OOD (↑)", fontsize=9.5, fontweight="bold", labelpad=8)
    ax.set_title("Lonjakan Per Kategori OOD (n=10 / kategori)", fontsize=10.8, fontweight="bold", loc="left", pad=10, color=INK_PRIMARY)

    for bar, val in zip(b1, q_vals):
        ax.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f}".replace(".", ","), va="center", ha="left", fontsize=8.3, color=INK_SECONDARY)
    for bar, val, p_rate in zip(b2, h_vals, h_pass):
        ax.text(val + 1.0, bar.get_y() + bar.get_height() / 2, f"{val:.1f} ({p_rate:.0f}%)".replace(".", ","), va="center", ha="left", fontsize=8.3, fontweight="bold", color=ACCENT_DARK)

    ax.legend(loc="lower right", frameon=True, facecolor=BG_WHITE, edgecolor=BORDER, fontsize=8.2)
    fig.tight_layout(pad=0.9)
    out_slide = ASSETS / "charts/ood_category_editorial.png"
    fig.savefig(out_slide, dpi=300, facecolor=BG_CANVAS)
    plt.close(fig)
    shutil.copyfile(out_slide, ROOT / "docs/assets/ood_category_breakdown.png")
    shutil.copyfile(out_slide, ROOT / "laporan/ood_category_breakdown.png")


def main() -> int:
    setup_dirs()
    stage_static_assets()
    write_lucide_icons()
    configure_matplotlib()
    generate_loss_curve()
    generate_ablation_progression()
    generate_error_reduction_chart()
    generate_hybrid_ablation_chart()
    generate_ood_category_chart()
    write_architecture_svg()
    write_cover_motif_svg()
    print("All visual assets generated successfully in:", ASSETS)
    for p in sorted(ASSETS.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(DECK)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
