"""Plot Stage-1 & Stage-2 training/validation diagnostics and evaluation comparison charts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.config import CHECKPOINT_DIR, EVAL_DIR


def plot_stage1(log_path: Path, out_png: Path):
    if not log_path.exists():
        return
    train_rows, val_rows = [], []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("type") == "val":
            val_rows.append(row)
        else:
            train_rows.append(row)

    if not train_rows:
        return

    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), dpi=130)
    steps = [r["step"] for r in train_rows]

    # 1. JEPA Fine & Macro Dynamics Loss
    ax = axes[0, 0]
    ax.plot(steps, [r["jepa_fine"] for r in train_rows], label="JEPA Fine (TF+Rollout)", lw=1.6)
    ax.plot(steps, [r["jepa_macro"] for r in train_rows], label="JEPA Macro (16-step)", lw=1.6)
    if val_rows:
        vs = [r["step"] for r in val_rows]
        ax.plot(vs, [r["val_jepa_macro"] for r in val_rows], "o--", label="Val JEPA Macro", lw=1.5)
    ax.set_title("JEPA World-Model Dynamics Loss")
    ax.set_xlabel("Step")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # 2. Flow Matching Policy Loss
    ax = axes[0, 1]
    ax.plot(steps, [r["fm"] for r in train_rows], label="Train Flow-Matching", lw=1.6, color="#2a7b5f")
    if val_rows:
        ax.plot([r["step"] for r in val_rows], [r["val_fm"] for r in val_rows], "o--", label="Val Flow-Matching", lw=1.6, color="#d95f02")
    ax.set_title("Flow-Matching Action Chunking Loss")
    ax.set_xlabel("Step")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # 3. SIGReg & SADL Anti-Collapse
    ax = axes[0, 2]
    ax.plot(steps, [r["sigreg"] for r in train_rows], label="SIGReg (Epps-Pulley)", lw=1.6)
    ax.plot(steps, [r["sadl"] for r in train_rows], label="SADL (Supply-Demand)", lw=1.6)
    ax.set_title("Collapse-Proof Regularizers (LeWM + SADL)")
    ax.set_xlabel("Step")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # 4. Macro Prediction Cosine Similarity
    ax = axes[1, 0]
    ax.plot(steps, [r["cos_macro"] for r in train_rows], label="Train Macro CosSim", lw=1.6)
    if val_rows:
        ax.plot([r["step"] for r in val_rows], [r["val_cos_macro"] for r in val_rows], "o--", label="Val Macro CosSim", lw=1.6)
    ax.set_title("JEPA 16-Step Future Latent Cosine Similarity")
    ax.set_xlabel("Step")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # 5. Coated-Side-UP Classification Accuracy & Imagined Fail AUC
    ax = axes[1, 1]
    ax.plot(steps, [r["ori_acc"] * 100 for r in train_rows], label="Train Coated-UP Acc (%)", lw=1.6)
    if val_rows:
        vs = [r["step"] for r in val_rows]
        ax.plot(vs, [r["val_ori_acc"] * 100 for r in val_rows], "o--", label="Val Coated-UP Acc (%)", lw=1.6)
        aucs = [r.get("val_imag_fail_auc", -1) * 100 for r in val_rows]
        if any(a > 0 for a in aucs):
            ax.plot(vs, aucs, "s--", label="Val Imagined Fail AUC (%)", lw=1.5)
    ax.set_title("Coated-Side-UP Accuracy & Imagined Fail AUC")
    ax.set_xlabel("Step")
    ax.set_ylim(40, 102)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # 6. Effective Rank (eRank of visual H & Z)
    ax = axes[1, 2]
    if val_rows:
        vs = [r["step"] for r in val_rows]
        h_key = "val_erank_vis_H" if "val_erank_vis_H" in val_rows[0] else "val_erank_H"
        z_key = "val_erank_vis_Z" if "val_erank_vis_Z" in val_rows[0] else "val_erank_Z"
        ax.plot(vs, [r.get(h_key, 0) for r in val_rows], "o-", label="eRank Visual H (Pre-Proj)", lw=1.8)
        ax.plot(vs, [r.get(z_key, 0) for r in val_rows], "s-", label="eRank Visual Z (Latent)", lw=1.8)
    ax.set_title("Visual Representation Effective Rank (out of 256)")
    ax.set_xlabel("Step")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("PiPER-DINO-JEPA v5 (45.0M Transformer-JEPA) — Stage 1 Formal Training Diagnostics", fontsize=13, fontweight="bold")
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[plot] Saved {out_png}")


def plot_eval_summary(report_json: Path, out_png: Path):
    if not report_json.exists():
        return
    data = json.loads(report_json.read_text(encoding="utf-8"))
    suites = data.get("suites", [])
    if not suites:
        return

    names = [s["suite"] for s in suites]
    sr = [s["success_rate"] * 100 for s in suites]
    sr_flip = [s["flip_success_rate"] * 100 for s in suites]
    sr_dir = [s["direct_success_rate"] * 100 for s in suites]

    x = np.arange(len(names))
    w = 0.25
    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=130)
    b1 = ax.bar(x - w, sr, w, label="Overall SR (%)", color="#2b6cb0")
    b2 = ax.bar(x, sr_flip, w, label="-Z UP (180° Flip) SR (%)", color="#dd6b20")
    b3 = ax.bar(x + w, sr_dir, w, label="+Z UP (Direct) SR (%)", color="#2f855a")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=12, ha="right")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Closed-Loop Success Rate (%)")
    ax.set_title("PiPER-DINO-JEPA v5 Robustness Benchmark (Isaac Sim 4.5 RTX PBR + 240Hz PhysX)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[plot] Saved {out_png}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-log", type=str, default=str(CHECKPOINT_DIR.parent / "checkpoints_v5" / "train_stage1_log.jsonl"))
    parser.add_argument("--stage1-out", type=str, default=str(EVAL_DIR / "stage1_v5_training_curves.png"))
    parser.add_argument("--report", type=str, default=str(EVAL_DIR / "robustness_report_v5.json"))
    parser.add_argument("--eval-out", type=str, default=str(EVAL_DIR / "robustness_benchmark_v5.png"))
    args = parser.parse_args()
    plot_stage1(Path(args.stage1_log), Path(args.stage1_out))
    plot_eval_summary(Path(args.report), Path(args.eval_out))
