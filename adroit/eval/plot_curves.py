"""Publication-grade plotting utilities for Adroit-DINO-JEPA v5 (30-DoF Shadow Hand).

Generates:
1. Stage 1 Training Curves (`stage1_training_curves.png`):
   - Total & JEPA Dynamics Loss (Fine + Macro)
   - Flow-Matching Action-Chunking Loss (Train vs Val)
   - Representation Effective Rank (eRankH, eRankZ, eRankVis)
   - 3D Spatial Grounding Error (Ball/Target World & Relative mm Error)
   - Grasp Classification Accuracy (%) & Imagined Failure ROC-AUC (%)
   - Macro Latent Cosine Similarity & SIGReg/SADL Anti-Collapse Guards
2. 4-Suite Dexterous Evaluation & Stage-2 RL Benchmark (`benchmark_comparison.png`):
   - Stage-Level Funnel (Reach -> Grasp/Lift -> Transport -> Relocate SR) + MPC Net Gain dSR
   - Spatial Precision (Final & Min Ball-to-Target Dist cm) + Drop Rate (%)
3. Stage 2 Closed-Loop Online RL Progress (`stage2_rl_curves.png`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.config import CHECKPOINT_DIR, EVAL_DIR


def _load_stage1_rows(path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load Stage-1 train and val history from either `train_history.json` or `.jsonl`."""
    if not path.exists():
        return [], []
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return [], []
    if path.suffix.lower() == ".json":
        obj = json.loads(text)
        if isinstance(obj, dict):
            return list(obj.get("train", [])), list(obj.get("val", []))
        if isinstance(obj, list):
            tr = [r for r in obj if r.get("type") != "val"]
            va = [r for r in obj if r.get("type") == "val"]
            return tr, va
        return [], []

    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("type") == "val":
            val_rows.append(row)
        else:
            train_rows.append(row)
    return train_rows, val_rows


def _extract_series(
    rows: Sequence[Dict[str, Any]],
    keys: Sequence[str],
    scale: float = 1.0,
    min_valid: Optional[float] = None,
) -> Tuple[List[int], List[float]]:
    """Extract (steps, values) using the first matching key present per row."""
    xs: List[int] = []
    ys: List[float] = []
    for r in rows:
        val = None
        for k in keys:
            if k in r and r[k] is not None:
                v = float(r[k])
                if np.isfinite(v) and (min_valid is None or v >= min_valid):
                    val = v * scale
                    break
        if val is not None and "step" in r:
            xs.append(int(r["step"]))
            ys.append(val)
    return xs, ys


def plot_stage1(history_path: Path, out_png: Path) -> Optional[Path]:
    """Plot 2x3 Stage-1 training & validation diagnostic curves."""
    train_rows, val_rows = _load_stage1_rows(Path(history_path))
    if not train_rows and not val_rows:
        print(f"[plot] No Stage-1 history found at {history_path}")
        return None

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.0), dpi=150)
    fig.patch.set_facecolor("white")

    # 1. Total & JEPA Dynamics Loss
    ax = axes[0, 0]
    for keys, label, style, col in [
        (["total"], "Total Loss", "-", "#2d3748"),
        (["jepa_fine"], "JEPA Fine (dt=1)", "-", "#3182ce"),
        (["jepa_macro"], "JEPA Macro (dT=16)", "-", "#dd6b20"),
    ]:
        xs, ys = _extract_series(train_rows, keys)
        if xs:
            ax.plot(xs, ys, style, label=label, lw=1.6, color=col)
    xs, ys = _extract_series(val_rows, ["val_jepa_macro", "jepa_macro"])
    if xs:
        ax.plot(xs, ys, "o--", label="Val JEPA Macro", lw=1.6, ms=4.5, color="#c53030")
    ax.set_title("Total & JEPA World-Model Loss", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8, framealpha=0.9)

    # 2. Flow-Matching Policy Loss
    ax = axes[0, 1]
    xs_tr, ys_tr = _extract_series(train_rows, ["fm"])
    if xs_tr:
        ax.plot(xs_tr, ys_tr, label="Train Flow-Matching", lw=1.7, color="#2f855a")
    xs_va, ys_va = _extract_series(val_rows, ["val_fm", "fm"])
    if xs_va:
        ax.plot(xs_va, ys_va, "o--", label="Val Flow-Matching", lw=1.7, ms=4.8, color="#d95f02")
        best_i = int(np.argmin(ys_va))
        ax.scatter([xs_va[best_i]], [ys_va[best_i]], s=60, color="#c53030", zorder=5)
        ax.annotate(
            f"Best: {ys_va[best_i]:.4f} @{xs_va[best_i]}",
            xy=(xs_va[best_i], ys_va[best_i]),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=8,
            color="#9b2c2c",
            fontweight="bold",
        )
    ax.set_title("Flow-Matching 30-DoF Action-Chunking Loss", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("MSE Velocity Loss")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8, framealpha=0.9)

    # 3. Effective Rank (eRankH, eRankZ, eRankVis)
    ax = axes[0, 2]
    plotted_rank = False
    for tr_keys, va_keys, label, col, mk in [
        (["erank_H", "eRankH"], ["val_erank_H", "val_eRankH", "erank_H"], "eRankH (Pre-Proj)", "#2b6cb0", "o"),
        (["erank_Z", "eRankZ"], ["val_erank_Z", "val_eRankZ", "erank_Z"], "eRankZ (Latent Z)", "#dd6b20", "s"),
        (
            ["erank_vis", "eRankVis", "erank_patch"],
            ["val_erank_vis", "val_eRankVis", "val_erank_patch", "erank_vis"],
            "eRankVis (Spatial Patches)",
            "#2f855a",
            "^",
        ),
    ]:
        xs_t, ys_t = _extract_series(train_rows, tr_keys, min_valid=0.01)
        if xs_t:
            ax.plot(xs_t, ys_t, "-", lw=1.3, alpha=0.55, color=col)
        xs_v, ys_v = _extract_series(val_rows, va_keys, min_valid=0.01)
        if xs_v:
            ax.plot(xs_v, ys_v, f"{mk}-", label=label, lw=1.8, ms=4.5, color=col)
            plotted_rank = True
        elif xs_t:
            ax.plot(xs_t, ys_t, "-", label=label, lw=1.6, color=col)
            plotted_rank = True
    ax.axhline(25.0, ls=":", lw=1.0, color="#718096", label="Collapse Safe Floor (25)")
    if not plotted_rank:
        ax.text(0.5, 0.5, "No eRank data yet", ha="center", va="center", transform=ax.transAxes, color="#718096")
    ax.set_title("Representation Effective Rank (out of D=256)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Effective Rank")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=7.8, framealpha=0.9)

    # 4. 3D Spatial Grounding Error (Ball & Target mm)
    ax = axes[1, 0]
    plotted_mm = False
    for tr_keys, va_keys, label, col in [
        (
            ["ball_world_mm", "spatial_world_mm", "world_mm", "ball_mm"],
            ["val_ball_world_mm", "val_spatial_world_mm", "val_world_mm", "val_ball_mm"],
            "Ball World Err (mm)",
            "#2b6cb0",
        ),
        (
            ["target_world_mm", "goal_world_mm"],
            ["val_target_world_mm", "val_goal_world_mm"],
            "Target World Err (mm)",
            "#805ad5",
        ),
        (
            ["ball_rel_mm", "spatial_rel_mm", "rel_mm"],
            ["val_ball_rel_mm", "val_spatial_rel_mm", "val_rel_mm"],
            "Relative Spatial Err (mm)",
            "#dd6b20",
        ),
    ]:
        xs_t, ys_t = _extract_series(train_rows, tr_keys, min_valid=0.0)
        xs_v, ys_v = _extract_series(val_rows, va_keys, min_valid=0.0)
        if xs_t:
            ax.plot(xs_t, ys_t, "-", lw=1.4, alpha=0.65, color=col, label=f"Train {label}")
            plotted_mm = True
        if xs_v:
            ax.plot(xs_v, ys_v, "o--", lw=1.7, ms=4.2, color=col, label=f"Val {label}")
            plotted_mm = True
    if not plotted_mm:
        xs_t, ys_t = _extract_series(train_rows, ["spatial", "aux"])
        xs_v, ys_v = _extract_series(val_rows, ["val_spatial", "val_aux"])
        if xs_t:
            ax.plot(xs_t, ys_t, "-", lw=1.5, color="#2b6cb0", label="Train Spatial/Aux Loss")
        if xs_v:
            ax.plot(xs_v, ys_v, "o--", lw=1.5, color="#dd6b20", label="Val Spatial/Aux Loss")
        ax.set_ylabel("Spatial / Aux Loss")
    else:
        ax.set_ylabel("3D Localization Error (mm)")
    ax.set_title("3D Visual Spatial Grounding (Ball & Target)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Training Step")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=7.5, framealpha=0.9)

    # 5. Grasp Classification Accuracy & Imagined Fail AUC
    ax = axes[1, 1]
    xs_t, ys_t = _extract_series(train_rows, ["grasp_acc", "grasped_acc"], scale=100.0, min_valid=0.0)
    if xs_t:
        ax.plot(xs_t, ys_t, "-", lw=1.6, color="#2b6cb0", label="Train Grasp Acc (%)")
    xs_v, ys_v = _extract_series(val_rows, ["val_grasp_acc", "val_grasped_acc"], scale=100.0, min_valid=0.0)
    if xs_v:
        ax.plot(xs_v, ys_v, "o--", lw=1.7, ms=4.5, color="#dd6b20", label="Val Grasp Acc (%)")
    xs_a, ys_a = _extract_series(val_rows, ["val_imag_fail_auc", "imag_fail_auc"], scale=100.0, min_valid=0.01)
    if xs_a:
        ax.plot(xs_a, ys_a, "s--", lw=1.6, ms=4.5, color="#2f855a", label="Val Imagined Fail AUC (%)")
    ax.set_title("Grasp Detection Acc & Imagined Fail AUC", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(40, 103)
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8, framealpha=0.9)

    # 6. Macro Latent CosSim + Anti-Collapse Regularizers
    ax = axes[1, 2]
    xs_c, ys_c = _extract_series(train_rows, ["cos_macro"])
    if xs_c:
        ax.plot(xs_c, ys_c, "-", lw=1.6, color="#2b6cb0", label="Train Macro CosSim")
    xs_vc, ys_vc = _extract_series(val_rows, ["val_cos_macro"])
    if xs_vc:
        ax.plot(xs_vc, ys_vc, "o--", lw=1.6, ms=4.5, color="#1a365d", label="Val Macro CosSim")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Cosine Similarity", color="#2b6cb0")
    ax.set_xlabel("Training Step")
    ax.grid(alpha=0.28)

    ax2 = ax.twinx()
    xs_s, ys_s = _extract_series(train_rows, ["sigreg"])
    xs_d, ys_d = _extract_series(train_rows, ["sadl"])
    if xs_s:
        ax2.plot(xs_s, ys_s, "-", lw=1.3, alpha=0.8, color="#e53e3e", label="SIGReg")
    if xs_d:
        ax2.plot(xs_d, ys_d, "-", lw=1.3, alpha=0.8, color="#805ad5", label="SADL")
    ax2.set_ylabel("SIGReg / SADL", color="#9b2c2c")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower right", framealpha=0.9)
    ax.set_title("Macro CosSim & Anti-Collapse Regularizers", fontweight="bold", fontsize=10.5)

    fig.suptitle(
        "Adroit-DINO-JEPA v5 (30-DoF Shadow Hand Relocate) — Stage 1 Training Diagnostics",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[plot] Saved Stage-1 curves to {out_png}")
    return out_png


def _pretty_suite_name(name: str) -> str:
    mapping = {
        "policy_only_clean": "Policy-Only\n(Clean)",
        "jepa_mpc_clean": "JEPA-MPC\n(Clean)",
        "policy_only_dr": "Policy-Only\n(Visual DR)",
        "jepa_mpc_dr": "JEPA-MPC\n(Visual DR)",
        "stage2_policy_only_clean": "Stage2 Policy\n(Clean)",
        "stage2_jepa_mpc_clean": "Stage2 RL+MPC\n(Clean)",
        "stage2_policy_only_dr": "Stage2 Policy\n(Visual DR)",
        "stage2_jepa_mpc_dr": "Stage2 RL+MPC\n(Visual DR)",
    }
    return mapping.get(name, name.replace("_", "\n"))


def plot_eval_benchmark(
    report_json: Path,
    out_png: Path,
    stage2_report_json: Optional[Path] = None,
) -> Optional[Path]:
    """Plot 4-suite (or 4+Stage2) Policy-Only vs JEPA-MPC vs Stage-2 RL dexterous benchmark."""
    report_json = Path(report_json)
    if not report_json.exists():
        print(f"[plot] Evaluation report not found at {report_json}")
        return None

    data = json.loads(report_json.read_text(encoding="utf-8"))
    suites: List[Dict[str, Any]] = list(data.get("suites", []))
    if stage2_report_json is not None and Path(stage2_report_json).exists():
        s2 = json.loads(Path(stage2_report_json).read_text(encoding="utf-8"))
        for item in s2.get("suites", []):
            tagged = dict(item)
            if not tagged.get("suite", "").startswith("stage2_"):
                tagged["suite"] = f"stage2_{tagged.get('suite', 'eval')}"
            suites.append(tagged)

    if not suites:
        print(f"[plot] No suites found in {report_json}")
        return None

    names = [_pretty_suite_name(s["suite"]) for s in suites]
    raw_names = [s["suite"] for s in suites]
    reach = [float(s.get("reach_rate", 0.0)) * 100.0 for s in suites]
    lift = [float(s.get("lift_rate", s.get("grasp_lift_rate", 0.0))) * 100.0 for s in suites]
    transport = [float(s.get("transport_rate", 0.0)) * 100.0 for s in suites]
    sr = [float(s.get("success_rate", 0.0)) * 100.0 for s in suites]

    final_cm = [float(s.get("mean_final_dist_cm", 0.0)) for s in suites]
    min_cm = [float(s.get("mean_min_dist_cm", 0.0)) for s in suites]
    drop_pct = [float(s.get("drop_rate", 0.0)) * 100.0 for s in suites]

    x = np.arange(len(suites))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=150)
    fig.patch.set_facecolor("white")

    # Left panel: Stage-level funnel + End-to-End SR
    w = 0.20
    b1 = ax1.bar(x - 1.5 * w, reach, w, label="Reach (<8cm)", color="#90cdf4")
    b2 = ax1.bar(x - 0.5 * w, lift, w, label="Grasp/Lift (>6cm)", color="#4299e1")
    b3 = ax1.bar(x + 0.5 * w, transport, w, label="Transport (<15cm)", color="#dd6b20")
    b4 = ax1.bar(x + 1.5 * w, sr, w, label="Relocate SR (<10cm hold)", color="#2f855a")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.2,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold" if bars is b4 else "normal",
            )

    # Annotate MPC Net Gain dSR
    sr_map = {rn: val for rn, val in zip(raw_names, sr)}
    gain_lines = []
    if "jepa_mpc_clean" in sr_map and "policy_only_clean" in sr_map:
        d_clean = sr_map["jepa_mpc_clean"] - sr_map["policy_only_clean"]
        gain_lines.append(f"Clean MPC dSR: {d_clean:+.1f}%")
    if "jepa_mpc_dr" in sr_map and "policy_only_dr" in sr_map:
        d_dr = sr_map["jepa_mpc_dr"] - sr_map["policy_only_dr"]
        gain_lines.append(f"DR MPC dSR: {d_dr:+.1f}%")
    if gain_lines:
        ax1.text(
            0.02,
            0.97,
            " | ".join(gain_lines),
            transform=ax1.transAxes,
            va="top",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color="#1a365d",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ebf8ff", edgecolor="#63b3ed", alpha=0.95),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.8)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Rate (%)", fontweight="bold")
    ax1.set_title("Stage-Level Dexterous Funnel & Closed-Loop SR", fontweight="bold", fontsize=11)
    ax1.grid(axis="y", alpha=0.28)
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.9)

    # Right panel: Spatial Precision (cm) + Drop Rate (%)
    w2 = 0.30
    d1 = ax2.bar(x - 0.5 * w2, final_cm, w2, label="Mean Final Ball->Target (cm)", color="#4c51bf")
    d2 = ax2.bar(x + 0.5 * w2, min_cm, w2, label="Mean Min Ball->Target (cm)", color="#38b2ac")
    ax2.axhline(10.0, ls="--", lw=1.2, color="#2f855a", label="Success Radius (10 cm)")
    for bars in (d1, d2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.4,
                f"{h:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    max_dist = max(max(final_cm, default=20.0), max(min_cm, default=15.0), 15.0)
    ax2.set_ylim(0, max_dist * 1.25)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.8)
    ax2.set_ylabel("Ball-to-Target Distance (cm)", fontweight="bold", color="#2c5282")
    ax2.grid(axis="y", alpha=0.28)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, drop_pct, "D-", color="#e53e3e", lw=2.0, ms=6.0, label="Drop Rate (%)")
    for xi, dp in zip(x, drop_pct):
        ax2_r.text(xi, dp + 2.5, f"{dp:.0f}%", ha="center", va="bottom", fontsize=7.8, color="#c53030", fontweight="bold")
    ax2_r.set_ylim(0, max(105.0, max(drop_pct, default=20.0) * 1.25))
    ax2_r.set_ylabel("Drop Rate (%)", fontweight="bold", color="#c53030")

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8, framealpha=0.9)
    ax2.set_title("Spatial Precision & Manipulation Stability", fontweight="bold", fontsize=11)

    fig.suptitle(
        "Adroit-DINO-JEPA v5 — 30-DoF Shadow Hand Closed-Loop Benchmark (Paired Unseen Seeds)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[plot] Saved benchmark chart to {out_png}")
    return out_png


def plot_stage2(history_json: Path, out_png: Path) -> Optional[Path]:
    """Plot Stage-2 closed-loop online RL round-by-round progression."""
    history_json = Path(history_json)
    if not history_json.exists():
        return None
    data = json.loads(history_json.read_text(encoding="utf-8"))
    rounds = data.get("rounds", [])
    if not rounds:
        return None

    r_ids = [int(r["round"]) for r in rounds]
    labels = [f"R{r['round']}\n(DR={r.get('visual_dr', 0.0):.1f})" for r in rounds]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=150)
    fig.patch.set_facecolor("white")

    ax1.plot(r_ids, [r.get("online_sr", 0.0) * 100 for r in rounds], "o-", lw=2.2, color="#2f855a", label="Relocate SR (%)")
    ax1.plot(r_ids, [r.get("lift_rate", 0.0) * 100 for r in rounds], "s--", lw=1.6, color="#3182ce", label="Grasp/Lift (%)")
    ax1.plot(r_ids, [r.get("transport_rate", 0.0) * 100 for r in rounds], "^--", lw=1.6, color="#dd6b20", label="Transport (%)")
    ax1.set_xticks(r_ids)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Rate (%)")
    ax1.set_title("Stage-2 Online Closed-Loop Success & Stage Funnel", fontweight="bold")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2.plot(r_ids, [r.get("mean_final_dist_cm", 0.0) for r in rounds], "o-", lw=2.0, color="#4c51bf", label="Final Ball->Target (cm)")
    ax2.plot(r_ids, [r.get("mean_min_dist_cm", 0.0) for r in rounds], "s--", lw=1.6, color="#38b2ac", label="Min Ball->Target (cm)")
    ax2.axhline(10.0, ls=":", lw=1.2, color="#2f855a", label="10 cm Success Radius")
    ax2.set_xticks(r_ids)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("Distance (cm)")
    ax2.set_title("Stage-2 Ball-to-Target Precision", fontweight="bold")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.suptitle("Adroit-DINO-JEPA v5 — Stage 2 Online RL & Failure-Contrastive Finetuning", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[plot] Saved Stage-2 RL curves to {out_png}")
    return out_png


def main():
    parser = argparse.ArgumentParser(description="Plot Adroit-DINO-JEPA training & evaluation charts.")
    parser.add_argument("--stage1-history", type=str, default=str(CHECKPOINT_DIR / "train_history.json"))
    parser.add_argument("--stage1-out", type=str, default=str(EVAL_DIR / "stage1_training_curves.png"))
    parser.add_argument("--eval-report", type=str, default=str(EVAL_DIR / "eval_report.json"))
    parser.add_argument("--stage2-eval-report", type=str, default="")
    parser.add_argument("--eval-out", type=str, default=str(EVAL_DIR / "benchmark_comparison.png"))
    parser.add_argument("--stage2-history", type=str, default=str(CHECKPOINT_DIR / "stage2_history.json"))
    parser.add_argument("--stage2-out", type=str, default=str(EVAL_DIR / "stage2_rl_curves.png"))
    args = parser.parse_args()

    plot_stage1(Path(args.stage1_history), Path(args.stage1_out))
    plot_eval_benchmark(
        Path(args.eval_report),
        Path(args.eval_out),
        stage2_report_json=Path(args.stage2_eval_report) if args.stage2_eval_report else None,
    )
    plot_stage2(Path(args.stage2_history), Path(args.stage2_out))


if __name__ == "__main__":
    main()
