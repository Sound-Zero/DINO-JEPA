"""Publication-grade plotting utilities for AdroitPen-DINO-JEPA (24-DoF Shadow Hand Pen Spinning).

Generates:
1. `stage1_training_curves.png` (2x3 diagnostic dashboard):
   - Total & JEPA World-Model Loss (Fine / Multi-Horizon / Macro, Train vs Val)
   - Flow-Matching 24-DoF Action-Chunking Loss (Train vs Val + Best marker)
   - Representation Effective Rank (eRankH, eRankZ, eRankVis out of D=256)
   - Pen 3D Pose & Orientation Grounding (penPos_mm, penOrien_deg, tgtOrien_deg)
   - Pure-Visual In-Hand Accuracy, Visual Fail Accuracy / AUC, & Critic Value MAE (visV_mae)
   - Macro Latent Cosine Similarity (cosM) & SIGReg / SADL Anti-Collapse Regularizers
2. `stage1_benchmark.png` (1x3 publication benchmark chart):
   - Success Rates: DAPG-20 SR (>=20 aligned steps), Strict-25 SR, Any-Step SR + MPC Net Gain dSR
   - D4RL Normalized Score (0 = Random 96.26, 100 = Expert 3076.83) across Clean / DR=1.0 / 50-Seed / L3 OOD
   - Stability & Precision: Drop Rate (%) and Mean Aligned Steps (with DAPG-20 threshold)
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
    """Load Stage-1 train and val history from `stage1_history.json` or `.jsonl`."""
    path = Path(path)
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
    """Extract (steps, values) using the first matching finite key present per row."""
    xs: List[int] = []
    ys: List[float] = []
    for r in rows:
        if "step" not in r:
            continue
        val = None
        for k in keys:
            if k in r and r[k] is not None:
                try:
                    v = float(r[k])
                except (TypeError, ValueError):
                    continue
                if np.isfinite(v) and (min_valid is None or v >= min_valid):
                    val = v * scale
                    break
        if val is not None:
            xs.append(int(r["step"]))
            ys.append(val)
    return xs, ys


def plot_stage1(history_path: Path, out_png: Path) -> Optional[Path]:
    """Plot 2x3 Stage-1 training & validation diagnostic curves for AdroitHandPen-v1."""
    train_rows, val_rows = _load_stage1_rows(Path(history_path))
    if not train_rows and not val_rows:
        print(f"[plot] No Stage-1 history found at {history_path}")
        return None

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2), dpi=150)
    fig.patch.set_facecolor("white")

    # 1. Total & JEPA Dynamics Loss
    ax = axes[0, 0]
    for keys, label, style, col in [
        (["loss", "total"], "Total Loss", "-", "#1a202c"),
        (["jepa", "jepa_total"], "JEPA Combined", "-", "#3182ce"),
        (["jepa_fine"], "JEPA Fine", "--", "#63b3ed"),
        (["jepa_macro"], "JEPA Macro", "-", "#dd6b20"),
    ]:
        xs, ys = _extract_series(train_rows, keys, min_valid=0.0)
        if xs:
            ax.plot(xs, ys, style, label=label, lw=1.6, color=col)
    xs, ys = _extract_series(val_rows, ["val_jepa", "val_jepa_macro", "jepa"], min_valid=0.0)
    if xs:
        ax.plot(xs, ys, "o--", label="Val JEPA", lw=1.6, ms=4.5, color="#c53030")
    ax.set_title("Total & JEPA World-Model Loss", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8, framealpha=0.9)

    # 2. Flow-Matching 24-DoF Policy Loss
    ax = axes[0, 1]
    xs_tr, ys_tr = _extract_series(train_rows, ["fm"], min_valid=0.0)
    if xs_tr:
        ax.plot(xs_tr, ys_tr, label="Train Flow-Matching", lw=1.7, color="#2f855a")
    xs_va, ys_va = _extract_series(val_rows, ["val_fm", "fm"], min_valid=0.0)
    if xs_va:
        ax.plot(xs_va, ys_va, "o--", label="Val Flow-Matching", lw=1.7, ms=4.8, color="#d95f02")
        best_i = int(np.argmin(ys_va))
        ax.scatter([xs_va[best_i]], [ys_va[best_i]], s=65, color="#c53030", zorder=5)
        ax.annotate(
            f"Best: {ys_va[best_i]:.4f} @{xs_va[best_i]}",
            xy=(xs_va[best_i], ys_va[best_i]),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=8,
            color="#9b2c2c",
            fontweight="bold",
        )
    ax.set_title("Flow-Matching 24-DoF Action-Chunking Loss", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Training Step")
    ax.set_ylabel("MSE Velocity Loss")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=8, framealpha=0.9)

    # 3. Effective Rank (eRankH, eRankZ, eRankVis)
    ax = axes[0, 2]
    plotted_rank = False
    for tr_keys, va_keys, label, col, mk in [
        (["eRankH", "erank_H"], ["val_eRankH", "val_erank_H", "eRankH"], "eRankH (Pre-Proj)", "#2b6cb0", "o"),
        (["eRankZ", "erank_Z"], ["val_eRankZ", "val_erank_Z", "eRankZ"], "eRankZ (Latent Z)", "#dd6b20", "s"),
        (["eRankVis", "erank_vis"], ["val_eRankVis", "val_erank_vis", "eRankVis"], "eRankVis (Spatial Patches)", "#2f855a", "^"),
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

    # 4. Pen 3D Localization (mm) & Pen/Target Orientation Error (deg)
    ax = axes[1, 0]
    ax_r = ax.twinx()
    plotted_pos = False
    plotted_deg = False

    xs_pt, ys_pt = _extract_series(train_rows, ["penPos_mm", "pen_pos_mm"], min_valid=0.0)
    xs_pv, ys_pv = _extract_series(val_rows, ["val_penPos_mm", "val_pen_pos_mm", "penPos_mm"], min_valid=0.0)
    if xs_pt:
        ax.plot(xs_pt, ys_pt, "-", lw=1.4, alpha=0.6, color="#2b6cb0", label="Train Pen Pos (mm)")
        plotted_pos = True
    if xs_pv:
        ax.plot(xs_pv, ys_pv, "o--", lw=1.7, ms=4.2, color="#1a365d", label="Val Pen Pos (mm)")
        plotted_pos = True

    for tr_k, va_k, lbl, col in [
        (["penOrien_deg", "pen_orien_deg"], ["val_penOrien_deg", "val_pen_orien_deg", "penOrien_deg"], "Pen Orien (deg)", "#dd6b20"),
        (["tgtOrien_deg", "tgt_orien_deg", "target_orien_deg"], ["val_tgtOrien_deg", "val_tgt_orien_deg", "tgtOrien_deg"], "Target Orien (deg)", "#805ad5"),
    ]:
        xs_ot, ys_ot = _extract_series(train_rows, tr_k, min_valid=0.0)
        xs_ov, ys_ov = _extract_series(val_rows, va_k, min_valid=0.0)
        if xs_ot:
            ax_r.plot(xs_ot, ys_ot, "-", lw=1.3, alpha=0.55, color=col, label=f"Train {lbl}")
            plotted_deg = True
        if xs_ov:
            ax_r.plot(xs_ov, ys_ov, "s--", lw=1.7, ms=4.0, color=col, label=f"Val {lbl}")
            plotted_deg = True

    if not plotted_pos and not plotted_deg:
        xs_s, ys_s = _extract_series(train_rows, ["spatial", "aux"], min_valid=0.0)
        xs_sv, ys_sv = _extract_series(val_rows, ["val_spatial", "val_aux"], min_valid=0.0)
        if xs_s:
            ax.plot(xs_s, ys_s, "-", lw=1.5, color="#2b6cb0", label="Train Aux/Spatial Loss")
        if xs_sv:
            ax.plot(xs_sv, ys_sv, "o--", lw=1.5, color="#dd6b20", label="Val Aux/Spatial Loss")
        ax.set_ylabel("Aux / Spatial Loss")
        ax_r.set_yticks([])
    else:
        ax.set_ylabel("Pen 3D Position Error (mm)", color="#2b6cb0")
        ax_r.set_ylabel("Orientation Angular Error (deg)", color="#9c4221")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    if h1 or h2:
        ax.legend(h1 + h2, l1 + l2, fontsize=7.2, loc="upper right", framealpha=0.9)
    ax.set_title("Pure-Visual Pen 3D Pose & Orientation Grounding", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Training Step")
    ax.grid(alpha=0.28)

    # 5. Pure-Visual Critics: In-Hand Acc, Visual Fail Acc, & Critic Value MAE
    ax = axes[1, 1]
    ax_v = ax.twinx()
    for rows_src, keys, lbl, style, col in [
        (train_rows, ["inHand_acc", "in_hand_acc"], "Train In-Hand Acc (%)", "-", "#63b3ed"),
        (val_rows, ["val_inHand_acc", "val_in_hand_acc", "inHand_acc"], "Val In-Hand Acc (%)", "o--", "#2b6cb0"),
        (train_rows, ["visFail_acc", "vis_fail_acc"], "Train Vis-Fail Acc (%)", "-", "#68d391"),
        (val_rows, ["val_visFail_acc", "val_vis_fail_acc", "visFail_acc"], "Val Vis-Fail Acc (%)", "s--", "#2f855a"),
        (val_rows, ["val_imag_fail_auc", "imag_fail_auc"], "Val Imag Fail AUC (%)", "^:", "#805ad5"),
    ]:
        xs, ys = _extract_series(rows_src, keys, scale=100.0, min_valid=0.0)
        if xs:
            ax.plot(xs, ys, style, lw=1.5, ms=4.2, color=col, label=lbl)
    ax.set_ylim(40, 103)
    ax.set_ylabel("Accuracy / AUC (%)", color="#2b6cb0")

    xs_mt, ys_mt = _extract_series(train_rows, ["visV_mae", "vis_v_mae"], min_valid=0.0)
    xs_mv, ys_mv = _extract_series(val_rows, ["val_visV_mae", "val_vis_v_mae", "visV_mae"], min_valid=0.0)
    if xs_mt:
        ax_v.plot(xs_mt, ys_mt, "-", lw=1.3, alpha=0.6, color="#ed8936", label="Train visV MAE")
    if xs_mv:
        ax_v.plot(xs_mv, ys_mv, "D--", lw=1.6, ms=4.0, color="#c05621", label="Val visV MAE")
    ax_v.set_ylabel("Visual Value MAE", color="#c05621")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_v.get_legend_handles_labels()
    if h1 or h2:
        ax.legend(h1 + h2, l1 + l2, fontsize=7.0, loc="lower left", framealpha=0.9)
    ax.set_title("Pure-Visual Critic: In-Hand, Fail & Value Accuracy", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Training Step")
    ax.grid(alpha=0.28)

    # 6. Macro Latent CosSim + Anti-Collapse Regularizers
    ax = axes[1, 2]
    xs_c, ys_c = _extract_series(train_rows, ["cosM", "cos_macro"])
    if xs_c:
        ax.plot(xs_c, ys_c, "-", lw=1.6, color="#2b6cb0", label="Train Macro CosSim")
    xs_vc, ys_vc = _extract_series(val_rows, ["val_cosM", "val_cos_macro", "cosM"])
    if xs_vc:
        ax.plot(xs_vc, ys_vc, "o--", lw=1.6, ms=4.5, color="#1a365d", label="Val Macro CosSim")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Cosine Similarity", color="#2b6cb0")
    ax.set_xlabel("Training Step")
    ax.grid(alpha=0.28)

    ax2 = ax.twinx()
    xs_s, ys_s = _extract_series(train_rows, ["sigreg"], min_valid=0.0)
    xs_d, ys_d = _extract_series(train_rows, ["sadl"], min_valid=0.0)
    if xs_s:
        ax2.plot(xs_s, ys_s, "-", lw=1.3, alpha=0.8, color="#e53e3e", label="SIGReg")
    if xs_d:
        ax2.plot(xs_d, ys_d, "-", lw=1.3, alpha=0.8, color="#805ad5", label="SADL")
    ax2.set_ylabel("SIGReg / SADL", color="#9b2c2c")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    if h1 or h2:
        ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower right", framealpha=0.9)
    ax.set_title("Macro CosSim (cosM) & Anti-Collapse Guards", fontweight="bold", fontsize=10.5)

    fig.suptitle(
        "AdroitPen-DINO-JEPA (24-DoF Shadow Hand In-Hand Pen Spinning) — Stage 1 Training Diagnostics",
        fontsize=13.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[plot] Saved Stage-1 curves to {out_png}", flush=True)
    return out_png


def _pretty_suite_name(name: str) -> str:
    mapping = {
        "policy_only_clean": "Policy-Only\n(Clean)",
        "jepa_mpc_clean": "JEPA-MPC\n(Clean)",
        "policy_only_dr": "Policy-Only\n(DR=1.0)",
        "jepa_mpc_dr": "JEPA-MPC\n(DR=1.0)",
        "verify_50_policy": "50-Seed Pol\n(DR=1.0)",
        "verify_50_mpc": "50-Seed MPC\n(DR=1.0)",
        "ood_l3_policy": "L3 OOD Pol\n(5-Way)",
        "ood_l3_mpc": "L3 OOD MPC\n(5-Way)",
    }
    return mapping.get(name, name.replace("_", "\n"))


def _extract_stress_suites(stress_json: Path) -> List[Dict[str, Any]]:
    """Convert `stress_test_report.json` entries into standard suite rows for plotting."""
    if not stress_json.exists():
        return []
    st = json.loads(stress_json.read_text(encoding="utf-8"))
    extra: List[Dict[str, Any]] = []
    for key, sname in [
        ("verify_50_seed_dr10_policy", "verify_50_policy"),
        ("verify_50_seed_dr10_mpc", "verify_50_mpc"),
        ("hard_ood_l3_policy", "ood_l3_policy"),
        ("hard_ood_l3_mpc", "ood_l3_mpc"),
    ]:
        if key in st and isinstance(st[key], dict):
            d = st[key]
            extra.append(
                {
                    "suite": sname,
                    "dapg20_sr": float(d.get("dapg20_sr", d.get("sr", 0.0))),
                    "strict25_sr": float(d.get("strict25_sr", 0.0)),
                    "any_step_sr": float(d.get("any_step_sr", 0.0)),
                    "d4rl_normalized_score": float(d.get("d4rl_normalized_score", 0.0)),
                    "drop_rate": float(d.get("drop_rate", d.get("drop", 0.0))),
                    "mean_aligned_steps": float(d.get("mean_aligned_steps", 0.0)),
                }
            )
    return extra


def plot_eval_benchmark(
    report_json: Path,
    out_png: Path,
    stress_report_json: Optional[Path] = None,
) -> Optional[Path]:
    """Plot 3-panel publication benchmark chart: SR, D4RL Normalized Score, Drop Rate & Aligned Steps."""
    report_json = Path(report_json)
    suites: List[Dict[str, Any]] = []
    if report_json.exists():
        data = json.loads(report_json.read_text(encoding="utf-8"))
        suites = list(data.get("suites", []))

    # Optionally append 50-seed DR=1.0 & L3 OOD suites from stress_test_report.json
    stress_path = Path(stress_report_json) if stress_report_json else (report_json.parent / "stress_test_report.json")
    if stress_path.exists():
        suites.extend(_extract_stress_suites(stress_path))

    if not suites:
        print(f"[plot] No benchmark suites found at {report_json}")
        return None

    names = [_pretty_suite_name(s["suite"]) for s in suites]
    raw_names = [s["suite"] for s in suites]

    dapg20 = [float(s.get("dapg20_sr", s.get("success_rate", 0.0))) * 100.0 for s in suites]
    strict25 = [float(s.get("strict25_sr", 0.0)) * 100.0 for s in suites]
    any_sr = [float(s.get("any_step_sr", 0.0)) * 100.0 for s in suites]
    d4rl_sc = [float(s.get("d4rl_normalized_score", 0.0)) for s in suites]
    drop_pct = [float(s.get("drop_rate", 0.0)) * 100.0 for s in suites]
    aligned_steps = [float(s.get("mean_aligned_steps", 0.0)) for s in suites]

    n_bars = len(suites)
    x = np.arange(n_bars)
    fig_w = max(16.5, 2.0 * n_bars + 7.0)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(fig_w, 5.8), dpi=150)
    fig.patch.set_facecolor("white")

    # Panel 1: Success Rates (Any-Step, DAPG-20, Strict-25)
    w = 0.26
    b1 = ax1.bar(x - w, any_sr, w, label="Any-Step SR (>=1)", color="#90cdf4")
    b2 = ax1.bar(x, dapg20, w, label="DAPG-20 SR (>=20)", color="#2f855a")
    b3 = ax1.bar(x + w, strict25, w, label="Strict-25 SR (>=25)", color="#2b6cb0")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 1.2,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold" if bars is b2 else "normal",
            )

    sr_map = {rn: val for rn, val in zip(raw_names, dapg20)}
    gain_lines = []
    if "jepa_mpc_clean" in sr_map and "policy_only_clean" in sr_map:
        gain_lines.append(f"Clean dSR: {sr_map['jepa_mpc_clean'] - sr_map['policy_only_clean']:+.1f}%")
    if "jepa_mpc_dr" in sr_map and "policy_only_dr" in sr_map:
        gain_lines.append(f"DR dSR: {sr_map['jepa_mpc_dr'] - sr_map['policy_only_dr']:+.1f}%")
    if "ood_l3_mpc" in sr_map and "ood_l3_policy" in sr_map:
        gain_lines.append(f"L3 dSR: {sr_map['ood_l3_mpc'] - sr_map['ood_l3_policy']:+.1f}%")
    if gain_lines:
        ax1.text(
            0.02,
            0.97,
            " | ".join(gain_lines),
            transform=ax1.transAxes,
            va="top",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color="#1a365d",
            bbox=dict(boxstyle="round,pad=0.30", facecolor="#ebf8ff", edgecolor="#63b3ed", alpha=0.95),
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=8.0)
    ax1.set_ylim(0, 120)
    ax1.set_ylabel("Success Rate (%)", fontweight="bold")
    ax1.set_title("Closed-Loop Pen Spinning SR", fontweight="bold", fontsize=11)
    ax1.grid(axis="y", alpha=0.28)
    ax1.legend(loc="upper right", fontsize=7.6, framealpha=0.9)

    # Panel 2: D4RL Normalized Score
    bar_colors = ["#4c51bf" if ("mpc" in rn) else "#718096" for rn in raw_names]
    bd = ax2.bar(x, d4rl_sc, 0.52, color=bar_colors, edgecolor="#1a202c", linewidth=0.6)
    ax2.axhline(100.0, ls="--", lw=1.2, color="#2f855a", label="D4RL Expert (100)")
    ax2.axhline(0.0, ls=":", lw=1.0, color="#a0aec0", label="D4RL Random (0)")
    for bar in bd:
        h = bar.get_height()
        y_off = 2.0 if h >= 0 else -5.5
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + y_off,
            f"{h:.1f}",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=8.0,
            fontweight="bold",
        )
    ymax = max(max(d4rl_sc, default=100.0) * 1.20, 118.0)
    ymin = min(min(d4rl_sc, default=0.0) - 10.0, -5.0)
    ax2.set_ylim(ymin, ymax)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=8.0)
    ax2.set_ylabel("D4RL Normalized Score", fontweight="bold")
    ax2.set_title("D4RL Normalized Score (MPC=Indigo, Policy=Slate)", fontweight="bold", fontsize=10.5)
    ax2.grid(axis="y", alpha=0.28)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.9)

    # Panel 3: Mean Aligned Steps & Drop Rate (%)
    ba = ax3.bar(x, aligned_steps, 0.48, color="#38b2ac", alpha=0.9, label="Mean Aligned Steps")
    ax3.axhline(20.0, ls="--", lw=1.2, color="#2f855a", label="DAPG-20 Threshold (20)")
    for bar in ba:
        h = bar.get_height()
        ax3.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.8,
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#234e52",
            fontweight="bold",
        )
    ax3.set_ylim(0, max(max(aligned_steps, default=30.0) * 1.30, 35.0))
    ax3.set_xticks(x)
    ax3.set_xticklabels(names, fontsize=8.0)
    ax3.set_ylabel("Mean Aligned Steps (out of 100)", fontweight="bold", color="#234e52")
    ax3.grid(axis="y", alpha=0.28)

    ax3_r = ax3.twinx()
    ax3_r.plot(x, drop_pct, "D-", color="#e53e3e", lw=2.0, ms=6.0, label="Drop Rate (%)")
    for xi, dp in zip(x, drop_pct):
        ax3_r.text(
            xi,
            dp + 2.5,
            f"{dp:.0f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
            color="#c53030",
            fontweight="bold",
        )
    ax3_r.set_ylim(0, max(105.0, max(drop_pct, default=20.0) * 1.25))
    ax3_r.set_ylabel("Pen Drop Rate (%)", fontweight="bold", color="#c53030")

    h1, l1 = ax3.get_legend_handles_labels()
    h2, l2 = ax3_r.get_legend_handles_labels()
    ax3.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.6, framealpha=0.9)
    ax3.set_title("In-Hand Stability (Aligned Steps & Drop Rate)", fontweight="bold", fontsize=10.5)

    fig.suptitle(
        "AdroitPen-DINO-JEPA — 24-DoF Shadow Hand In-Hand Pen Spinning Benchmark (Unseen Seeds)",
        fontsize=13.0,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[plot] Saved benchmark chart to {out_png}", flush=True)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot AdroitPen-DINO-JEPA training & evaluation charts.")
    parser.add_argument("--stage1-history", type=str, default=str(CHECKPOINT_DIR / "stage1_history.json"))
    parser.add_argument("--stage1-out", type=str, default=str(EVAL_DIR / "stage1_training_curves.png"))
    parser.add_argument("--eval-report", type=str, default=str(EVAL_DIR / "stage1_eval_report.json"))
    parser.add_argument("--stress-report", type=str, default=str(EVAL_DIR / "stress_test_report.json"))
    parser.add_argument("--eval-out", type=str, default=str(EVAL_DIR / "stage1_benchmark.png"))
    args = parser.parse_args()

    plot_stage1(Path(args.stage1_history), Path(args.stage1_out))
    plot_eval_benchmark(
        Path(args.eval_report),
        Path(args.eval_out),
        stress_report_json=Path(args.stress_report) if args.stress_report else None,
    )


if __name__ == "__main__":
    main()
