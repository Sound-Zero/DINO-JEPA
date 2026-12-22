"""Publication-grade 6-panel training diagnostics & per-task eval plotting for DexJoCo DINO-JEPA v6.

Pure matplotlib (Agg backend, ZERO cv2):
1. `plot_training_curves(history_path, out_png, task=..., regime=...)`:
   6-panel (2x3) dashboard covering Stage 1 + Stage 2:
   - Panel 1: Flow-Matching Relative Action-Chunking Loss (Train vs Val + Best Val FM marker)
   - Panel 2: Multi-Horizon JEPA World-Model Loss (`jepa_fine`, `jepa_multi`, `macro`, Train vs Val)
   - Panel 3: Representation Effective Rank (`eRankH`, `eRankZ`, `eRankVis` out of D=256)
   - Panel 4: Pure-Visual Critic Calibration (`V_vis`, `dV_vis`, `Fail_vis` across Stage 1 -> Stage 2)
   - Panel 5: Action Sensitivity (`L_act_sens`, `IDM`) & View-Invariance (`L_inv` / `view_inv`)
   - Panel 6: Macro Latent Cosine Similarity (`CosM`) & Anti-Collapse Guards (`SIGReg` / `SADL` / `VICReg`)
2. `plot_task_eval(report_json, out_png)`:
   Per-task bar chart comparing DINO-JEPA v6 (`Policy-Only` & `JEPA-MPC`, 3-seed mean +/- sample std)
   side-by-side against Official DexJoCo Table 2 baselines (`ACT`, `DP-C`, `DP-T`, `GR00T-N1.5`,
   `Pi0.5`, `DECO`, `Coordi-pi`).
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
from configs.config import (
    CHECKPOINT_DIR,
    EVAL_DIR,
    OFFICIAL_TABLE2_RAND_FULL,
    OFFICIAL_TABLE2_RAND_OBJ,
    TASK_SPECS,
)


def _load_history(path: Path) -> Dict[str, Any]:
    """Load training history JSON or JSONL into unified `{train, val, stage2_train, stage2_val, meta}`."""
    path = Path(path)
    empty: Dict[str, Any] = {
        "train": [],
        "val": [],
        "stage2_train": [],
        "stage2_val": [],
        "stage1_end_step": None,
        "task": "",
        "regime": "",
    }
    if not path.exists():
        return empty
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return empty

    if path.suffix.lower() == ".json":
        obj = json.loads(text)
        if isinstance(obj, dict):
            return {
                "train": list(obj.get("train", [])),
                "val": list(obj.get("val", [])),
                "stage2_train": list(obj.get("stage2_train", [])),
                "stage2_val": list(obj.get("stage2_val", [])),
                "stage1_end_step": obj.get("stage1_end_step", None),
                "task": str(obj.get("task", "")),
                "regime": str(obj.get("regime", "")),
            }
        if isinstance(obj, list):
            tr = [r for r in obj if r.get("type") != "val" and r.get("stage", 1) == 1]
            va = [r for r in obj if r.get("type") == "val" and r.get("stage", 1) == 1]
            s2_tr = [r for r in obj if r.get("type") != "val" and r.get("stage", 1) == 2]
            s2_va = [r for r in obj if r.get("type") == "val" and r.get("stage", 1) == 2]
            return {**empty, "train": tr, "val": va, "stage2_train": s2_tr, "stage2_val": s2_va}
        return empty

    tr, va, s2_tr, s2_va = [], [], [], []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        stage = int(row.get("stage", 1))
        is_val = row.get("type") == "val"
        if stage == 2:
            (s2_va if is_val else s2_tr).append(row)
        else:
            (va if is_val else tr).append(row)
    return {**empty, "train": tr, "val": va, "stage2_train": s2_tr, "stage2_val": s2_va}


def _extract_series(
    rows: Sequence[Dict[str, Any]],
    keys: Sequence[str],
    scale: float = 1.0,
    min_valid: Optional[float] = None,
    step_offset: int = 0,
) -> Tuple[List[int], List[float]]:
    """Extract `(steps, values)` using the first matching finite key per row."""
    xs: List[int] = []
    ys: List[float] = []
    for r in rows:
        raw_step = r.get("global_step", r.get("step", None))
        if raw_step is None:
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
            xs.append(int(raw_step) + int(step_offset))
            ys.append(val)
    return xs, ys


def _combine_stage_series(
    s1_rows: Sequence[Dict[str, Any]],
    s2_rows: Sequence[Dict[str, Any]],
    keys: Sequence[str],
    stage1_end_step: int,
    scale: float = 1.0,
    min_valid: Optional[float] = None,
) -> Tuple[List[int], List[float]]:
    """Concatenate Stage-1 and Stage-2 series along a unified global step axis."""
    xs1, ys1 = _extract_series(s1_rows, keys, scale=scale, min_valid=min_valid, step_offset=0)
    use_offset = 0
    if s2_rows:
        has_global = any("global_step" in r for r in s2_rows)
        first_s2 = int(s2_rows[0].get("step", 0))
        if not has_global and first_s2 <= stage1_end_step:
            use_offset = stage1_end_step
    xs2, ys2 = _extract_series(s2_rows, keys, scale=scale, min_valid=min_valid, step_offset=use_offset)
    return xs1 + xs2, ys1 + ys2


def plot_training_curves(
    history_path: Path,
    out_png: Path,
    task: Optional[str] = None,
    regime: Optional[str] = None,
) -> Optional[Path]:
    """Plot 6-panel (2x3) DINO-JEPA v6 training & validation diagnostics."""
    hist = _load_history(Path(history_path))
    tr = hist["train"]
    va = hist["val"]
    s2_tr = hist["stage2_train"]
    s2_va = hist["stage2_val"]

    if not (tr or va or s2_tr or s2_va):
        print(f"[plot] No training history found at {history_path}", flush=True)
        return None

    task_name = task or hist.get("task") or "DexJoCo"
    regime_name = regime or hist.get("regime") or ""
    paper_name = TASK_SPECS[task_name].paper_name if task_name in TASK_SPECS else task_name

    s1_end = hist.get("stage1_end_step")
    if s1_end is None:
        s1_steps = [int(r.get("step", 0)) for r in tr + va if "step" in r]
        s1_end = max(s1_steps) if s1_steps else 0
    s1_end = int(s1_end)

    fig, axes = plt.subplots(2, 3, figsize=(17.5, 9.6), dpi=150)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # Panel 1: Flow-Matching Action-Chunking Loss (FM)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    xs_tr, ys_tr = _extract_series(tr, ["fm", "loss_fm"], min_valid=0.0)
    if xs_tr:
        ax.plot(xs_tr, ys_tr, "-", lw=1.7, color="#2f855a", label="Train FM")
    xs_va, ys_va = _extract_series(va, ["val_fm", "val_loss_fm", "fm"], min_valid=0.0)
    if xs_va:
        ax.plot(xs_va, ys_va, "o--", lw=1.7, ms=4.5, color="#d95f02", label="Val FM")
        best_i = int(np.argmin(ys_va))
        ax.scatter([xs_va[best_i]], [ys_va[best_i]], s=65, color="#c53030", zorder=5)
        ax.annotate(
            f"Best: {ys_va[best_i]:.4f} @{xs_va[best_i]}",
            xy=(xs_va[best_i], ys_va[best_i]),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=8.0,
            color="#9b2c2c",
            fontweight="bold",
        )
    xs_mae, ys_mae = _extract_series(va, ["val_act_mae", "act_mae"], min_valid=0.0)
    if xs_mae:
        ax_r = ax.twinx()
        ax_r.plot(xs_mae, ys_mae, "s:", lw=1.3, ms=3.8, color="#2b6cb0", label="Val ODE Act MAE")
        ax_r.set_ylabel("ODE Action MAE", color="#2b6cb0", fontsize=9.0)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax_r.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7.8, framealpha=0.9)
    else:
        ax.legend(fontsize=8.0, framealpha=0.9)
    ax.set_title("1. Flow-Matching Policy Loss (FM)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Weighted Velocity MSE")
    ax.grid(alpha=0.28)

    # ------------------------------------------------------------------
    # Panel 2: Multi-Horizon JEPA World-Model Loss
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    for keys, label, style, col in [
        (["jepa", "jepa_total"], "Train JEPA Total", "-", "#1a365d"),
        (["jepa_fine"], "JEPA Fine (h=2)", "--", "#3182ce"),
        (["jepa_multi"], "JEPA Multi (h=8,16)", "-.", "#38a169"),
        (["macro", "jepa_macro"], "JEPA Macro (h=32)", "-", "#dd6b20"),
    ]:
        xs, ys = _extract_series(tr, keys, min_valid=0.0)
        if xs:
            ax.plot(xs, ys, style, lw=1.55, color=col, label=label)
    xs_vj, ys_vj = _extract_series(va, ["val_jepa", "val_jepa_macro", "val_macro"], min_valid=0.0)
    if xs_vj:
        ax.plot(xs_vj, ys_vj, "o--", lw=1.65, ms=4.5, color="#c53030", label="Val JEPA")
    ax.set_title("2. JEPA Multi-Horizon World-Model Loss", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Latent Prediction Loss")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=7.8, framealpha=0.9)

    # ------------------------------------------------------------------
    # Panel 3: Representation Effective Rank (eRankVis)
    # ------------------------------------------------------------------
    ax = axes[0, 2]
    plotted_rank = False
    for tr_keys, va_keys, label, col, mk in [
        (["eRankH", "erank_H", "erank_h"], ["val_eRankH", "val_erank_H", "eRankH"], "eRankH (Pre-Proj)", "#2b6cb0", "o"),
        (["eRankZ", "erank_Z", "erank_z"], ["val_eRankZ", "val_erank_Z", "eRankZ"], "eRankZ (Latent Z)", "#dd6b20", "s"),
        (["eRankVis", "erank_vis", "eRank_vis"], ["val_eRankVis", "val_erank_vis", "eRankVis"], "eRankVis (Vis Tokens)", "#2f855a", "^"),
    ]:
        xs_t, ys_t = _extract_series(tr, tr_keys, min_valid=0.01)
        if xs_t:
            ax.plot(xs_t, ys_t, "-", lw=1.25, alpha=0.55, color=col)
        xs_v, ys_v = _extract_series(va, va_keys, min_valid=0.01)
        if xs_v:
            ax.plot(xs_v, ys_v, f"{mk}-", lw=1.75, ms=4.5, color=col, label=label)
            plotted_rank = True
        elif xs_t:
            ax.plot(xs_t, ys_t, "-", lw=1.6, color=col, label=label)
            plotted_rank = True
    ax.axhline(25.0, ls=":", lw=1.1, color="#718096", label="Collapse-Safe Floor (25)")
    if not plotted_rank:
        ax.text(0.5, 0.5, "No eRank data yet", ha="center", va="center", transform=ax.transAxes, color="#718096")
    ax.set_title("3. Effective Rank (eRankVis / eRankZ / eRankH)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Effective Rank (D=256)")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=7.8, framealpha=0.9)

    # ------------------------------------------------------------------
    # Panel 4: Pure-Visual Critic (V_vis, dV_vis, Fail_vis) Stage 1 + 2
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    for keys, label, style, col in [
        (["v_prog", "loss_v", "v_vis_loss"], "V_vis Loss", "-", "#2b6cb0"),
        (["dv_delta", "loss_dv", "dv_vis_loss"], "ΔV_vis Loss", "-", "#38a169"),
        (["fail_aux", "loss_fail", "fail_vis_loss"], "Fail_vis Loss", "-", "#e53e3e"),
    ]:
        xs, ys = _combine_stage_series(tr, s2_tr, keys, s1_end, min_valid=0.0)
        if xs:
            ax.plot(xs, ys, style, lw=1.55, color=col, label=label)

    xs_vv, ys_vv = _combine_stage_series(
        va, s2_va, ["val_v_prog", "val_visV_mae", "val_v_mae", "val_loss_v"], s1_end, min_valid=0.0
    )
    if xs_vv:
        ax.plot(xs_vv, ys_vv, "o--", lw=1.5, ms=4.2, color="#1a365d", label="Val V_vis")
    xs_vf, ys_vf = _combine_stage_series(
        va, s2_va, ["val_fail_aux", "val_loss_fail", "val_fail_vis_loss"], s1_end, min_valid=0.0
    )
    if xs_vf:
        ax.plot(xs_vf, ys_vf, "s--", lw=1.5, ms=4.2, color="#9b2c2c", label="Val Fail_vis")

    if s2_tr and s1_end > 0:
        ax.axvline(s1_end, ls="--", lw=1.2, color="#4a5568", alpha=0.85)
        ax.text(
            s1_end,
            0.96,
            " Stage 2",
            transform=ax.get_xaxis_transform(),
            va="top",
            ha="left",
            fontsize=7.8,
            fontweight="bold",
            color="#2d3748",
        )
    ax.set_title("4. Pure-Visual Critics (V_vis, ΔV_vis & Fail_vis)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Global Step (Stage 1 + Stage 2)")
    ax.set_ylabel("Critic Loss / MAE")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=7.6, framealpha=0.9)

    # ------------------------------------------------------------------
    # Panel 5: L_act_sens & L_inv (+ IDM)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    for keys, label, style, col in [
        (["act_sens", "loss_act_sens", "l_act_sens"], "Train L_act_sens", "-", "#805ad5"),
        (["view_inv", "loss_inv", "l_inv"], "Train L_inv (Ego' Invar)", "-", "#319795"),
        (["idm", "loss_idm"], "Train IDM", ":", "#dd6b20"),
    ]:
        xs, ys = _extract_series(tr, keys, min_valid=0.0)
        if xs:
            ax.plot(xs, ys, style, lw=1.6, color=col, label=label)
    for keys, label, style, col in [
        (["val_act_sens", "val_loss_act_sens"], "Val L_act_sens", "o--", "#553c9a"),
        (["val_view_inv", "val_loss_inv"], "Val L_inv", "s--", "#234e52"),
    ]:
        xs, ys = _extract_series(va, keys, min_valid=0.0)
        if xs:
            ax.plot(xs, ys, style, lw=1.5, ms=4.2, color=col, label=label)
    ax.set_title("5. Action Sensitivity (L_act_sens) & View Invariance (L_inv)", fontweight="bold", fontsize=10.5)
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.28)
    ax.legend(fontsize=7.8, framealpha=0.9)

    # ------------------------------------------------------------------
    # Panel 6: Macro CosSim (CosM) & SIGReg / SADL Anti-Collapse
    # ------------------------------------------------------------------
    ax = axes[1, 2]
    xs_c, ys_c = _extract_series(tr, ["cosM", "cos_macro", "cos_h32"])
    if xs_c:
        ax.plot(xs_c, ys_c, "-", lw=1.65, color="#2b6cb0", label="Train CosM (Macro)")
    xs_vc, ys_vc = _extract_series(va, ["val_cosM", "val_cos_macro", "val_cos_h32", "cosM"])
    if xs_vc:
        ax.plot(xs_vc, ys_vc, "o--", lw=1.65, ms=4.5, color="#1a365d", label="Val CosM (Macro)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("Cosine Similarity", color="#2b6cb0")
    ax.set_xlabel("Optimizer Step")
    ax.grid(alpha=0.28)

    ax2 = ax.twinx()
    xs_s, ys_s = _extract_series(tr, ["sigreg", "loss_sigreg"], min_valid=0.0)
    xs_d, ys_d = _extract_series(tr, ["sadl", "loss_sadl"], min_valid=0.0)
    xs_v, ys_v = _extract_series(tr, ["vicreg", "vicreg_var", "loss_vicreg"], min_valid=0.0)
    if xs_s:
        ax2.plot(xs_s, ys_s, "-", lw=1.35, alpha=0.85, color="#e53e3e", label="SIGReg")
    if xs_d:
        ax2.plot(xs_d, ys_d, "-", lw=1.35, alpha=0.85, color="#805ad5", label="SADL")
    if xs_v:
        ax2.plot(xs_v, ys_v, ":", lw=1.25, alpha=0.75, color="#d69e2e", label="VICReg Var")
    ax2.set_ylabel("SIGReg / SADL / VICReg", color="#9b2c2c")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    if h1 or h2:
        ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower right", framealpha=0.9)
    ax.set_title("6. Macro CosSim (CosM) & SIGReg / SADL Guards", fontweight="bold", fontsize=10.5)

    reg_tag = f" [{regime_name}]" if regime_name else ""
    fig.suptitle(
        f"DexJoCo DINO-JEPA v6 Training Diagnostics — {paper_name}{reg_tag}",
        fontsize=13.2,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[plot] Saved 6-panel training curves to {out_png}", flush=True)
    return out_png


def plot_task_eval(report_json: Path, out_png: Path) -> Optional[Path]:
    """Plot per-task DexJoCo official 3x50 eval bars vs Official Table 2 baselines."""
    report_json = Path(report_json)
    if not report_json.exists():
        print(f"[plot] Eval report not found: {report_json}", flush=True)
        return None
    rep = json.loads(report_json.read_text(encoding="utf-8"))
    task = str(rep.get("task", ""))
    regime = str(rep.get("regime", "rand_full"))
    paper_name = TASK_SPECS[task].paper_name if task in TASK_SPECS else task

    table = OFFICIAL_TABLE2_RAND_FULL if regime == "rand_full" else OFFICIAL_TABLE2_RAND_OBJ
    baselines = dict(table.get(task, {}))

    labels: List[str] = []
    means: List[float] = []
    stds: List[float] = []
    colors: List[str] = []

    baseline_order = ["ACT", "DP-C", "DP-T", "GR00T-N1.5", "Pi0.5", "DECO", "Coordi-pi"]
    baseline_palette = {
        "ACT": "#a0aec0",
        "DP-C": "#718096",
        "DP-T": "#4a5568",
        "GR00T-N1.5": "#805ad5",
        "Pi0.5": "#3182ce",
        "DECO": "#dd6b20",
        "Coordi-pi": "#319795",
    }
    for name in baseline_order:
        if name in baselines:
            labels.append(name)
            means.append(float(baselines[name]))
            stds.append(0.0)
            colors.append(baseline_palette[name])

    modes = rep.get("modes", {})
    if "policy_only" in modes:
        m = modes["policy_only"]
        labels.append("DINO-JEPA v6\n(Policy)")
        means.append(float(m.get("mean_sr_pct", 0.0)))
        stds.append(float(m.get("std_sr_pct", 0.0)))
        colors.append("#38a169")
    if "jepa_mpc" in modes:
        m = modes["jepa_mpc"]
        labels.append("DINO-JEPA v6\n(JEPA-MPC)")
        means.append(float(m.get("mean_sr_pct", 0.0)))
        stds.append(float(m.get("std_sr_pct", 0.0)))
        colors.append("#1b7a43")

    if not labels:
        return None

    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(max(9.5, 1.15 * len(labels)), 5.4), dpi=150)
    fig.patch.set_facecolor("white")

    bars = ax.bar(
        x,
        means,
        width=0.62,
        yerr=[s if s > 0 else np.nan for s in stds],
        capsize=4,
        color=colors,
        edgecolor="#1a202c",
        linewidth=0.7,
    )
    for bar, mu, sd in zip(bars, means, stds):
        txt = f"{mu:.1f}±{sd:.1f}%" if sd > 0 else f"{mu:.1f}%"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            mu + sd + 1.6,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold" if "DINO-JEPA" in labels[bars.index(bar)] else "normal",
        )

    paired = rep.get("paired_comparison")
    if paired:
        dsr = float(paired.get("delta_sr_pct", 0.0))
        resc = int(paired.get("rescued_count", 0))
        regr = int(paired.get("regressed_count", 0))
        ax.text(
            0.02,
            0.96,
            f"Paired JEPA-MPC Gain: dSR={dsr:+.1f}% | Rescued={resc}, Regressed={regr}",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.8,
            fontweight="bold",
            color="#1a365d",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#ebf8ff", edgecolor="#63b3ed", alpha=0.95),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0, max(108.0, max(m + s for m, s in zip(means, stds)) + 14.0))
    ax.set_ylabel("Official Success Rate (%)", fontweight="bold")
    n_seeds = len(rep.get("seeds", []))
    eps_s = int(rep.get("episodes_per_seed", 50))
    ax.set_title(
        f"DexJoCo v1.1 ({regime}) — {paper_name} ({n_seeds}×{eps_s} eps) vs Official Table 2 Baselines",
        fontweight="bold",
        fontsize=11.0,
    )
    ax.grid(axis="y", alpha=0.28)
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"[plot] Saved task eval chart to {out_png}", flush=True)
    return out_png


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot DexJoCo DINO-JEPA v6 training curves and per-task eval charts.")
    parser.add_argument("--task", type=str, default="water_plant")
    parser.add_argument("--regime", type=str, default="rand_full", choices=["rand_full", "rand_obj"])
    parser.add_argument("--history", type=str, default="")
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--eval-report", type=str, default="")
    parser.add_argument("--eval-out", type=str, default="")
    args = parser.parse_args()

    hist_p = Path(args.history) if args.history else (CHECKPOINT_DIR / args.regime / args.task / "history.json")
    out_p = Path(args.out) if args.out else (EVAL_DIR / args.regime / f"{args.task}_training_curves.png")
    if hist_p.exists():
        plot_training_curves(hist_p, out_p, task=args.task, regime=args.regime)
    else:
        print(f"[plot] History not found at {hist_p}", flush=True)

    eval_p = Path(args.eval_report) if args.eval_report else (EVAL_DIR / args.regime / f"{args.task}_eval_report.json")
    if eval_p.exists():
        eval_out_p = Path(args.eval_out) if args.eval_out else (EVAL_DIR / args.regime / f"{args.task}_eval_chart.png")
        plot_task_eval(eval_p, eval_out_p)


if __name__ == "__main__":
    main()
