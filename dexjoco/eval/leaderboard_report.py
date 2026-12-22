"""Master DexJoCo v1.1 Leaderboard Aggregator, Comparison Chart & Markdown Summary Table.

Aggregates all evaluated `outputs/eval/{regime}/*_eval_report.json` (and optional `*_probe.json`)
side-by-side with verified Official Table 2 baselines (`arXiv:2605.16257`: Pi0.5, GR00T-N1.5,
DP-C, DP-T, ACT, plus Coordi-pi and DECO).

Outputs per regime (`rand_full`, `rand_obj`):
- `outputs/eval/{regime}/leaderboard_{regime}.md`
- `outputs/eval/{regime}/leaderboard_{regime}.png`
- `outputs/eval/{regime}/leaderboard_{regime}.json`
Plus master combined `outputs/eval/LEADERBOARD.md`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.config import (
    ALL_TASKS,
    BIMANUAL_TASKS,
    CANARY_TASKS,
    EVAL_DIR,
    OFFICIAL_TABLE2_RAND_FULL,
    OFFICIAL_TABLE2_RAND_OBJ,
    SINGLE_ARM_TASKS,
    TASK_SPECS,
)

BASELINE_ORDER: Tuple[str, ...] = ("DP-T", "DP-C", "ACT", "Pi0.5", "GR00T-N1.5", "DECO", "Coordi-pi")
BASELINE_COLORS: Dict[str, str] = {
    "ACT": "#a0aec0",
    "DP-C": "#718096",
    "DP-T": "#4a5568",
    "GR00T-N1.5": "#805ad5",
    "Pi0.5": "#3182ce",
    "DECO": "#dd6b20",
    "Coordi-pi": "#319795",
}
VERSION_MPC_COLORS: Dict[str, str] = {
    "v6.0": "#9ae6b4",
    "v6.1": "#48bb78",
    "v6.2": "#14532d",
}
_FALLBACK_VER_COLORS: Tuple[str, ...] = ("#9ae6b4", "#68d391", "#38a169", "#1b7a43", "#14532d")


def _official_table(regime: str) -> Dict[str, Dict[str, float]]:
    if regime == "rand_full":
        return OFFICIAL_TABLE2_RAND_FULL
    if regime == "rand_obj":
        return OFFICIAL_TABLE2_RAND_OBJ
    raise ValueError(f"Unknown regime {regime!r}")


_DEV_FILENAME_RE = re.compile(r"(dev\d*|smoke|debug|tmp|_s\d+|_seed\d+|ablat)", re.IGNORECASE)


def _normalize_version_tag(raw: str, filename: str = "") -> str:
    s = str(raw or "").strip().lower()
    if s in ("v1", "v6", "v6.0", "6.0"):
        return "v6.0"
    if s in ("v2", "v6.1", "6.1"):
        return "v6.1"
    if s in ("v3", "v6.2", "6.2"):
        return "v6.2"
    if s:
        return s
    fn = filename.lower()
    if "v6.2" in fn or "v6_2" in fn or "_v3" in fn or "-v3" in fn:
        return "v6.2"
    if "v6.1" in fn or "v6_1" in fn or "_v2" in fn or "-v2" in fn:
        return "v6.1"
    if "v6.0" in fn or "v6_0" in fn or "_v1" in fn or "-v1" in fn:
        return "v6.0"
    return "v6.0"


def _is_official_3x50_report(rep: Dict[str, Any], path: Path) -> bool:
    """Strictly verify official 3-seed x 50-episode (>=150 eps) protocol; never let dev20/shards pollute official table!"""
    if _DEV_FILENAME_RE.search(path.stem):
        return False
    seeds = rep.get("seeds") or []
    eps_per_seed = int(rep.get("episodes_per_seed", 0))
    if len(seeds) < 3 or eps_per_seed < 50:
        return False
    modes = rep.get("modes") or {}
    if not modes:
        return False
    # Verify at least one mode actually executed >= 150 total episodes across >= 3 seeds
    return any(
        int(md.get("total_episodes", 0)) >= 150 and len(md.get("per_seed") or []) >= 3
        for md in modes.values()
        if isinstance(md, dict)
    )


def _version_sort_key(ver: str) -> Tuple[int, str]:
    m = re.search(r"(\d+)\.(\d+)", ver)
    if m:
        return (int(m.group(1)) * 100 + int(m.group(2)), ver)
    return (0, ver)


def _load_task_reports(
    regime_dir: Path,
) -> Tuple[
    Dict[str, Dict[str, Any]],
    Dict[str, Dict[str, Dict[str, Any]]],
    List[Dict[str, Any]],
    Dict[str, Dict[str, Any]],
]:
    """Scan `regime_dir` and cleanly separate Official 3x50 reports (per-version & latest), Dev/Diagnostic runs, and Probes."""
    official_primary: Dict[str, Dict[str, Any]] = {}
    official_by_version: Dict[str, Dict[str, Dict[str, Any]]] = {}
    dev_runs: List[Dict[str, Any]] = []
    probes: Dict[str, Dict[str, Any]] = {}

    if not regime_dir.exists():
        return official_primary, official_by_version, dev_runs, probes

    # 1. Load sensitivity probes
    for task in ALL_TASKS:
        pp = regime_dir / f"{task}_probe.json"
        if pp.exists():
            try:
                probes[task] = json.loads(pp.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[leaderboard] Warning: failed to read {pp}: {exc}", flush=True)

    # 2. Scan all eval report JSONs (excluding leaderboard summaries & probes)
    for jp in sorted(regime_dir.glob("*.json")):
        stem_l = jp.stem.lower()
        if stem_l.startswith("leaderboard") or stem_l.endswith("_probe"):
            continue
        try:
            rep = json.loads(jp.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[leaderboard] Warning: failed to read {jp}: {exc}", flush=True)
            continue
        if not isinstance(rep, dict) or "modes" not in rep:
            continue
        task = str(rep.get("task", ""))
        if task not in TASK_SPECS:
            continue

        ver = _normalize_version_tag(str(rep.get("version_tag") or rep.get("model_tag") or ""), jp.name)
        rep_enriched = dict(rep)
        rep_enriched["_source_file"] = jp.name
        rep_enriched["_version_norm"] = ver

        if _is_official_3x50_report(rep, jp):
            # Prefer canonical `{task}_eval_report.json` or newest version for same (ver, task)
            prev = official_by_version.setdefault(ver, {}).get(task)
            if prev is None or jp.name == f"{task}_eval_report.json":
                official_by_version[ver][task] = rep_enriched
        else:
            dev_runs.append(
                {
                    "task": task,
                    "version": ver,
                    "file": jp.name,
                    "seeds": list(rep.get("seeds") or []),
                    "episodes_per_seed": int(rep.get("episodes_per_seed", 0)),
                    "report": rep_enriched,
                }
            )

    # Select latest official version per task for primary Table 2 display (e.g. v6.1 > v6.0)
    sorted_vers = sorted(official_by_version.keys(), key=_version_sort_key)
    for ver in sorted_vers:
        for task, rep in official_by_version[ver].items():
            official_primary[task] = rep

    return official_primary, official_by_version, dev_runs, probes


def _subset_means_with_counts(
    tasks: Sequence[str],
    table: Dict[str, Dict[str, float]],
    reports: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Optional[float]], Dict[str, int]]:
    """Compute per-method macro means AND exact task coverage counts `(k / len(tasks))`."""
    means: Dict[str, Optional[float]] = {}
    counts: Dict[str, int] = {}
    for b in BASELINE_ORDER:
        vals = [float(table[t][b]) for t in tasks if t in table and b in table[t]]
        means[b] = float(np.mean(vals)) if vals else None
        counts[b] = len(vals)

    pol_vals: List[float] = []
    mpc_vals: List[float] = []
    best_vals: List[float] = []
    for t in tasks:
        if t in reports:
            modes = reports[t].get("modes", {})
            p = modes.get("policy_only", {}).get("mean_sr_pct")
            m = modes.get("jepa_mpc", {}).get("mean_sr_pct")
            if p is not None:
                pol_vals.append(float(p))
            if m is not None:
                mpc_vals.append(float(m))
            cand = [v for v in (p, m) if v is not None]
            if cand:
                best_vals.append(float(max(cand)))
    means["Policy"] = float(np.mean(pol_vals)) if pol_vals else None
    counts["Policy"] = len(pol_vals)
    means["JEPA-MPC"] = float(np.mean(mpc_vals)) if mpc_vals else None
    counts["JEPA-MPC"] = len(mpc_vals)
    means["BestOurs"] = float(np.mean(best_vals)) if best_vals else None
    counts["BestOurs"] = len(best_vals)
    return means, counts


def _subset_means(
    tasks: Sequence[str],
    table: Dict[str, Dict[str, float]],
    reports: Dict[str, Dict[str, Any]],
) -> Dict[str, Optional[float]]:
    means, _ = _subset_means_with_counts(tasks, table, reports)
    return means


def _fmt_num(v: Optional[float], bold: bool = False) -> str:
    if v is None:
        return "—"
    s = f"{v:.1f}"
    return f"**{s}**" if bold else s


def _fmt_agg_num(v: Optional[float], count: int, total: int, bold: bool = False) -> str:
    """Format aggregate cell honestly: full `N/N` averages can bold; partial `k/N` cells are italicized & never bolded."""
    if v is None or count <= 0:
        return "—"
    if count < total:
        return f"*{v:.1f} ({count}/{total})*"
    s = f"{v:.1f}"
    return f"**{s}**" if bold else s


def _fmt_mean_std(mode_dict: Optional[Dict[str, Any]], bold: bool = False) -> str:
    if not mode_dict or "mean_sr_pct" not in mode_dict:
        return "—"
    mu = float(mode_dict["mean_sr_pct"])
    sd = float(mode_dict.get("std_sr_pct", 0.0))
    s = f"{mu:.1f} ± {sd:.1f}"
    return f"**{s}**" if bold else s


def build_regime_markdown(
    regime: str,
    reports: Dict[str, Dict[str, Any]],
    probes: Dict[str, Dict[str, Any]],
    official_by_version: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
    dev_runs: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Build Markdown leaderboard table & structured JSON summary for one regime (strictly Official 3x50!)."""
    table = _official_table(regime)
    official_by_version = official_by_version or {}
    dev_runs = dev_runs or []
    eval_tasks = [t for t in ALL_TASKS if t in reports]
    eval_single = [t for t in SINGLE_ARM_TASKS if t in reports]
    eval_biman = [t for t in BIMANUAL_TASKS if t in reports]
    eval_canary = [t for t in CANARY_TASKS if t in reports]
    sorted_vers = sorted(official_by_version.keys(), key=_version_sort_key)
    latest_ver_lbl = sorted_vers[-1] if sorted_vers else "v6"

    lines: List[str] = []
    lines.append(f"# DexJoCo v1.1 Official 3×50 Leaderboard — `{regime}`")
    lines.append("")
    lines.append(
        f"Official 3×50 evaluated tasks: **{len(eval_tasks)} / {len(ALL_TASKS)}** "
        f"(Single-Arm: {len(eval_single)}/{len(SINGLE_ARM_TASKS)}, "
        f"Bimanual: {len(eval_biman)}/{len(BIMANUAL_TASKS)}, primary version: `{latest_ver_lbl}`). "
        f"Protocol: Official DexJoCo v1.1 (`arXiv:2605.16257`), 3 seeds × 50 episodes = 150 episodes/task, "
        f"strict apples-to-apples cameras (`V=2` single-arm, `V=3` bimanual), non-privileged static proprioception only. "
        f"*(Non-official dev/diagnostic runs `< 3×50` are strictly excluded from this table and listed separately below.)*"
    )
    lines.append("")
    lines.append(
        "| Task | Arm | DP-T | DP-C | ACT | π₀.₅ | GR00T-N1.5 | DECO | Coordi-π | "
        f"DINO-JEPA {latest_ver_lbl} (Policy) | DINO-JEPA {latest_ver_lbl} (JEPA-MPC) | ΔSR (MPC) | vs Best Base |"
    )
    lines.append(
        "| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
    )

    rows_json: List[Dict[str, Any]] = []
    for task in ALL_TASKS:
        spec = TASK_SPECS[task]
        base = table[task]
        rep = reports.get(task)
        modes = rep.get("modes", {}) if rep else {}
        pol_d = modes.get("policy_only")
        mpc_d = modes.get("jepa_mpc")

        pol_mu = float(pol_d["mean_sr_pct"]) if pol_d and "mean_sr_pct" in pol_d else None
        mpc_mu = float(mpc_d["mean_sr_pct"]) if mpc_d and "mean_sr_pct" in mpc_d else None
        best_base = max(base.values()) if base else 0.0
        best_all_candidates = list(base.values())
        if pol_mu is not None:
            best_all_candidates.append(pol_mu)
        if mpc_mu is not None:
            best_all_candidates.append(mpc_mu)
        row_max = max(best_all_candidates) if best_all_candidates else -1.0

        def is_top(v: Optional[float]) -> bool:
            return v is not None and abs(v - row_max) < 1e-6

        dsr_str = "—"
        if pol_mu is not None and mpc_mu is not None:
            dsr_str = f"{mpc_mu - pol_mu:+.1f}"
        vs_base_str = "—"
        best_ours = max([v for v in (pol_mu, mpc_mu) if v is not None], default=None)
        if best_ours is not None:
            vs_base_str = f"{best_ours - best_base:+.1f}"

        arm_tag = "Biman" if spec.bimanual else "Single"
        row_cells = [
            f"`{spec.paper_name}`" if rep else spec.paper_name,
            arm_tag,
            _fmt_num(base.get("DP-T"), is_top(base.get("DP-T"))),
            _fmt_num(base.get("DP-C"), is_top(base.get("DP-C"))),
            _fmt_num(base.get("ACT"), is_top(base.get("ACT"))),
            _fmt_num(base.get("Pi0.5"), is_top(base.get("Pi0.5"))),
            _fmt_num(base.get("GR00T-N1.5"), is_top(base.get("GR00T-N1.5"))),
            _fmt_num(base.get("DECO"), is_top(base.get("DECO"))),
            _fmt_num(base.get("Coordi-pi"), is_top(base.get("Coordi-pi"))),
            _fmt_mean_std(pol_d, is_top(pol_mu)),
            _fmt_mean_std(mpc_d, is_top(mpc_mu)),
            dsr_str,
            vs_base_str,
        ]
        lines.append("| " + " | ".join(row_cells) + " |")
        rows_json.append(
            {
                "task": task,
                "paper_name": spec.paper_name,
                "bimanual": spec.bimanual,
                "evaluated": rep is not None,
                "baselines": base,
                "best_baseline": best_base,
                "policy_only_mean_sr": pol_mu,
                "policy_only_std_sr": float(pol_d["std_sr_pct"]) if pol_d and "std_sr_pct" in pol_d else None,
                "jepa_mpc_mean_sr": mpc_mu,
                "jepa_mpc_std_sr": float(mpc_d["std_sr_pct"]) if mpc_d and "std_sr_pct" in mpc_d else None,
                "delta_sr_mpc": (mpc_mu - pol_mu) if (pol_mu is not None and mpc_mu is not None) else None,
                "delta_vs_best_baseline": (best_ours - best_base) if best_ours is not None else None,
            }
        )

    # Aggregate Summary Rows
    summary_specs: List[Tuple[str, Sequence[str]]] = [
        (f"**Evaluated Subset ({len(eval_tasks)} tasks)**", eval_tasks),
    ]
    if len(eval_canary) > 0:
        summary_specs.append((f"**Canary Subset ({len(eval_canary)}/3)**", eval_canary))
    summary_specs.extend(
        [
            ("**Single-Arm Mean (6 tasks)**", SINGLE_ARM_TASKS),
            ("**Bimanual Mean (5 tasks)**", BIMANUAL_TASKS),
            ("**Overall Mean (11 tasks)**", ALL_TASKS),
        ]
    )

    aggregates_json: Dict[str, Any] = {}
    has_partial_agg = False
    for lbl, subset in summary_specs:
        if not subset:
            continue
        n_sub = len(subset)
        m, cnts = _subset_means_with_counts(subset, table, reports)
        aggregates_json[lbl.strip("*")] = {**m, "_counts": cnts, "_total_tasks": n_sub}

        # Strict apples-to-apples: ONLY full N/N coverage methods participate in ranking/bolding & deltas!
        full_base_vals = [m[b] for b in BASELINE_ORDER if m[b] is not None and cnts[b] == n_sub]
        best_b = max(full_base_vals) if full_base_vals else None
        full_ours_vals = [m[k] for k in ("Policy", "JEPA-MPC") if m[k] is not None and cnts[k] == n_sub]
        all_full_cands = list(full_base_vals) + full_ours_vals
        top_v = max(all_full_cands) if all_full_cands else -1.0

        def is_top_full(key: str) -> bool:
            v = m.get(key)
            return v is not None and cnts.get(key, 0) == n_sub and abs(v - top_v) < 1e-6

        for k_chk in (*BASELINE_ORDER, "Policy", "JEPA-MPC"):
            if 0 < cnts.get(k_chk, 0) < n_sub:
                has_partial_agg = True

        dsr_s = (
            f"{m['JEPA-MPC'] - m['Policy']:+.1f}"
            if (m["Policy"] is not None and m["JEPA-MPC"] is not None and cnts["Policy"] == n_sub and cnts["JEPA-MPC"] == n_sub)
            else "—"
        )
        best_full_ours = max(full_ours_vals) if full_ours_vals else None
        vs_b_s = (
            f"{best_full_ours - best_b:+.1f}"
            if (best_full_ours is not None and best_b is not None)
            else "—"
        )
        cells = [
            lbl,
            "—",
            *[_fmt_agg_num(m[b], cnts[b], n_sub, is_top_full(b)) for b in BASELINE_ORDER],
            _fmt_agg_num(m["Policy"], cnts["Policy"], n_sub, is_top_full("Policy")),
            _fmt_agg_num(m["JEPA-MPC"], cnts["JEPA-MPC"], n_sub, is_top_full("JEPA-MPC")),
            dsr_s,
            vs_b_s,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    if has_partial_agg:
        lines.append("")
        lines.append(
            "*Note: Italicized `val (k/N)` aggregate cells indicate partial task coverage (`k < N`) and are strictly "
            "excluded from full-set (`N/N`) bolding, `ΔSR`, and `vs Best Base` comparisons.*"
        )

    # Version Progression Table (displays full v6.0 -> v6.1 -> v6.2 progression side-by-side on Official 3x50!)
    version_progression_json: Dict[str, Any] = {}
    if len(sorted_vers) >= 2:
        prog_tasks = [t for t in ALL_TASKS if any(t in official_by_version.get(v, {}) for v in sorted_vers)]
        if prog_tasks:
            v_first, v_last = sorted_vers[0], sorted_vers[-1]
            step_pairs = list(zip(sorted_vers[:-1], sorted_vers[1:]))
            chain_lbl = " → ".join(f"`{v}`" for v in sorted_vers)
            lines.append("")
            lines.append(f"## Version Progression: DINO-JEPA {chain_lbl} (Official 3×50)")
            lines.append("")

            hdr_cols = ["Task"]
            for v in sorted_vers:
                hdr_cols.extend([f"`{v}` Policy", f"`{v}` MPC"])
            if len(sorted_vers) >= 3:
                for va, vb in step_pairs:
                    hdr_cols.append(f"ΔMPC ({vb}−{va})")
            hdr_cols.extend([f"ΔPolicy ({v_last}−{v_first})", f"ΔMPC ({v_last}−{v_first})"])

            lines.append("| " + " | ".join(hdr_cols) + " |")
            lines.append("| --- | " + " | ".join(["---:"] * (len(hdr_cols) - 1)) + " |")

            step_deltas: Dict[Tuple[str, str], List[float]] = {p: [] for p in step_pairs}
            cum_pol_deltas: List[float] = []
            cum_mpc_deltas: List[float] = []

            for t in prog_tasks:
                row_c = [TASK_SPECS[t].paper_name]
                pol_by_v: Dict[str, Optional[Dict[str, Any]]] = {}
                mpc_by_v: Dict[str, Optional[Dict[str, Any]]] = {}
                for v in sorted_vers:
                    md = official_by_version.get(v, {}).get(t, {}).get("modes", {})
                    pol_by_v[v] = md.get("policy_only")
                    mpc_by_v[v] = md.get("jepa_mpc")
                    row_c.extend([_fmt_mean_std(pol_by_v[v]), _fmt_mean_std(mpc_by_v[v])])

                if len(sorted_vers) >= 3:
                    for va, vb in step_pairs:
                        ma, mb = mpc_by_v[va], mpc_by_v[vb]
                        if ma and mb and "mean_sr_pct" in ma and "mean_sr_pct" in mb:
                            dv = float(mb["mean_sr_pct"]) - float(ma["mean_sr_pct"])
                            step_deltas[(va, vb)].append(dv)
                            row_c.append(f"{dv:+.1f}")
                        else:
                            row_c.append("—")

                pf, pl = pol_by_v[v_first], pol_by_v[v_last]
                if pf and pl and "mean_sr_pct" in pf and "mean_sr_pct" in pl:
                    dp_v = float(pl["mean_sr_pct"]) - float(pf["mean_sr_pct"])
                    cum_pol_deltas.append(dp_v)
                    row_c.append(f"{dp_v:+.1f}")
                else:
                    row_c.append("—")

                mf, ml = mpc_by_v[v_first], mpc_by_v[v_last]
                if mf and ml and "mean_sr_pct" in mf and "mean_sr_pct" in ml:
                    dm_v = float(ml["mean_sr_pct"]) - float(mf["mean_sr_pct"])
                    cum_mpc_deltas.append(dm_v)
                    row_c.append(f"{dm_v:+.1f}")
                else:
                    row_c.append("—")

                lines.append("| " + " | ".join(row_c) + " |")

            # Summary Mean Delta row across all paired tasks
            n_prog = len(prog_tasks)
            mean_row = [f"**Mean Delta ({len(cum_pol_deltas)}/{len(cum_mpc_deltas)} paired)**"]
            for v in sorted_vers:
                agg_v, cnt_v = _subset_means_with_counts(prog_tasks, table, official_by_version.get(v, {}))
                version_progression_json[v] = {
                    "policy_mean": agg_v.get("Policy"),
                    "policy_tasks": cnt_v.get("Policy", 0),
                    "mpc_mean": agg_v.get("JEPA-MPC"),
                    "mpc_tasks": cnt_v.get("JEPA-MPC", 0),
                    "num_tasks": len(official_by_version.get(v, {})),
                }
                mean_row.extend(
                    [
                        _fmt_agg_num(agg_v.get("Policy"), cnt_v.get("Policy", 0), n_prog),
                        _fmt_agg_num(agg_v.get("JEPA-MPC"), cnt_v.get("JEPA-MPC", 0), n_prog),
                    ]
                )
            if len(sorted_vers) >= 3:
                for p in step_pairs:
                    vs = step_deltas[p]
                    mean_row.append(f"{float(np.mean(vs)):+.1f}" if vs else "—")
            mean_row.append(f"{float(np.mean(cum_pol_deltas)):+.1f}" if cum_pol_deltas else "—")
            mean_row.append(f"{float(np.mean(cum_mpc_deltas)):+.1f}" if cum_mpc_deltas else "—")
            lines.append("| " + " | ".join(mean_row) + " |")

    # Paired MPC Diagnostics Table
    if eval_tasks:
        lines.append("")
        lines.append("## Paired JEPA-MPC & Diagnostics Audit (Official 3×50)")
        lines.append("")
        lines.append(
            "| Task | Ver | Stride | Policy SR | MPC SR | ΔSR | Rescued | Regressed | Ovr% | Plan ms | V_vis end | Fail_vis max | E_OOD max |"
        )
        lines.append(
            "| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for t in eval_tasks:
            rep = reports[t]
            spec = TASK_SPECS[t]
            modes = rep.get("modes", {})
            pol_d = modes.get("policy_only")
            mpc_d = modes.get("jepa_mpc")
            paired = rep.get("paired_comparison") or {}
            diag_src = mpc_d or pol_d or {}
            lines.append(
                "| "
                + " | ".join(
                    [
                        spec.paper_name,
                        str(rep.get("_version_norm", latest_ver_lbl)),
                        str(rep.get("exec_stride", spec.recommended_stride)),
                        _fmt_mean_std(pol_d),
                        _fmt_mean_std(mpc_d),
                        f"{paired['delta_sr_pct']:+.1f}" if "delta_sr_pct" in paired else "—",
                        str(paired.get("rescued_count", "—")),
                        str(paired.get("regressed_count", "—")),
                        f"{float(diag_src.get('mean_mpc_override_pct', 0.0)):.1f}%",
                        f"{float(diag_src.get('mean_plan_ms', 0.0)):.1f}",
                        f"{float(diag_src.get('mean_v_vis_end', 0.0)):.2f}",
                        f"{float(diag_src.get('mean_fail_vis_max', 0.0)):.2f}",
                        f"{float(diag_src.get('mean_e_ood_max', 0.0)):.2f}",
                    ]
                )
                + " |"
            )

    # Causal Sensitivity Probe Summary Table
    if probes:
        lines.append("")
        lines.append("## Causal Sensitivity Probe Audit (Non-Privileged Compliance)")
        lines.append("")
        lines.append("| Task | VelSens max_abs | EgoSens | WristSens | VisSens | PropSens | Vis/Prop | Status |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
        for t in ALL_TASKS:
            if t not in probes:
                continue
            ov = probes[t].get("overall", {})
            vel_max = float(ov.get("VelSens", {}).get("max_abs", -1.0))
            ego_l2 = float(ov.get("EgoSens", {}).get("overall_l2", 0.0))
            wrs_l2 = float(ov.get("WristSens", {}).get("overall_l2", 0.0))
            vis_l2 = float(ov.get("VisSens", {}).get("overall_l2", 0.0))
            prp_l2 = float(ov.get("PropSens", {}).get("overall_l2", 0.0))
            ratio = float(ov.get("vis_to_prop_ratio", 0.0))
            ok = "PASS" if vel_max == 0.0 else "FAIL"
            lines.append(
                f"| {TASK_SPECS[t].paper_name} | `{vel_max:.6f}` | {ego_l2:.3f} | {wrs_l2:.3f} | "
                f"{vis_l2:.3f} | {prp_l2:.3f} | {ratio:.2f}x | **{ok}** |"
            )

    # Separate Non-Official Dev / Diagnostic Runs Table (NEVER pollutes Official 3x50!)
    dev_summary_rows: List[Dict[str, Any]] = []
    if dev_runs:
        lines.append("")
        lines.append("## Diagnostic / Dev Runs (Non-Official, < 3×50 Episodes — Excluded from Official Table)")
        lines.append("")
        lines.append(
            "| File | Task | Ver | Budget | Policy SR | MPC SR | ΔSR | Ovr% | Plan ms | ODE / Anchor |"
        )
        lines.append("| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for dr in dev_runs:
            rep = dr["report"]
            modes = rep.get("modes", {})
            pol_d = modes.get("policy_only")
            mpc_d = modes.get("jepa_mpc")
            paired = rep.get("paired_comparison") or {}
            diag_src = mpc_d or pol_d or {}
            n_s = len(dr["seeds"])
            eps_s = int(dr["episodes_per_seed"])
            budget = f"{n_s}×{eps_s}={n_s * eps_s}"
            ode_tag = f"{rep.get('ode_method', 'mid')} / {rep.get('anchor_mode', 'zeros')}"
            lines.append(
                "| "
                + " | ".join(
                    [
                        f"`{dr['file']}`",
                        TASK_SPECS[dr["task"]].paper_name,
                        str(dr["version"]),
                        budget,
                        _fmt_mean_std(pol_d),
                        _fmt_mean_std(mpc_d),
                        f"{paired['delta_sr_pct']:+.1f}" if "delta_sr_pct" in paired else "—",
                        f"{float(diag_src.get('mean_mpc_override_pct', 0.0)):.1f}%",
                        f"{float(diag_src.get('mean_plan_ms', 0.0)):.1f}",
                        ode_tag,
                    ]
                )
                + " |"
            )
            dev_summary_rows.append(
                {
                    "file": dr["file"],
                    "task": dr["task"],
                    "version": dr["version"],
                    "seeds": dr["seeds"],
                    "episodes_per_seed": eps_s,
                    "policy_only_mean_sr": pol_d.get("mean_sr_pct") if pol_d else None,
                    "jepa_mpc_mean_sr": mpc_d.get("mean_sr_pct") if mpc_d else None,
                }
            )

    md_text = "\n".join(lines) + "\n"
    summary_json = {
        "regime": regime,
        "evaluated_tasks": eval_tasks,
        "num_evaluated": len(eval_tasks),
        "num_total": len(ALL_TASKS),
        "official_versions": sorted_vers,
        "version_progression": version_progression_json,
        "rows": rows_json,
        "aggregates": aggregates_json,
        "dev_runs": dev_summary_rows,
    }
    return md_text, summary_json


def _ver_color(ver: str, idx: int, total: int) -> str:
    if ver in VERSION_MPC_COLORS:
        return VERSION_MPC_COLORS[ver]
    ci = min(len(_FALLBACK_VER_COLORS) - 1, max(0, int(round(idx * (len(_FALLBACK_VER_COLORS) - 1) / max(1, total - 1)))))
    return _FALLBACK_VER_COLORS[ci]


def plot_leaderboard_chart(
    regime: str,
    reports: Dict[str, Dict[str, Any]],
    out_png: Path,
    official_by_version: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
) -> Optional[Path]:
    """Generate publication-grade 2-panel DexJoCo Official 3x50 Leaderboard Comparison Chart (supports v6.0 -> v6.1 -> v6.2!)."""
    table = _official_table(regime)
    official_by_version = official_by_version or {}
    sorted_vers = sorted(official_by_version.keys(), key=_version_sort_key)
    prior_vers = sorted_vers[:-1] if len(sorted_vers) >= 2 else []
    v_curr = sorted_vers[-1] if sorted_vers else "v6"

    eval_tasks = [t for t in ALL_TASKS if t in reports]
    plot_tasks = eval_tasks if eval_tasks else list(ALL_TASKS)

    fig = plt.figure(figsize=(max(16.5, 1.55 * len(plot_tasks) + 4.0), 10.2), dpi=150)
    fig.patch.set_facecolor("white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], width_ratios=[1.25, 1.0], hspace=0.38, wspace=0.25)

    # ------------------------------------------------------------------
    # Top Panel (full width): Per-Task Grouped Bar Chart vs Official Table 2
    # ------------------------------------------------------------------
    ax_top = fig.add_subplot(gs[0, :])
    methods_top = ["ACT", "DP-C", "DP-T", "GR00T-N1.5", "Pi0.5", "DECO", "Coordi-pi"]
    prior_specs: List[Tuple[str, str, str]] = []  # (label, version, color)
    for vi, pv in enumerate(prior_vers):
        pv_map = official_by_version.get(pv, {})
        has_pv_mpc = any("jepa_mpc" in pv_map.get(t, {}).get("modes", {}) for t in plot_tasks)
        has_pv_pol = any("policy_only" in pv_map.get(t, {}).get("modes", {}) for t in plot_tasks)
        if has_pv_mpc or has_pv_pol:
            lbl = f"DINO-JEPA {pv} (MPC)" if has_pv_mpc else f"DINO-JEPA {pv} (Policy)"
            col = _ver_color(pv, vi, len(sorted_vers))
            prior_specs.append((lbl, pv, col))
            methods_top.append(lbl)
    prior_by_lbl = {lbl: (pv, col) for lbl, pv, col in prior_specs}

    pol_lbl = f"DINO-JEPA {v_curr} (Policy)"
    mpc_lbl = f"DINO-JEPA {v_curr} (JEPA-MPC)"
    curr_reports = official_by_version.get(v_curr, reports) if v_curr in official_by_version else reports
    has_pol = any("policy_only" in curr_reports.get(t, {}).get("modes", {}) for t in plot_tasks)
    has_mpc = any("jepa_mpc" in curr_reports.get(t, {}).get("modes", {}) for t in plot_tasks)
    if has_pol:
        methods_top.append(pol_lbl)
    if has_mpc:
        methods_top.append(mpc_lbl)

    curr_mpc_col = "#14532d" if v_curr == "v6.2" else "#1b7a43"
    curr_pol_col = "#2f855a" if v_curr == "v6.2" else "#38a169"

    n_m = len(methods_top)
    x = np.arange(len(plot_tasks))
    total_w = 0.84
    bw = total_w / max(n_m, 1)

    for mi, m_name in enumerate(methods_top):
        offsets = x - total_w / 2.0 + (mi + 0.5) * bw
        vals = []
        errs = []
        for t in plot_tasks:
            if m_name in prior_by_lbl:
                pv, _ = prior_by_lbl[m_name]
                p_modes = official_by_version.get(pv, {}).get(t, {}).get("modes", {})
                md = p_modes.get("jepa_mpc") if "(MPC)" in m_name else p_modes.get("policy_only")
                vals.append(float(md["mean_sr_pct"]) if md else np.nan)
                errs.append(float(md.get("std_sr_pct", 0.0)) if md else np.nan)
            elif m_name == pol_lbl:
                md = curr_reports.get(t, {}).get("modes", {}).get("policy_only")
                vals.append(float(md["mean_sr_pct"]) if md else np.nan)
                errs.append(float(md.get("std_sr_pct", 0.0)) if md else np.nan)
            elif m_name == mpc_lbl:
                md = curr_reports.get(t, {}).get("modes", {}).get("jepa_mpc")
                vals.append(float(md["mean_sr_pct"]) if md else np.nan)
                errs.append(float(md.get("std_sr_pct", 0.0)) if md else np.nan)
            else:
                v = table[t].get(m_name)
                vals.append(float(v) if v is not None else np.nan)
                errs.append(np.nan)

        if m_name in prior_by_lbl:
            _, col = prior_by_lbl[m_name]
            ec = "#1a202c"
            lw = 0.7
        elif m_name == pol_lbl:
            col = curr_pol_col
            ec = "#1a202c"
            lw = 0.8
        elif m_name == mpc_lbl:
            col = curr_mpc_col
            ec = "#0f291e"
            lw = 1.05
        else:
            col = BASELINE_COLORS[m_name]
            ec = "#2d3748"
            lw = 0.45

        valid_mask = [not np.isnan(v) for v in vals]
        if any(valid_mask):
            ax_top.bar(
                offsets,
                [0.0 if np.isnan(v) else v for v in vals],
                width=bw * 0.92,
                yerr=[e if (not np.isnan(e) and e > 0) else np.nan for e in errs],
                capsize=2.5,
                color=col,
                edgecolor=ec,
                linewidth=lw,
                label=m_name,
                alpha=0.96 if "DINO-JEPA" in m_name else 0.88,
            )

    ax_top.set_xticks(x)
    ax_top.set_xticklabels([TASK_SPECS[t].paper_name for t in plot_tasks], rotation=18, ha="right", fontsize=8.8)
    ax_top.set_ylim(0, 108)
    ax_top.set_ylabel("Official Success Rate (%)", fontweight="bold")
    title_scope = f"{len(eval_tasks)} Evaluated Tasks" if eval_tasks else "Official Table 2 Reference (No Runs Yet)"
    ax_top.set_title(
        f"DexJoCo v1.1 ({regime}) — Per-Task Success Rate vs Official Table 2 Baselines ({title_scope})",
        fontweight="bold",
        fontsize=11.2,
    )
    ax_top.grid(axis="y", alpha=0.28)
    ax_top.legend(ncol=min(6, n_m), loc="upper center", bbox_to_anchor=(0.5, 1.01), fontsize=7.8, framealpha=0.92)

    # ------------------------------------------------------------------
    # Bottom-Left: Strict Apples-to-Apples Macro Average Ranking (Full N/N Only in Main Rank!)
    # ------------------------------------------------------------------
    ax_bl = fig.add_subplot(gs[1, 0])
    n_plot = len(plot_tasks)
    agg, agg_cnt = _subset_means_with_counts(plot_tasks, table, curr_reports)
    full_items: List[Tuple[str, float, str]] = []
    partial_items: List[Tuple[str, float, str, int]] = []

    def _add_rank_candidate(lbl: str, val: Optional[float], cnt: int, col: str) -> None:
        if val is None or cnt <= 0:
            return
        if cnt == n_plot:
            full_items.append((lbl, float(val), col))
        else:
            partial_items.append((f"{lbl} ({cnt}/{n_plot} tasks)", float(val), col, cnt))

    for b in BASELINE_ORDER:
        _add_rank_candidate(b, agg.get(b), agg_cnt.get(b, 0), BASELINE_COLORS[b])
    for lbl, pv, col in prior_specs:
        agg_prev, cnt_prev = _subset_means_with_counts(plot_tasks, table, official_by_version.get(pv, {}))
        key_p = "JEPA-MPC" if "(MPC)" in lbl else "Policy"
        _add_rank_candidate(lbl, agg_prev.get(key_p), cnt_prev.get(key_p, 0), col)
    _add_rank_candidate(pol_lbl, agg.get("Policy"), agg_cnt.get("Policy", 0), curr_pol_col)
    _add_rank_candidate(mpc_lbl, agg.get("JEPA-MPC"), agg_cnt.get("JEPA-MPC", 0), curr_mpc_col)

    full_items.sort(key=lambda it: it[1])
    partial_items.sort(key=lambda it: it[1])

    all_vals_bl = [it[1] for it in full_items] + [it[1] for it in partial_items]
    x_max_bl = max(105.0, max(all_vals_bl, default=50.0) + 18.0)

    ytick_pos: List[float] = []
    ytick_lbl: List[str] = []

    if partial_items:
        y_partial = np.arange(len(partial_items), dtype=np.float64)
        bars_p = ax_bl.barh(
            y_partial,
            [it[1] for it in partial_items],
            color=[it[2] for it in partial_items],
            edgecolor="#4a5568",
            linewidth=0.7,
            linestyle="--",
            hatch="///",
            alpha=0.58,
            height=0.62,
        )
        for bar, (lbl, val, _, _) in zip(bars_p, partial_items):
            ax_bl.text(
                val + 1.2,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.1f}%*",
                va="center",
                ha="left",
                fontsize=8.0,
                color="#4a5568",
                style="italic",
            )
        ytick_pos.extend(y_partial.tolist())
        ytick_lbl.extend([it[0] for it in partial_items])

        divider_y = len(partial_items) - 0.15
        ax_bl.axhline(divider_y, color="#718096", linestyle="--", lw=1.1, zorder=4)
        ax_bl.text(
            x_max_bl - 1.5,
            divider_y + 0.08,
            f"▲ Full {n_plot}/{n_plot} apples-to-apples rank   ▼ Partial coverage (unranked)",
            va="bottom",
            ha="right",
            fontsize=7.3,
            color="#4a5568",
            style="italic",
        )
        full_y_offset = len(partial_items) + 0.75
    else:
        full_y_offset = 0.0

    y_full = full_y_offset + np.arange(len(full_items), dtype=np.float64)
    bars_r = ax_bl.barh(
        y_full,
        [it[1] for it in full_items],
        color=[it[2] for it in full_items],
        edgecolor="#1a202c",
        linewidth=0.65,
        height=0.65,
    )
    for bar, (lbl, val, _) in zip(bars_r, full_items):
        ax_bl.text(
            val + 1.2,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold" if "DINO-JEPA" in lbl else "normal",
        )
    ytick_pos.extend(y_full.tolist())
    ytick_lbl.extend([it[0] for it in full_items])

    ax_bl.set_yticks(ytick_pos)
    ax_bl.set_yticklabels(ytick_lbl, fontsize=8.5)
    for tick_lbl, lbl_txt in zip(ax_bl.get_yticklabels(), ytick_lbl):
        if "tasks)" in lbl_txt:
            tick_lbl.set_color("#4a5568")
            tick_lbl.set_style("italic")
    ax_bl.set_xlim(0, x_max_bl)
    ax_bl.set_xlabel("Mean Success Rate (%)", fontweight="bold")
    scope_lbl = f"{n_plot}/{n_plot} Evaluated Tasks" if eval_tasks else f"All {n_plot} Tasks"
    ax_bl.set_title(
        f"Macro-Average Ranking (Strict {scope_lbl})",
        fontweight="bold",
        fontsize=10.5,
    )
    ax_bl.grid(axis="x", alpha=0.28)

    # ------------------------------------------------------------------
    # Bottom-Right: Paired JEPA-MPC Net Gain (dSR) & Rescued vs Regressed
    # ------------------------------------------------------------------
    ax_br = fig.add_subplot(gs[1, 1])
    paired_tasks = [
        t for t in plot_tasks if t in reports and reports[t].get("paired_comparison") is not None
    ]
    if paired_tasks:
        xp = np.arange(len(paired_tasks))
        dsrs = [float(reports[t]["paired_comparison"]["delta_sr_pct"]) for t in paired_tasks]
        rescs = [int(reports[t]["paired_comparison"]["rescued_count"]) for t in paired_tasks]
        regrs = [int(reports[t]["paired_comparison"]["regressed_count"]) for t in paired_tasks]
        bar_cols = ["#2f855a" if d >= 0 else "#c53030" for d in dsrs]
        b_d = ax_br.bar(xp, dsrs, color=bar_cols, edgecolor="#1a202c", linewidth=0.7, width=0.55)
        ax_br.axhline(0.0, color="#1a202c", lw=1.0)
        for bar, d, rsc, rgr in zip(b_d, dsrs, rescs, regrs):
            va_align = "bottom" if d >= 0 else "top"
            y_off = 0.4 if d >= 0 else -0.4
            ax_br.text(
                bar.get_x() + bar.get_width() / 2.0,
                d + y_off,
                f"{d:+.1f}%\n(+{rsc}/-{rgr})",
                ha="center",
                va=va_align,
                fontsize=7.8,
                fontweight="bold",
            )
        ax_br.set_xticks(xp)
        ax_br.set_xticklabels([TASK_SPECS[t].paper_name for t in paired_tasks], rotation=18, ha="right", fontsize=8.5)
        lim = max(8.0, max(abs(d) for d in dsrs) * 1.45)
        ax_br.set_ylim(-lim, lim)
        ax_br.set_ylabel("Paired ΔSR (%) [MPC − Policy]", fontweight="bold")
        ax_br.set_title("Paired JEPA-MPC Net Gain (Rescued / Regressed)", fontweight="bold", fontsize=10.5)
        ax_br.grid(axis="y", alpha=0.28)
    else:
        ax_br.text(
            0.5,
            0.5,
            "Run eval_dexjoco.py --mode both\nto populate Paired JEPA-MPC ΔSR",
            ha="center",
            va="center",
            transform=ax_br.transAxes,
            fontsize=9.5,
            color="#4a5568",
        )
        ax_br.set_title("Paired JEPA-MPC Net Gain (Rescued / Regressed)", fontweight="bold", fontsize=10.5)
        ax_br.set_xticks([])
        ax_br.set_yticks([])

    fig.suptitle(
        f"DexJoCo v1.1 Strictly Compliant Benchmark Leaderboard — {regime}",
        fontsize=13.4,
        fontweight="bold",
    )
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[leaderboard] Saved chart to {out_png}", flush=True)
    return out_png


def build_leaderboard_report(
    eval_dir: Path = EVAL_DIR,
    regimes: Sequence[str] = ("rand_full", "rand_obj"),
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Generate Markdown tables, JSON summaries, and charts for requested regimes."""
    eval_dir = Path(eval_dir)
    out_root = Path(out_dir) if out_dir is not None else eval_dir
    out_root.mkdir(parents=True, exist_ok=True)

    combined_md: List[str] = [
        "# DexJoCo v1.1 (arXiv:2605.16257) — DINO-JEPA v6 Master Leaderboard",
        "",
    ]
    all_summaries: Dict[str, Any] = {}

    for regime in regimes:
        regime_dir = eval_dir / regime
        out_regime_dir = out_root / regime
        out_regime_dir.mkdir(parents=True, exist_ok=True)

        reports, official_by_version, dev_runs, probes = _load_task_reports(regime_dir)
        md_text, summary_json = build_regime_markdown(
            regime,
            reports,
            probes,
            official_by_version=official_by_version,
            dev_runs=dev_runs,
        )

        md_path = out_regime_dir / f"leaderboard_{regime}.md"
        json_path = out_regime_dir / f"leaderboard_{regime}.json"
        png_path = out_regime_dir / f"leaderboard_{regime}.png"

        md_path.write_text(md_text, encoding="utf-8")
        json_path.write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
        plot_leaderboard_chart(regime, reports, png_path, official_by_version=official_by_version)

        print(
            f"[leaderboard] Saved {md_path} ({summary_json['num_evaluated']}/{summary_json['num_total']} official 3x50 tasks, "
            f"{len(dev_runs)} dev runs)",
            flush=True,
        )
        combined_md.append(md_text)
        combined_md.append("---")
        combined_md.append("")
        all_summaries[regime] = summary_json

    master_md = out_root / "LEADERBOARD.md"
    master_md.write_text("\n".join(combined_md), encoding="utf-8")
    print(f"[leaderboard] Saved master summary to {master_md}", flush=True)
    return all_summaries


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate DexJoCo v1.1 eval reports into Master Leaderboard.")
    parser.add_argument("--eval-dir", type=str, default=str(EVAL_DIR))
    parser.add_argument("--out-dir", type=str, default="")
    parser.add_argument("--regime", type=str, default="both", choices=["rand_full", "rand_obj", "both"])
    args = parser.parse_args()

    regimes = ("rand_full", "rand_obj") if args.regime == "both" else (args.regime,)
    build_leaderboard_report(
        eval_dir=Path(args.eval_dir),
        regimes=regimes,
        out_dir=Path(args.out_dir) if args.out_dir else None,
    )


if __name__ == "__main__":
    main()
