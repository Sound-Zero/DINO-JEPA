"""Rebuild the README's strictly controlled paired controller ablation figures from archived JSON reports.

Styled in the minimalist duotone scientific-editorial visual language (crimson #9c1927,
steel blue #365e80, deep navy #182739, slate #89a1b6). Run with Python 3.10+ (stdlib only):

    python docs/scripts/plot_comparisons.py
"""
from __future__ import annotations

from html import escape
import json
from pathlib import Path

DOCS_DIR = Path(__file__).resolve().parents[1]
MEDIA_DIR = DOCS_DIR / "media"
FIGURES_DIR = DOCS_DIR / "figures"

# SwiftWAM-inspired duotone design tokens
INK = "#182739"
CRIMSON = "#9c1927"
CRIMSON_LIGHT = "#fdf2f3"
STEEL = "#365e80"
SLATE = "#89a1b6"
TEXT = "#39495b"
MUTED = "#5b6c7e"
RULE = "#dfe5eb"
TRACK = "#f1f4f7"
MIST = "#f6f8fa"


def load_json(rel_path: str) -> dict:
    return json.loads((MEDIA_DIR / rel_path).read_text(encoding="utf-8"))


def suites_map(rel_path: str) -> dict:
    return {row["suite"]: row for row in load_json(rel_path)["suites"]}


class SVGTable:
    def __init__(self, title: str, desc: str, width: int, height: int):
        self.width = width
        self.height = height
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(desc)}</desc>',
            '<style>'
            'text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Arial,"Microsoft YaHei",sans-serif;'
            'font-variant-numeric:tabular-nums;}'
            '</style>',
            f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="10" '
            f'fill="#ffffff" stroke="{RULE}" stroke-width="1.2"/>',
        ]

    def rect(self, x: float, y: float, w: float, h: float, fill: str, rx: float = 0, stroke: str = "none", sw: float = 1):
        self.lines.append(
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{rx:g}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw:g}"/>'
        )

    def line(self, x1: float, y1: float, x2: float, y2: float, color: str = RULE, width: float = 1):
        self.lines.append(
            f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" '
            f'stroke="{color}" stroke-width="{width:g}"/>'
        )

    def text(self, x: float, y: float, val: str, size: float = 15, color: str = TEXT, weight: str = "400", anchor: str = "start"):
        self.lines.append(
            f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" fill="{color}" '
            f'font-size="{size:g}" font-weight="{weight}">{escape(str(val))}</text>'
        )

    def save(self, filename: str):
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        (FIGURES_DIR / filename).write_text("\n".join(self.lines + ["</svg>", ""]), encoding="utf-8")


def collect_matched_rows(arm: dict, ball: dict, pen: dict) -> list[dict]:
    rows = []
    specs = [
        ("PiPER", "Full DR", arm, "full_dr_policy_only", "full_dr_mpc", "success"),
        ("Adroit Relocate", "Nominal", ball, "policy_only_clean", "jepa_mpc_clean", "success"),
        ("Adroit Relocate", "Visual DR", ball, "policy_only_dr", "jepa_mpc_dr", "success"),
        ("Adroit Pen", "Nominal", pen, "policy_only_clean", "jepa_mpc_clean", "dapg20_success"),
        ("Adroit Pen", "Visual DR", pen, "policy_only_dr", "jepa_mpc_dr", "dapg20_success"),
    ]
    for task, condition, data, key_pol, key_mpc, metric in specs:
        policy = {ep["seed"]: ep[metric] for ep in data[key_pol]["per_episode"]}
        mpc = {ep["seed"]: ep[metric] for ep in data[key_mpc]["per_episode"]}
        if len(policy) != 20 or policy.keys() != mpc.keys():
            raise ValueError(f"{task} ({condition}) requires 20 matched seed pairs")
        direct = {s for s, ok in policy.items() if ok}
        planned = {s for s, ok in mpc.items() if ok}
        n = len(policy)
        a, b = len(direct), len(planned)
        gain = 100.0 * (b - a) / n
        rows.append(
            {
                "task": task,
                "condition": condition,
                "n": n,
                "pol_ok": a,
                "mpc_ok": b,
                "pol_pct": 100.0 * a / n,
                "mpc_pct": 100.0 * b / n,
                "pol_only": len(direct - planned),
                "mpc_only": len(planned - direct),
                "gain": gain,
            }
        )
    return rows


def render_table(rows: list[dict], chinese: bool) -> None:
    if chinese:
        title = "配对潜空间 MPC 消融对照（同权重 · 同 20 种子）"
        subtitle = "纯策略（K=1）vs 潜空间 JEPA-MPC（K=20） · 每多成功 1 局 = +5 pp"
        desc = "每组使用完全相同的 20 个随机种子、模型权重与仿真环境，对比纯策略与潜空间 MPC 的闭环成功率。"
        headers = ("任务与条件", "纯策略 (K=1)", "JEPA-MPC (K=20)", "仅策略", "仅 MPC", "净增益")
        task_map = {
            "PiPER": "PiPER 支架摆放",
            "Adroit Relocate": "Adroit 灵巧手搬球",
            "Adroit Pen": "Adroit 手内转笔",
        }
        cond_map = {"Full DR": "全量 DR 1.0", "Nominal": "标称环境", "Visual DR": "视觉 DR 1.0"}
        legend_pol = "纯策略 (K=1)"
        legend_mpc = "JEPA-MPC (K=20)"
    else:
        title = "Matched-Seed Latent MPC Ablation (Identical Checkpoints · 20 Pairs / Suite)"
        subtitle = "Direct Flow-Matching Policy (K=1) vs. Latent JEPA-MPC (K=20) · 1 trial = 5 pp"
        desc = "Strictly controlled 20-seed paired comparison of direct policy vs latent MPC across PiPER, Adroit Relocate, and Adroit Pen."
        headers = ("Task & Regime", "Policy (K=1)", "JEPA-MPC (K=20)", "Pol. Only", "MPC Only", "ΔSR")
        task_map = {}
        cond_map = {}
        legend_pol = "Policy (K=1)"
        legend_mpc = "JEPA-MPC (K=20)"

    w = 1040
    row_h = 54
    top_pad = 108
    h = top_pad + len(rows) * row_h + 24
    svg = SVGTable(title, desc, w, h)

    # Header block
    svg.text(28, 36, title, size=18, color=INK, weight="700")
    svg.text(28, 57, subtitle, size=12.5, color=MUTED, weight="400")

    # Inline top-right legend
    svg.rect(752, 24, 14, 10, fill=SLATE, rx=2)
    svg.text(772, 33, legend_pol, size=12, color=MUTED, weight="500")
    svg.rect(876, 24, 14, 10, fill=CRIMSON, rx=2)
    svg.text(896, 33, legend_mpc, size=12, color=CRIMSON, weight="600")

    # Table header strip
    svg.rect(24, 72, w - 48, 32, fill=MIST, rx=6)
    col_x = (38, 315, 535, 760, 848, 954)
    anchors = ("start", "start", "start", "middle", "middle", "middle")
    for x, label, anc in zip(col_x, headers, anchors):
        svg.text(x, 93, label, size=12.5, color=MUTED, weight="700", anchor=anc)

    bar_w = 122
    for idx, r in enumerate(rows):
        y0 = top_pad + idx * row_h
        cy = y0 + 28
        if r["gain"] > 0 and idx == 0:
            svg.rect(24, y0 + 4, w - 48, row_h - 8, fill=CRIMSON_LIGHT, rx=6)
        if idx > 0:
            svg.line(28, y0, w - 28, y0, color=RULE, width=0.9)

        t_lbl = task_map.get(r["task"], r["task"])
        c_lbl = cond_map.get(r["condition"], r["condition"])
        svg.text(38, cy - 3, t_lbl, size=14.5, color=INK, weight="700")
        svg.text(38, cy + 14, c_lbl, size=12, color=MUTED, weight="400")

        # Policy mini bar + text
        bx1 = 315
        svg.rect(bx1, cy - 6, bar_w, 12, fill=TRACK, rx=3)
        svg.rect(bx1, cy - 6, bar_w * r["pol_pct"] / 100.0, 12, fill=SLATE, rx=3)
        svg.text(bx1 + bar_w + 10, cy + 5, f'{r["pol_ok"]}/{r["n"]} ({r["pol_pct"]:.0f}%)', size=13, color=TEXT, weight="600")

        # MPC mini bar + text
        bx2 = 535
        mpc_color = CRIMSON if r["gain"] > 0 else STEEL
        svg.rect(bx2, cy - 6, bar_w, 12, fill=TRACK, rx=3)
        svg.rect(bx2, cy - 6, bar_w * r["mpc_pct"] / 100.0, 12, fill=mpc_color, rx=3)
        svg.text(
            bx2 + bar_w + 10,
            cy + 5,
            f'{r["mpc_ok"]}/{r["n"]} ({r["mpc_pct"]:.0f}%)',
            size=13,
            color=CRIMSON if r["gain"] > 0 else INK,
            weight="700" if r["gain"] > 0 else "600",
        )

        # Exclusive counts
        svg.text(760, cy + 5, str(r["pol_only"]), size=13.5, color=MUTED, weight="500", anchor="middle")
        svg.text(
            848,
            cy + 5,
            str(r["mpc_only"]),
            size=13.5,
            color=CRIMSON if r["mpc_only"] > r["pol_only"] else MUTED,
            weight="700" if r["mpc_only"] > r["pol_only"] else "500",
            anchor="middle",
        )

        # Gain pill
        gain = r["gain"]
        gain_txt = f"{gain:+.0f} pp" if gain != 0 else "0 pp"
        if gain > 0:
            svg.rect(914, cy - 13, 80, 26, fill=CRIMSON, rx=13)
            svg.text(954, cy + 5, gain_txt, size=13, color="#ffffff", weight="700", anchor="middle")
        else:
            svg.rect(918, cy - 12, 72, 24, fill=MIST, rx=12, stroke=RULE, sw=1)
            svg.text(954, cy + 5, gain_txt, size=12.5, color=MUTED, weight="600", anchor="middle")

    svg.save("paired_ablation_zh.svg" if chinese else "paired_ablation.svg")


def main() -> None:
    arm = suites_map("piper/robustness_report_v5.json")
    ball = suites_map("adroit/stage1_eval_report.json")
    pen = suites_map("adroit_pen/stage1_eval_report.json")
    rows = collect_matched_rows(arm, ball, pen)
    render_table(rows, chinese=False)
    render_table(rows, chinese=True)
    print(f"Saved {FIGURES_DIR / 'paired_ablation.svg'} and paired_ablation_zh.svg")


if __name__ == "__main__":
    main()
