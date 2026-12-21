"""Rebuild the README's strictly controlled paired controller ablation tables from archived reports.

Run with Python 3.10+ from any directory. Every row compares direct policy execution (K=1)
against latent MPC (K=20) at the exact same checkpoint, environment, and evaluation seeds.
See docs/comparisons.md for full protocols.
"""
from html import escape
import json
from pathlib import Path

MEDIA = Path(__file__).resolve().parent / "media"
NAVY, TEXT = "#142B40", "#243E53"
LINE = "#C1D0DC"


def load(name):
    return json.loads((MEDIA / name).read_text(encoding="utf-8"))


def suites(name):
    return {row["suite"]: row for row in load(name)["suites"]}


class Figure:
    def __init__(self, title, desc, height):
        self.height = height
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}" '
            f'viewBox="0 0 1120 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(desc)}</desc>',
            '<style>text{font-family:Arial,"Liberation Sans",sans-serif}'
            '.title{font-family:"Times New Roman","Liberation Serif",serif}</style>',
        ]
        self.rect(0, 0, 1120, height, "white")
        self.line(20, 8, 1100, 8, NAVY, 2)
        self.line(20, height - 9, 1100, height - 9, NAVY, 2)

    def label(self, x, y, val, size=19, color=TEXT, bold=False, anchor="start", title=False):
        attrs = (' font-weight="bold"' if bold else '') + (' class="title"' if title else '')
        self.lines.append(
            f'<text x="{x:g}" y="{y:g}" text-anchor="{anchor}" fill="{color}" '
            f'font-size="{size:g}"{attrs}>{escape(str(val))}</text>'
        )

    def rect(self, x, y, w, h, color):
        self.lines.append(
            f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" fill="{color}"/>'
        )

    def line(self, x1, y1, x2, y2, color=LINE, width=1, dash=""):
        extra = f' stroke-dasharray="{dash}"' if dash else ''
        self.lines.append(
            f'<path d="M{x1:g} {y1:g}L{x2:g} {y2:g}" stroke="{color}" '
            f'stroke-width="{width:g}"{extra}/>'
        )

    def save(self, name):
        (MEDIA / name).write_text("\n".join(self.lines + ["</svg>", ""]), encoding="utf-8")


def matched_outcomes(arm, ball, pen):
    """Join the policy and MPC logs by seed before counting exclusive successes."""
    rows = []
    for task, condition, data, key1, key2, metric in [
        ("PiPER", "Full DR", arm, "full_dr_policy_only", "full_dr_mpc", "success"),
        ("Adroit Relocate", "Nominal", ball, "policy_only_clean", "jepa_mpc_clean", "success"),
        ("Adroit Relocate", "Visual DR", ball, "policy_only_dr", "jepa_mpc_dr", "success"),
        ("Adroit Pen", "Nominal", pen, "policy_only_clean", "jepa_mpc_clean", "dapg20_success"),
        ("Adroit Pen", "Visual DR", pen, "policy_only_dr", "jepa_mpc_dr", "dapg20_success"),
    ]:
        policy, mpc = [
            {ep["seed"]: ep[metric] for ep in data[key]["per_episode"]}
            for key in (key1, key2)
        ]
        if any(len(data[k]["per_episode"]) != 20 for k in (key1, key2)):
            raise ValueError(f"{task} {condition} requires twenty episodes per controller")
        if policy.keys() != mpc.keys() or len(mpc) != 20:
            raise ValueError(f"{task} {condition} requires twenty matched pairs")
        direct = {s for s in policy if policy[s]}
        planned = {s for s in mpc if mpc[s]}
        n = len(policy)
        a, b = len(direct), len(planned)
        gain = 100 * (b - a) / n
        rows.append(
            (
                task,
                condition,
                f"{a}/{n} ({a / n:.0%})",
                f"{b}/{n} ({b / n:.0%})",
                len(direct - planned),
                len(planned - direct),
                f"{gain:+.0f}" if gain else "0",
            )
        )

    ablation_table(rows, chinese=False)
    ablation_table(rows, chinese=True)


def ablation_table(rows, chinese):
    """Use three SVG rules so the table keeps its typography on GitHub."""
    if chinese:
        title = "潜空间 MPC 消融实验"
        desc = "每组使用相同的 20 个种子，比较纯策略与 MPC 的成功率。变化以百分点计。"
        headings = ("任务", "条件", "纯策略 (K=1)", "MPC (K=20)", "仅纯策略成功", "仅 MPC 成功", "变化 (百分点)")
        labels = {
            "PiPER": "PiPER 摆放",
            "Adroit Relocate": "Adroit 搬球",
            "Adroit Pen": "Adroit 转笔",
            "Full DR": "全量 DR",
            "Nominal": "标称环境",
            "Visual DR": "视觉 DR",
        }
    else:
        title = "Latent MPC ablation"
        desc = "Policy and MPC success on 20 matched trials per condition. Change is in percentage points."
        headings = ("Task", "Condition", "Policy (K=1)", "MPC (K=20)", "Policy only", "MPC only", "Change (pp)")
        labels = {}

    table = Figure(title, desc, 72 + 46 * len(rows))
    table.line(20, 58, 1100, 58, NAVY, 1)
    columns = (32, 202, 394, 567, 732, 878, 1026)
    for col, (x, name) in enumerate(zip(columns, headings)):
        table.label(x, 41, name, 21, NAVY, True, "start" if col < 2 else "middle", title=True)
    for i, row in enumerate(rows):
        for col, (x, value) in enumerate(zip(columns, row)):
            emphasis = col == 6 and value != "0"
            table.label(
                x,
                90 + 46 * i,
                labels.get(value, value),
                23,
                NAVY,
                emphasis,
                "start" if col < 2 else "middle",
                title=True,
            )
    table.save("paired_outcomes_zh.svg" if chinese else "paired_outcomes.svg")


if __name__ == "__main__":
    arm = suites("robustness_report_v5.json")
    ball = suites("adroit/stage1_eval_report.json")
    pen = suites("adroit_pen/stage1_eval_report.json")
    matched_outcomes(arm, ball, pen)
