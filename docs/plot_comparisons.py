"""Rebuild the README's comparison charts and ablation table from the archived reports.

Run with Python 3.10+ from any directory. The literature data below are transcribed
from the original tables. See comparisons.md for protocols and source links.
"""
from html import escape
import json
from pathlib import Path

MEDIA = Path(__file__).resolve().parent / "media"
NAVY, TEXT, MUTED = "#142B40", "#243E53", "#465F74"
BLUE, TEAL, GOLD = "#35699C", "#13746C", "#AC561D"
LINE, FAINT, TINT = "#C1D0DC", "#E7EEF4", "#E9F5F2"

# Shang et al., Theia, Table 12. Columns are Pen and Relocate (mean, ± value).
# Keep model names as printed, including "sp" for spatial features.
THEIA = [
    ("CLIP-L",    (73.33, 8.33), (37.33, 6.11)),
    ("DINOv2-S",  (77.33, 4.62), (36.00, 4.00)),
    ("MVP-L-sp",  (77.33, 12.22), (26.67, 11.55)),
    ("R3M",       (73.33, 2.31), (58.67, 4.62)),
    ("Theia-B",   (78.67, 2.31), (46.67, 2.31)),
    ("Theia-S",   (81.33, 2.31), (50.67, 6.11)),
    ("VC-1-L-sp", (68.00, 0.00), (24.00, 8.00)),
]
# Ze et al., 3D Diffusion Policy, Table II, Adroit Pen success (%).
DP3 = [
    ("BCRNN", 9, 3), ("BCRNN+3D", 8, 1), ("IBC", 9, 2),
    ("IBC+3D", 10, 1), ("Diffusion Policy", 25, 4), ("DP3", 43, 6),
]
# Tarasov et al., ReBRAC, Table 4, pen-expert. Missing dispersions are not zeros.
REBRAC = [
    ("BC", 85.1, None), ("CQL", 107.0, None), ("IQL", 133.6, 16.0),
    ("SAC-RND", 45.4, 22.9), ("TD3+BC", 146.0, 7.3), ("ReBRAC", 154.1, 5.4),
]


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
        self.line(20, height-9, 1100, height-9, NAVY, 2)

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

    def scale(self, x, y, w, bottom, ticks):
        for tick in ticks:
            pos = x + w * tick / ticks[-1]
            self.label(pos, y, tick, 16.5, MUTED, anchor="middle")
            self.line(pos, y+8, pos, bottom, LINE if not tick else FAINT, 1.4)

    def bar(self, x, y, w, score, spread, limit, color, end, digits=1):
        unit = w / limit
        stop = x + score * unit
        self.rect(x, y-7, stop-x, 14, color)
        val = f"{score:.{digits}f}"
        if spread is not None:
            left, right = stop - spread*unit, stop + spread*unit
            self.line(left, y, right, y, NAVY, 2)
            for edge in (left, right):
                self.line(edge, y-5, edge, y+5, NAVY, 2)
            val += f" ± {spread:.{digits}f}"
        self.label(end, y+6.5, val, 18, NAVY, color == TEAL, "end")

    def save(self, name):
        (MEDIA / name).write_text("\n".join(self.lines + ["</svg>", ""]), encoding="utf-8")


def visual_scores(pen, ball):
    fig = Figure("Visual imitation on Adroit", "Theia Table 12 and independent nominal DINO-JEPA runs. "
                 "Each column shows success percentages under the corresponding study protocol.", 534)
    fig.label(23, 45, "Adroit visual imitation", 31, NAVY, True, title=True)
    fig.label(1096, 42, "Success rate (%)   /   Separate evaluation protocols", 19, MUTED, anchor="end")
    fig.line(20, 61, 1100, 61)
    fig.label(26, 92, "Visual encoder", 20, TEXT, True)
    for x, title in [(256, "Pen reorientation"), (693, "Ball relocation")]:
        fig.label(x, 92, title, 22, NAVY, True, title=True)
        fig.scale(x, 118, 274, 368, [0, 25, 50, 75, 100])
    fig.line(675, 76, 675, 368)
    fig.label(26, 119, "CortexBench  ·  75 runs", 17, MUTED)
    for i, (model, pen_row, ball_row) in enumerate(THEIA):
        y = 144 + i*35
        fig.label(26, y+7, model, 19.5)
        for x, (value, spread) in [(256, pen_row), (693, ball_row)]:
            fig.bar(x, y, 274, value, spread, 100, BLUE, x+403, 2)
    fig.rect(20, 380, 1080, 102, TINT)
    fig.label(26, 405, "DINO-JEPA   /   Nominal simulation, 20 episodes per task", 19, TEAL, True)
    for i, (name, key) in enumerate([("Policy", "policy_only_clean"), ("Latent MPC", "jepa_mpc_clean")]):
        y = 431 + 33*i
        fig.label(26, y+6, name, 19, NAVY)
        for x, row, metric in [(256, pen[key], "dapg20_sr"), (693, ball[key], "success_rate")]:
            fig.rect(x, y-7, 274, 14, "#CDDFDE")
            pct = 100 * row[metric]
            fig.bar(x, y, 274, pct, None, 100, TEAL, x+365, 0)
            fig.label(x+366, y+6, "%", 18, NAVY, True)
    fig.label(26, 511, "Shang et al., Theia, Table 12. Whiskers show the published ± values. Local rates use one checkpoint per task.", 17, MUTED)
    fig.save("adroit_visual_comparison.svg")


def pen_scores(pen, stress):
    fig = Figure("Adroit Pen across three protocols", "Success percentages on the left and D4RL normalized "
                 "returns on the right. The local runs use dual RGB views and joint angles.", 541)
    fig.label(24, 45, "Adroit Pen", 31, NAVY, True, title=True)
    fig.label(1096, 42, "Different inputs, demonstrations and evaluation rules", 19, MUTED, anchor="end")
    fig.line(20, 61, 1100, 61)
    fig.line(567, 78, 567, 370)
    for x, head, desc, source, ticks, precision in [
        (25, "Success rate (%)", "DP3, Table II   /   10 demonstrations", DP3, [0, 25, 50, 75, 100], 0),
        (588, "D4RL normalized return", "ReBRAC, Table 4   /   State observations", REBRAC, [0, 45, 90, 135, 180], 1),
    ]:
        fig.label(x, 94, head, 25, NAVY, True, title=True)
        fig.label(x, 120, desc, 18, MUTED)
        left, width = x+158, 236
        fig.scale(left, 152, width, 370, ticks)
        for i, (method, value, sd) in enumerate(source):
            y = 177 + i*36
            fig.label(x, y+6, method, 18.6)
            fig.bar(left, y, width, value, sd, ticks[-1], BLUE, x+506, precision)
    fig.line(746 + 236*100/180, 160, 746 + 236*100/180, 370, GOLD, 1.7, "4 4")
    fig.rect(20, 384, 1080, 107, TINT)
    fig.label(26, 410, "DINO-JEPA   /   Two RGB views and joint angles", 19, TEAL, True)
    fig.label(1092, 410, "MPC   ·   One checkpoint", 18, TEAL, True, "end")
    for i, (label, row) in enumerate([("Nominal", pen["jepa_mpc_clean"]),
                                      ("Visual DR", stress["verify_50_seed_dr10_mpc"])]):
        y = 438 + 34*i
        n = row.get("episodes", row.get("n_episodes"))
        fig.label(26, y+6, f"{label} ({n})", 18.4, NAVY)
        for x, value, lim, prec in [(183, row["dapg20_sr"]*100, 100, 0),
                                    (746, row["d4rl_normalized_score"], 180, 1)]:
            fig.rect(x, y-7, 236, 14, "#CDDFDE")
            fig.bar(x, y, 236, value, None, lim, TEAL, x+345, prec)
        fig.label(528, y+6, "%", 18, NAVY, True)
        fig.label(588, y+6, label, 18.4, NAVY)
    fig.label(25, 517, "Whiskers reproduce reported variation where available. The dashed line marks the D4RL reference of 100.", 17.6, MUTED)
    fig.save("pen_public_comparison.svg")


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
        policy, mpc = [{ep["seed"]: ep[metric] for ep in data[key]["per_episode"]}
                       for key in (key1, key2)]
        if any(len(data[k]["per_episode"]) != 20 for k in (key1, key2)):
            raise ValueError(f"{task} {condition} requires twenty episodes per controller")
        if policy.keys() != mpc.keys() or len(mpc) != 20:
            raise ValueError(f"{task} {condition} requires twenty matched pairs")
        direct = {s for s in policy if policy[s]}
        planned = {s for s in mpc if mpc[s]}
        n = len(policy)
        a, b = len(direct), len(planned)
        gain = 100 * (b - a) / n
        rows.append((task, condition, f"{a}/{n} ({a/n:.0%})", f"{b}/{n} ({b/n:.0%})",
                     len(direct - planned), len(planned - direct), f"{gain:+.0f}" if gain else "0"))

    ablation_table(rows, chinese=False)
    ablation_table(rows, chinese=True)


def ablation_table(rows, chinese):
    """Use three SVG rules so the table keeps its typography on GitHub."""
    if chinese:
        title = "潜空间 MPC 消融实验"
        desc = "每组使用相同的 20 个种子，比较纯策略与 MPC 的成功率。变化以百分点计。"
        headings = ("任务", "条件", "纯策略 (K=1)", "MPC (K=20)", "仅纯策略成功", "仅 MPC 成功", "变化 (百分点)")
        labels = {"PiPER": "PiPER 摆放", "Adroit Relocate": "Adroit 搬球", "Adroit Pen": "Adroit 转笔",
                  "Full DR": "全量 DR", "Nominal": "标称环境", "Visual DR": "视觉 DR"}
    else:
        title = "Latent MPC ablation"
        desc = "Policy and MPC success on 20 matched trials per condition. Change is in percentage points."
        headings = ("Task", "Condition", "Policy (K=1)", "MPC (K=20)", "Policy only", "MPC only", "Change (pp)")
        labels = {}

    table = Figure(title, desc, 72 + 46 * len(rows))
    # Figure supplies the two outer rules. Only the header needs an inner rule.
    table.line(20, 58, 1100, 58, NAVY, 1)
    columns = (32, 202, 394, 567, 732, 878, 1026)
    for col, (x, name) in enumerate(zip(columns, headings)):
        table.label(x, 41, name, 21, NAVY, True, "start" if col < 2 else "middle", title=True)
    for i, row in enumerate(rows):
        for col, (x, value) in enumerate(zip(columns, row)):
            emphasis = col == 6 and value != "0"
            table.label(x, 90 + 46*i, labels.get(value, value), 23, NAVY, emphasis,
                        "start" if col < 2 else "middle", title=True)
    table.save("paired_outcomes_zh.svg" if chinese else "paired_outcomes.svg")


if __name__ == "__main__":
    arm = suites("robustness_report_v5.json")
    ball = suites("adroit/stage1_eval_report.json")
    pen = suites("adroit_pen/stage1_eval_report.json")
    matched_outcomes(arm, ball, pen)
    visual_scores(pen, ball)
    pen_scores(pen, load("adroit_pen/stress_test_report.json"))
