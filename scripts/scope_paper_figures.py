"""Regenerate paper figures from the published scores and original editable diagram."""

import json, re
from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon
import numpy as np
import pymupdf as fitz
from matplotlib import font_manager

F = Path("docs/figures")
D = Path("docs/results")


def data(x):
    return json.loads((D / (x + ".json")).read_bytes())


mpl.rcParams.update(
    {
        "font.family": font_manager.FontProperties(
            fname="C:/Windows/Fonts/msyh.ttc"
        ).get_name(),
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.size": 8,
        "axes.unicode_minus": False,
    }
)
B, P, G, I, O = "#23566d", "#59336d", "#105948", "#142a35", "#b74b28"


def canvas(w, h):
    f = plt.figure(figsize=(w / 100, h / 100))
    a = f.add_axes([0, 0, 1, 1])
    a.set(xlim=(0, w), ylim=(h, 0))
    a.axis("off")
    return f, a


f, a = canvas(1560, 440)


def tx(x, y, s, c=I, size=15, b=False):
    a.text(
        x,
        y,
        s,
        ha="center",
        va="center",
        color=c,
        fontsize=size,
        fontweight="bold" if b else "normal",
    )


def box(x, y, w, h, s, c=B, fc="#e7f1f6", z=15):
    a.add_patch(Rectangle((x, y), w, h, fc=fc, ec=c, lw=1.5))
    if s:
        tx(x + w / 2, y + h / 2, s, "white" if fc == c else c, z, True)


def path(*xy, c=I):
    a.plot(*zip(*xy[:-1]), color=c, lw=1.45)
    a.annotate(
        "",
        xy[-1],
        xy[-2],
        arrowprops=dict(
            arrowstyle="-|>", color=c, lw=1.45, shrinkA=0, shrinkB=0, mutation_scale=12
        ),
    )


def title(x, w, s, c):
    a.add_patch(Polygon([(x, 8), (x + w, 8), (x + w - 15, 49), (x, 49)], fc=c))
    tx(x + w / 2 - 6, 28, s, "white", 17, True)


title(12, 590, "双路召回   /   SkillRouter Hard", B)
title(629, 374, "逐项重排   /   SR-Rank", P)
title(1031, 515, "融合与输出   /   SCOPE", G)
box(14, 151, 140, 91, "任务  q", B, B, 18)
tx(84, 275, "75 个任务", B, 14)
path((154, 196), (188, 196), (188, 112), (231, 112))
path((188, 196), (188, 267), (231, 267))
box(231, 77, 182, 70, "SR-Emb", B)
for j, col in enumerate(["#42bc77", "#23b5cf", "#8658b0", "#da5956"]):
    x = 455 + j * 15
    a.add_patch(
        Polygon([(x, 95), (x + 25, 75), (x + 25, 126), (x, 146)], fc=col, ec=I, lw=1)
    )
path((413, 112), (451, 112))
path((530, 112), (650, 112))
tx(587, 90, "前 50", B, 14)
tx(385, 173, "向量归一化 · 余弦相似度", B, 14)
box(231, 213, 181, 46, "Fabric 候选")
box(231, 279, 181, 46, "词法检索")
path((215, 267), (215, 236), (231, 236))
path((215, 267), (215, 302), (231, 302))
# stop the branch at the vertical split
a.add_patch(Rectangle((218, 261), 19, 12, fc="white", ec="none", zorder=6))
path((412, 236), (441, 236), (441, 267), (468, 267))
path((412, 302), (441, 302), (441, 267), (468, 267))
box(468, 231, 111, 72, r"$A_{60}$", B, "#d6eaf6", 18)
path((579, 267), (650, 267))
tx(614, 245, "前 50", B, 13)
for y, vals in [(112, [4, 1, 3, 2]), (267, [1, 4, 2, 3])]:
    box(650, y - 34, 161, 68, "SR-Rank", P, "#eee5f6")
    path((811, y), (851, y))
    for j, v in enumerate(vals):
        box(
            854 + j * 33,
            y - 19,
            32,
            38,
            r"$s_" + str(v) + "$",
            P,
            P if j == 0 else "#f3edf8",
            14,
        )
    path((986, y), (1031, y), (1031, 190), (1080, 190))
tx(819, 190, r"$q_i=\sigma(\ell_{\rm yes}-\ell_{\rm no})$", P, 16)
box(1080, 140, 157, 100, "", G, "#e5f2ed")
tx(1158, 168, "排名融合", G, 16, True)
tx(1158, 210, r"$A_{10}(s)$", G, 18)
path((1237, 190), (1301, 190))
tx(1418, 88, "排序后的技能", G, 16, True)
for i, s in enumerate(["1    首项技能", "2    次选技能", "k    第 k 项"]):
    box(1302, 113 + i * 54, 221, 44, s, G, G if i == 0 else "#e1f1ec", 15)
tx(1408, 302, "评测  k = 5, 10", G, 14)
a.add_patch(Rectangle((15, 350), 972, 74, fc="#faf8fc", ec=P, ls="--", lw=1.4))
tx(
    499,
    387,
    "独立对照    稠密前 50 项  →  查询残差投影  →  DPP 贪心选择  →  计算找全率",
    P,
    14,
    True,
)
tx(1269, 366, r"$A_c(s)=\sum_{\ell:s\in\ell}(c+r_{\ell}(s))^{-1}$", G, 17)
tx(1269, 406, "两次融合分别取 c = 60 和 10", G, 14)
from io import BytesIO

b = BytesIO()
f.savefig(b, format="pdf")
header = fitz.open(stream=b.getvalue(), filetype="pdf")
old = fitz.open(F / "scope-framework.pdf")
out = fitz.open()
p = out.new_page(width=1170, height=888)
p.show_pdf_page(fitz.Rect(0, 0, 1170, 330), header, 0)
p.show_pdf_page(fitz.Rect(0, 378, 1170, 888), old, 0)
p.draw_line((12, 355), (1158, 355), color=(0.15, 0.3, 0.4))
p.insert_text(
    (18, 349), "Agent   /   SCOPE", fontsize=14, fontname="hebo", color=(0.12, 0.3, 0.4)
)
out.save(F / "scope-dual.pdf")
p.get_pixmap(matrix=fitz.Matrix(0.85, 0.85)).save("tmp/paper-dual/new.png")
from xml.etree import ElementTree as ET

b = BytesIO()
f.savefig(b, format="svg")
ET.register_namespace("", "http://www.w3.org/2000/svg")
root = ET.fromstring(
    '<svg xmlns="http://www.w3.org/2000/svg" width="1560" height="1184" viewBox="0 0 1560 1184"><text x="24" y="466" font-size="20" fill="#23566d">Agent   /   SCOPE</text><path d="M16 474 H1544" stroke="#23566d"/></svg>'
)
for y, h, node in [
    (0, 440, ET.fromstring(b.getvalue())),
    (504, 680, ET.parse(F / "scope-framework.svg").getroot()),
]:
    node.attrib.update(y=str(y), height=str(h), width="1560")
    for child in node.iter():
        if y == 0:
            for k, val in list(child.attrib.items()):
                if k == "id":
                    child.set(k, "route-" + val)
                elif val.startswith("#") and k.endswith("href"):
                    child.set(k, "#route-" + val[1:])
                elif "url(#" in val:
                    child.set(k, val.replace("url(#", "url(#route-"))
    root.append(node)
ET.ElementTree(root).write(F / "scope-dual.svg", encoding="utf8", xml_declaration=True)
plt.close(f)


def save(f, name):
    f.savefig(F / (name + ".pdf"))
    f.savefig("tmp/paper-dual/" + name + ".png", dpi=150)
    plt.close(f)


s = data("sr-dual-official")["hard"]
f, a = plt.subplots(figsize=(3.32, 2.04))
f.subplots_adjust(left=0.13, right=0.98, bottom=0.18, top=0.76)
for i, (key, c, label) in enumerate(
    [("50", B, "稠密单路"), ("fusion50", P, "图与词法"), ("two-route", G, "双路融合")]
):
    vals = [round(75 * s[key]["all"]["FullCoverage@" + str(k)]) for k in (3, 5, 10)]
    bars = a.bar(np.arange(3) + (i - 1) * 0.26, vals, width=0.23, color=c, label=label)
    a.bar_label(bars, padding=1, fontsize=8)
a.set_xticks(range(3), ["前 3 项", "前 5 项", "前 10 项"])
a.set_ylim(0, 50)
a.set_yticks([0, 15, 30, 45])
a.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, 1.02),
    ncol=3,
    frameon=False,
    handlelength=1,
    columnspacing=1,
    fontsize=7.6,
)
a.spines[["top", "right", "left"]].set_visible(False)
a.grid(axis="y", alpha=0.18)
a.set_axisbelow(True)
a.tick_params(length=0, pad=4)
save(f, "scope-slots")
f, a = plt.subplots(figsize=(3.32, 1.91))
f.subplots_adjust(left=0.36, right=0.96, bottom=0.26, top=0.94)
a.axvline(0, color="#77838d", ls="--", lw=0.85)
x = data("sr-dual-paired")["all10"]
for j, (key, c) in enumerate(
    [("50_vs_20", B), ("DSR_vs_50", P), ("hard_hybrid_vs_50", G)]
):
    d = x[key]
    v = d["delta"][1]
    lo, hi = [row[1] for row in d["ci"]]
    a.errorbar(
        v, 2 - j, xerr=[[v - lo], [hi - v]], fmt="o", color=c, capsize=3, lw=1.55, ms=5
    )
    a.text(v, 2 - j + 0.18, f"{v:+.2f}", ha="center", color=c, fontsize=8)
a.set_yticks([2, 1, 0], ["扩大重排池", "残差 DPP", "双路融合"])
a.set_ylim(-0.4, 2.65)
a.set_xlim(-5, 18)
a.set_xticks([-5, 0, 5, 10, 15])
a.set_xlabel("前十找全率变化（百分点）", labelpad=2)
a.spines[["top", "left", "right"]].set_visible(False)
a.tick_params(length=0)
save(f, "scope-effects")
