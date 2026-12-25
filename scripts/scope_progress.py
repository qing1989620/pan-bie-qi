"""Regenerate a human-readable progress table from finished runs only."""

from pathlib import Path
import json
import numpy as np

D = Path("docs/results")


def refresh():
    s = [
        "# SkillRouter 与 DSR 双池复现实验",
        "",
        "表中仅列完成全部 75 题的实验。每格为百分比。两个池都完成后才计算均值。",
        "",
        "|方法|候选池|召回@5|找全@5|召回@10|找全@10|多技能召回@50|多技能找全@50|",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, label in [
        ("retrieve-{}", "SR-Emb"),
        ("dense-{}20", "SkillRouter 本地 Top20"),
        ("dense-{}50", "SR-Rank Top50"),
        ("dense-{}DSR", "DSR 公式复现"),
        ("fusion{}20", "融合检索 + SR-Rank Top20"),
        ("fusion{}50", "融合检索 + SR-Rank Top50"),
    ]:
        vals = []
        for tier in [""] if name.startswith("fusion") else ["hard", "easy"]:
            p = D / ("sr-" + name.format(tier) + ".json")
            if not p.exists():
                continue
            r = json.loads(p.read_bytes())
            assert len(r["ranks"]) == 75
            m = r["metrics"]
            vals.append(m["all5"] + m["all10"] + m.get("multi50", []))
            s.append(
                "|"
                + label
                + "|"
                + (tier or "hard")
                + "|"
                + "|".join(f"{x:.2f}" for x in vals[-1])
                + ("|" if len(vals[-1]) == 6 else "|—|—|")
            )
        if len(vals) == 2:
            s.append(
                "|"
                + label
                + "|双池均值|"
                + "|".join(f"{x:.2f}" for x in np.mean(vals, axis=0))
                + ("|" if len(vals[-1]) == 6 else "|—|—|")
            )
    s += [
        "",
        "融合检索采用 Fabric 已发布的候选排名和 SCOPE 词法排名。DSR 采用论文公式及官方 SkillRouter 权重，未取得 DSR 作者代码。Top50 逐项与 DSR 使用相同候选，故两者在 K=50 的召回与找全必然相同。",
        "",
        "本地模型按长度分批，重复输入复用向量，批次与数值精度可能影响同分排序。没有将官方记录的投票视为本地独立推理。",
    ]
    s.extend(["", "[双路融合与基线对比，含固定实验快照和统计区间](SCOPE-dual-analysis.md)"])
    (D.parent / "SCOPE-live.md").write_text("\n".join(s) + "\n", encoding="utf8")


if __name__ == "__main__":
    refresh()
