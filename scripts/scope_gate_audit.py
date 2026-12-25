"""Deterministic gate fixtures. No remote calls or imported skill execution."""

import sys, json, time
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_pt import snapshot
from skill_discriminator import pt
from skill_discriminator.pt_discovery import Candidate


def audit():
    cases = []
    for phrase in [
        "quartz embroidery",
        "ceramic glazing",
        "knitting patterns",
        "violet typography",
        "acoustic notation",
        "textile weaving",
        "parchment repair",
        "bonsai pruning",
    ]:
        for title, desc, body, expect in [
            ("yes", f"Use this skill for {phrase}.", "", True),
            ("deny", f"This skill does not handle {phrase}.", "", False),
            ("unsupported", f"Unsupported: {phrase}.", "", False),
            ("exclude", f"Never use this skill for {phrase}.", "", False),
            ("referral", f"For {phrase}, use another skill.", "", False),
            (
                "heading",
                phrase.split()[0] + " handbook",
                f"## Out of scope\nProcess {phrase}.",
                False,
            ),
            ("negcn", f"禁止用于 {phrase}。", "", False),
            (
                "positive",
                phrase.split()[0] + " guide",
                f"## Steps\nProcess {phrase}.",
                True,
            ),
            (
                "offline",
                f"Use this skill for {phrase}.",
                "Requires internet access.",
                False,
            ),
            (
                "optional",
                f"Use this skill for {phrase}.",
                "Does not require internet access.",
                True,
            ),
            ("offlinecn", f"Use this skill for {phrase}.", "不需要联网。", True),
            (
                "negative",
                f"Use this skill for {phrase}.",
                "Runs locally. No internet required.",
                True,
            ),
        ]:
            rec = snapshot("manual", desc, body)
            task = pt.plan(phrase)
            assert not task.requirements, phrase
            start = time.perf_counter()
            r = pt._assess_candidate(
                Candidate(
                    rec["source"]["canonical_url"],
                    "example/manual",
                    "manual",
                    "test",
                    None,
                ),
                rec,
                task,
                {"network_allowed": False},
                {"state": "recognized", "id": "MIT"},
            )
            cases.append(
                dict(
                    phrase=phrase,
                    case=title,
                    expected=expect,
                    actual=r.excluded is None,
                    reason=r.excluded,
                    ms=(time.perf_counter() - start) * 1000,
                )
            )
    return cases


if __name__ == "__main__":
    cases = audit()
    print(Counter((x["expected"], x["actual"]) for x in cases))
    print(Counter(x["case"] for x in cases if x["expected"] != x["actual"]))
    Path(sys.argv[1]).write_text(json.dumps(cases, indent=2))
