"""Freeze an external-to-test transfer sample. No trainable component fitted on these rows."""

import hashlib, json, unicodedata
from pathlib import Path
from scope_board_replay import data
from scope_round3 import sha, write

D = Path("tmp/round8")


def norm(t):
    return " ".join(unicodedata.normalize("NFKC", t or "").casefold().split())


def fingerprint(text):
    return hashlib.sha256(norm(text).encode()).hexdigest()


def main(next_split=False, multi=False, hold=False, combo=False, clauses=False, repeat=False, protect=False, learned=False, mono=False):
    files = {
        D
        / "skills.part": "b4978863f6c36c1d42af4a779f86b8e5809b4709c353aa698ec494e3ed663a2b",
        Path(
            "tmp/boards/training.jsonl"
        ): "e1189e402c74d11ba57af3bbc60308cc4a9b51f29f2de265e541d0599067624c",
    }
    for f, h in files.items():
        assert sha(f) == h
    seen, docs, names, ids = set(), set(), set(), set()
    for n in ("SkillRet", "R3", "SRA"):
        d, q = data(n)
        seen.update(fingerprint(x[1]) for x in q)
        docs.update(fingerprint(x[3]) for x in d)
        names.update(norm(x[1]) for x in d)
        ids.update(x[0] for x in d)
        del d, q
    rows = [json.loads(t) for t in (D / "skills.part").read_bytes().splitlines()]
    eligible = {
        r["id"]
        for r in rows
        if r["id"] not in ids
        and norm(r["name"]) not in names
        and fingerprint(r["skill_md"]) not in docs
        and fingerprint(r["body"]) not in docs
    }
    assert len(rows) == len(set(r["id"] for r in rows)) == 10123
    queries = [
        json.loads(t)
        for t in Path("tmp/boards/training.jsonl").read_bytes().splitlines()
    ]
    assert len(queries) == 63259
    used = set()
    if next_split:
        first = D / "split.json"
        assert (
            sha(first)
            == "0f4d221593b94a718fe935f80afea6e070f45fc98d271fc0b820bbda53ebef0b"
        )
        for i in json.loads(first.read_bytes())["indices"]:
            seen.add(fingerprint(queries[i]["query"]))
            used.update(queries[i]["skill_ids"])
        if multi or hold:
            second = Path("tmp/round9/split.json")
            assert (
                sha(second)
                == "66907452fd9cd448a60fde3c6ba0de1513397fe5003e6126245aecc4fc73d568"
            )
            for i in json.loads(second.read_bytes())["indices"]:
                seen.add(fingerprint(queries[i]["query"]))
                used.update(queries[i]["skill_ids"])
        if hold:
            third = Path("tmp/round10/split.json")
            assert sha(third) == "ccf5c34c5e81f53739c5d2da84626f3cfe81283e4842b9f0f4f17fa2d7fb60f7"
            for i in json.loads(third.read_bytes())["indices"]:
                seen.add(fingerprint(queries[i]["query"]))
                used.update(queries[i]["skill_ids"])
            blocked = {fingerprint(r[k]) for r in rows if r["id"] in used
                       for k in ("skill_md", "body")}
            eligible -= {r["id"] for r in rows if any(fingerprint(r[k]) in blocked
                         for k in ("skill_md", "body"))}
        excluded = {norm(r["name"]) for r in rows if r["id"] in used}
        eligible -= {r["id"] for r in rows if norm(r["name"]) in excluded}
    prior = set()
    if combo:
        for n in ((8, 9, 10, 12, 13, 14, 15, 17, 19) if mono else (8, 9, 10, 12, 13, 14, 15, 17) if learned else (8, 9, 10, 12, 13, 14, 15) if protect else (8, 9, 10, 12, 13, 14) if repeat else (8, 9, 10, 12, 13) if clauses else (8, 9, 10, 12)):
            for i in json.loads(Path(f"tmp/round{n}/split.json").read_bytes())["indices"]:
                seen.add(fingerprint(queries[i]["query"]))
                prior.add(frozenset(queries[i]["skill_ids"]))
    pick = []
    for i in sorted(
        range(len(queries)), key=lambda j: fingerprint("scope8-v1/" + queries[j]["id"])
    ):
        q = queries[i]
        h = fingerprint(q["query"])
        g = set(q["skill_ids"])
        if combo and (len(g)<2 or frozenset(g) in prior):
            continue
        if multi and len(g) < 2:
            continue
        if not g or not g <= eligible or used & g or h in seen:
            continue
        pick.append(i)
        used.update(g)
        seen.add(h)
        if len(pick) == 1024:
            break
    if multi or hold or combo:
        pick = pick[: len(pick) // 8 * 8]
        assert pick
    else:
        assert len(pick) == 1024
    result = dict(
        sources={str(k.as_posix()): v for k, v in files.items()},
        eligible=len(eligible),
        distinct_positive_ids=sum(len(set(queries[i]["skill_ids"])) for i in pick),
        indices=pick,
        documents=len(rows),
        query_count=len(pick),
    )
    target = (
        Path("tmp/round21") if mono else Path("tmp/round19") if learned else Path("tmp/round17") if protect else Path("tmp/round15") if repeat else Path("tmp/round14") if clauses else Path("tmp/round13") if combo else Path("tmp/round12") if hold else Path("tmp/round10") if multi else Path("tmp/round9") if next_split else D
    ) / "split.json"
    if target.exists():
        assert json.loads(target.read_bytes()) == result
    else:
        write(target, result)
    print(sha(target), len(pick), len(used), len(eligible))


if __name__ == "__main__":
    import sys

    if "--mono" in sys.argv:
        main(combo=True,mono=True)
        sys.exit()
    if "--learned" in sys.argv:
        main(combo=True,learned=True)
        sys.exit()
    if "--protect" in sys.argv:
        main(combo=True, clauses=True, protect=True)
        sys.exit()
    if "--repeat" in sys.argv:
        main(combo=True, clauses=True, repeat=True)
        sys.exit()
    main(any(k in sys.argv for k in ("--next", "--multi", "--hold")), "--multi" in sys.argv, "--hold" in sys.argv, "--combo" in sys.argv or "--clauses" in sys.argv, "--clauses" in sys.argv)
