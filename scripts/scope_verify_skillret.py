"""Verify the local SkillRet test files and scoring labels against v1.1-review offline."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

# https://huggingface.co/api/datasets/anonymous-ed-benchmark/SKILLRET/revision/v1.1-review?blobs=true
revision = "2952a620e1ed7cd7037934d96ac918f44da03e1e"
expected = {
    "qrels": "32128b17f571508d2148c5b5349f7aa1a1778a27",
    "queries": "98ba259ea3308ebf845159cc6cf388d75b3e8f89",
    "skills": "1960453e422e4ba01977197580934ca3c02b2ac302dfa9c0d074707d961b7c81",
}
root = Path("tmp/boards")
for name, digest in expected.items():
    data = (root / (name + ".jsonl")).read_bytes()
    actual = (hashlib.sha256(data) if name == "skills" else
              hashlib.sha1(f"blob {len(data)}\0".encode() + data)).hexdigest()
    if actual != digest:
        raise ValueError(name)
    del data

gold = defaultdict(set)
for line in (root / "qrels.jsonl").read_bytes().splitlines():
    r = json.loads(line)
    assert r["relevance"] == 1
    gold[r["query_id"]].add(r["skill_id"])
rows = json.loads((root / "SkillRet.json").read_bytes())
assert len(rows) == len(gold) == len({r["key"] for r in rows}) == 4392
assert all(gold[r["key"]] == set(r["gold"]) for r in rows)
assert sum(map(len, gold.values())) == 7187
with (root / "skills.jsonl").open("rb") as stream:
    ids = {json.loads(line)["id"] for line in stream}
assert len(ids) == 6006 and ids == set(np.load("tmp/round1/SkillRet.npz")["ids"])
print(revision, len(ids), len(rows), sum(map(len, gold.values())))
