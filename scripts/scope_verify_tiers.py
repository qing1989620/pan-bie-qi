import gzip, json, hashlib
from pathlib import Path

p = Path("tmp/sr-data")
meta = json.loads((p / "meta.api").read_bytes())


def signature(x):
    return hashlib.sha256(
        json.dumps(
            [x.get(k) for k in ("name", "description", "body")], ensure_ascii=False
        ).encode()
    ).digest()


def scan(tier):
    a = {}
    for x in sorted(meta["siblings"], key=lambda x: x["rfilename"]):
        if not x["rfilename"].startswith(tier + "/") or not x["rfilename"].endswith(
            ".gz"
        ):
            continue
        f = p / x["rfilename"]
        if not f.exists():
            raise FileNotFoundError(f)
        assert hashlib.sha256(f.read_bytes()).hexdigest() == x["lfs"]["sha256"]
        with gzip.open(f) as fp:
            for line in fp:
                row = json.loads(line)
                a[row["skill_id"]] = signature(row)
    return a


easy = scan("easy")
hard = scan("hard")
print(len(easy), len(hard), len(set(easy) - set(hard)))
assert len(easy) == 78361 and len(hard) == 79141
assert all(hard.get(k) == v for k, v in easy.items())
(p / "tiers.json").write_text(
    json.dumps({"easy": list(easy), "hard": list(hard), "revision": meta["sha"]})
)
print(meta["sha"], "verified", flush=True)
