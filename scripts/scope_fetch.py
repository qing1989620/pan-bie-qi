"""Download pinned public assets. No model inference, no API keys required."""

import json
import shutil
import subprocess
from pathlib import Path
from huggingface_hub import hf_hub_download, HfApi

P = Path("tmp")
F = P / "fabric"
F.mkdir(exist_ok=True, parents=True)


def repo(slug, rev, dest):
    target = P / dest
    if not target.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--no-checkout",
                "https://github.com/" + slug + ".git",
                str(target),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(target), "checkout", "--detach", rev], check=True
        )
    if (
        subprocess.check_output(
            ["git", "-C", str(target), "rev-parse", "HEAD"], text=True
        ).strip()
        != rev
    ):
        raise RuntimeError(f"Unexpected revision in {target}")


repo(
    "zhengyanzhao1997/SkillRouter",
    "2f0c69fe6786bfee6312a1ab5d5f69abdc6bd245",
    "sr-official",
)
repo(
    "zjunlp/SkillNet-Fabric",
    "d82228c24bfe5d14032533000368666b2182e1ea",
    "fabric-source",
)
for part, sha in [
    ("Embedding", "c03c9bcee9fce92ab0262bb6dcf54d174a8ba558"),
    ("Reranker", "78986e1142d12857cfd85b8005e62902cd42d858"),
    ("data", "20a03920e7f08d76b67af367350d25ef4468198e"),
]:
    dataset = part == "data"
    name = "pipizhao/SkillRouter-" + ("Eval-Core" if dataset else part + "-0.6B")
    kind = "dataset" if dataset else "model"
    info = HfApi().repo_info(name, repo_type=kind, revision=sha, files_metadata=True)
    dst = P / ("sr-" + part)
    dst.mkdir(exist_ok=True)
    rows = []
    for item in info.siblings:
        f = item.rfilename
        if dataset and not (
            f in ("tasks.jsonl", "relevance.json") or f.endswith(".jsonl.gz")
        ):
            continue
        if not dataset and not f.endswith((".json", ".safetensors", ".txt", ".jinja")):
            continue
        hf_hub_download(name, f, revision=sha, repo_type=kind, local_dir=dst)
        rows.append(
            dict(
                rfilename=f,
                **({"lfs": {"sha256": item.lfs.sha256}} if item.lfs else {}),
            )
        )
    (dst / "meta.api").write_text(json.dumps(dict(sha=sha, siblings=rows)))


def fabric(path):
    return Path(
        hf_hub_download(
            "zjunlp/SkillNet-Fabric",
            path,
            revision="69c9c2d55d72d9bcc51778b273f2fb729ef31a6a",
            repo_type="dataset",
        )
    )


files = [
    "data/skillrouter/bench/" + f
    for f in ("manifest.json", "relevance.json", "tasks.jsonl")
]
files += [
    f"runs/skillrouter/main/skillfabric/gpt-5.6-terra/K{k}/run-0{i}/per_task_metrics.jsonl"
    for k in (5, 10)
    for i in (2, 3, 4)
]
for f in files:
    shutil.copyfile(fabric(f), F / f.replace("/", "_"))
for path in [
    "data/skillrouter/skills/skills.tar.zst",
    "runs/skillrouter/localization/inputs/candidates/candidates.tar.zst",
]:
    archive = fabric(path)
    subprocess.run(["tar", "-xf", str(archive), "-C", str(F)], check=True)
