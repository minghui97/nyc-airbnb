"""Keep W&B as the primary interface. Mirror inputs locally for serial offline runs."""
import hashlib
import json
import os
from pathlib import Path
import shutil

import wandb


def folder(name):
    root = Path(os.environ["STORE"])
    if not root.is_absolute():
        raise ValueError("Choose an absolute STORE outside the repository")
    return root / name


def trace(run, **fields):
    with folder("events.jsonl").open("a") as output:
        print(json.dumps(dict(job=run.job_type, run=run.id, **fields)), file=output)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(run, artifact, path):
    run.log_artifact(artifact)
    if not run.offline:
        artifact.wait()
        return
    path = Path(path)
    name = artifact.name
    parent = folder(name)
    parent.mkdir(parents=True, exist_ok=True)
    version = run.id
    target = parent / version
    if path.is_dir():
        shutil.copytree(path, target)
        checksum = sha(target / "model.pkl")
    else:
        target.mkdir()
        shutil.copyfile(path, target / name)
        checksum = sha(target / name)
    (parent / "latest").write_text(version)
    trace(run, output=f"{name}:{version}", sha256=checksum, manifest=artifact.digest)


def log_artifact(artifact_name, artifact_type, artifact_description, filename, wandb_run):
    artifact = wandb.Artifact(artifact_name, type=artifact_type, description=artifact_description)
    artifact.add_file(filename, name=artifact_name)
    publish(wandb_run, artifact, filename)


def fetch(run, ref, *, model=False):
    if not run.offline:
        artifact = run.use_artifact(ref)
        return artifact.download() if model else artifact.file()
    name, alias = ref.rsplit(":", 1)
    parent = folder(name)
    version = (parent / alias).read_text().strip()
    target = parent / version
    trace(run, input=f"{name}:{version}", sha256=sha(target / ("model.pkl" if model else name)))
    return str(target if model else target / name)
