"""Shared filesystem and subprocess utilities for external paper repositories."""
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def dataset_path(name):
    import yaml

    config = yaml.safe_load((ROOT / "configs/dataset.yaml").read_text(encoding="utf-8"))
    return ROOT / config["datasets"][name]["root"]


def run_job(repo, command, log, *, dry_run, environment=None, required=(), destinations=()):
    """Log exactly one upstream command. Previews never touch the output tree."""
    env = environment or {}
    record = dict(cwd=str(repo), point=log.parent.name, command=command, environment=env)
    print(json.dumps(record, ensure_ascii=False), flush=True)
    if dry_run:
        return
    if not repo.is_dir():
        raise FileNotFoundError(repo)
    for path in required:
        if not path.exists():
            raise FileNotFoundError(path)
    for path in destinations:
        if path.exists() and (not path.is_dir() or any(path.iterdir())):
            raise FileExistsError(path)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
        handle.flush()
        for path in destinations:
            path.mkdir(parents=True, exist_ok=True)
        subprocess.run(command, cwd=repo, env={**os.environ, **env}, check=True,
                       stdout=handle, stderr=subprocess.STDOUT)
