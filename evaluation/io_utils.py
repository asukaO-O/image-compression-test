"""Project paths and output files. Keep imports light for isolated codec environments."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ExperimentFiles:
    """Standard layout for one codec quality point."""

    def __init__(self, directory: Path):
        self.streams = directory / "bitstreams"
        self.reconstructions = directory / "reconstructions"
        self.metadata = directory / "metadata"
        for folder in (self.streams, self.reconstructions, self.metadata):
            folder.mkdir(parents=True, exist_ok=True)

    def paths(self, stem: str) -> tuple[Path, Path, Path]:
        return (self.streams / f"{stem}.bin", self.reconstructions / f"{stem}.png",
                self.metadata / f"{stem}.json")


def resolve_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def relative_path(path: Path) -> str:
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def dataset_configs():
    import yaml

    config = PROJECT_ROOT / "configs/dataset.yaml"
    return yaml.safe_load(config.read_text(encoding="utf-8"))["datasets"]


def dataset_path(value: str, *, config_only=False) -> Path:
    if not config_only:
        candidate = resolve_path(value)
        if candidate.is_dir():
            return candidate.resolve()
    datasets = dataset_configs()
    if value not in datasets:
        raise FileNotFoundError(f"Dataset not found as path or config key: {value}")
    return resolve_path(datasets[value]["root"]).resolve()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8")
    temporary = Path(handle.name)
    try:
        with handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
