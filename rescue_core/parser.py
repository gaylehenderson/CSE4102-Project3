from __future__ import annotations
from pathlib import Path


MAP_DIR = Path(__file__).resolve().parents[1] / "maps"


def available_maps() -> list[str]:
    if not MAP_DIR.exists():
        return []
    return sorted(path.stem for path in MAP_DIR.glob("*.grid"))


def resolve_map_path(name: str | Path) -> Path:
    path = Path(name)
    if path.exists():
        return path
    if path.suffix != ".grid":
        path = path.with_suffix(".grid")
    candidate = MAP_DIR / path.name
    if candidate.exists():
        return candidate
    options = ", ".join(available_maps()) or "(none found)"
    raise FileNotFoundError(f"Unknown rescue map {name!r}. Available maps: {options}")
