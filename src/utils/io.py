import json
import pickle
from pathlib import Path
from typing import Any
import yaml


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if it does not already exist."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    with open(Path(path), "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def save_json(data: Any, path: str | Path, indent: int = 2) -> None:
    """Save data as formatted JSON."""
    target = Path(path)
    ensure_dir(target.parent)
    with open(target, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, ensure_ascii=False)


def load_json(path: str | Path) -> Any:
    """Load data from a JSON file."""
    with open(Path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def save_pickle(obj: Any, path: str | Path) -> None:
    """Serialize an object to a pickle file."""
    target = Path(path)
    ensure_dir(target.parent)
    with open(target, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: str | Path) -> Any:
    """Load a pickled object from disk."""
    with open(Path(path), "rb") as f:
        return pickle.load(f)