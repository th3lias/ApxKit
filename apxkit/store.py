"""
Storage of finished results, so that nothing is computed twice.

Every result is one small JSON file whose name is a hash of the complete configuration that led
to it: method with all parameters, dimension, scale, function family, seeds, test points, ...
Changing any of these leads to a new file, and an interrupted experiment continues where it
stopped.

Plain files are preferred over a database: many cluster jobs can write at the same time, results
from different machines are merged by copying the files into one folder, and they can be read and
deleted by hand.
"""

import dataclasses
import hashlib
import json
import os
from pathlib import Path


def describe(value):
    """Turn (nested) dataclasses into plain JSON data that identifies them completely."""
    if dataclasses.is_dataclass(value):
        fields = {f.name: describe(getattr(value, f.name)) for f in dataclasses.fields(value)}
        return {"type": type(value).__name__, **fields}
    if isinstance(value, (list, tuple)):
        return [describe(item) for item in value]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"cannot describe {value!r}")


class ResultStore:
    """Dictionary on disk from configurations to results."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)

    def path(self, config: dict) -> Path:
        text = json.dumps(config, sort_keys=True, separators=(",", ":"))
        key = hashlib.sha256(text.encode()).hexdigest()[:32]
        return self.directory / key[:2] / f"{key}.json"

    def load(self, config: dict) -> dict | None:
        """The stored record for this configuration, or None."""
        try:
            return json.loads(self.path(config).read_text(encoding="utf8"))
        except FileNotFoundError:
            return None

    def save(self, config: dict, result: dict, info: dict) -> None:
        """
        :param result: the reproducible outcome
        :param info: anything else that is worth knowing, such as run times
        """
        record = {"config": config, "result": result, "info": info}
        write_atomically(self.path(config), json.dumps(record, indent=1))


def write_atomically(path: Path, text: str) -> None:
    """A reader (or a second job) never sees a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text, encoding="utf8", newline="\n")
    os.replace(temporary, path)
