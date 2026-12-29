"""
Text records
============
The line-based text files that robotics datasets mostly come as: one record per
line, fields separated by whitespace, ``#`` starting a comment.
"""
# src/slamkit/datasets/records.py

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

__all__ = [
    "Record",
    "RecordFile",
]


@dataclass(frozen=True, slots=True)
class Record:
    """The fields of one line, remembering where they came from for error messages."""

    path: Path
    line: int
    fields: tuple[str, ...]

    def numbers(self, start: int, count: int) -> tuple[float, ...]:
        """``count`` numbers from field ``start``, which must end the record."""
        if len(self.fields) != start + count:
            raise self.error(
                f"expected {start + count} fields, found {len(self.fields)}"
            )
        try:
            return tuple(float(field) for field in self.fields[start:])
        except ValueError as error:
            raise self.error(str(error)) from error

    def error(self, message: str) -> ValueError:
        return ValueError(f"{self.path}:{self.line}: {message}")


class RecordFile:
    """The records of a file, skipping blank lines and comments."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def __iter__(self) -> Iterator[Record]:
        with self._path.open(encoding="utf-8") as lines:
            for number, line in enumerate(lines, start=1):
                fields = line.partition("#")[0].split()
                if fields:
                    yield Record(self._path, number, tuple(fields))

    def table(self, columns: int) -> npt.NDArray[np.float64]:
        """A purely numeric file as an array of shape ``(rows, columns)``."""
        rows = [record.numbers(0, columns) for record in self]
        return np.asarray(rows, dtype=np.float64).reshape(len(rows), columns)
