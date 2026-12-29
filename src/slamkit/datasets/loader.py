"""
Dataset loaders
===============
A loader turns one recording on disk into the ``Dataset`` that simulators also
produce, so estimators cannot tell the two apart.
"""
# src/slamkit/datasets/loader.py

from abc import ABC, abstractmethod

from slamkit.core.spaces import Space
from slamkit.motion.controls import Control
from slamkit.pipeline.dataset import Dataset

__all__ = [
    "DatasetLoader",
]


class DatasetLoader[S: Space, C: Control](ABC):
    """Reads one recording. What to read, and how, is given to the constructor."""

    @abstractmethod
    def load(self) -> Dataset[S, C]:
        """The recording as steps of control and observations."""
