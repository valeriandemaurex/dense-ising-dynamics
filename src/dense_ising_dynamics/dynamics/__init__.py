"""Dense baseline spin-memory dynamics with Euler integration and optional traces."""

from ._flips import FlipRecording, FlipSink
from ._integrators import AdaptiveEuler, ForwardEuler
from ._model import BaselineSpinMemory, derivatives
from ._recording import Recording, TraceHistory
from ._search import SearchProgress, SearchResult, search
from ._simulation import SimulationResult, simulate

__all__ = [
    "AdaptiveEuler",
    "BaselineSpinMemory",
    "FlipRecording",
    "FlipSink",
    "ForwardEuler",
    "Recording",
    "SearchProgress",
    "SearchResult",
    "SimulationResult",
    "TraceHistory",
    "derivatives",
    "search",
    "simulate",
]
