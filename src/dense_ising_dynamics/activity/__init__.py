"""Streaming baseline flip collection and its sparse artifact reader."""

from .artifacts import iter_flip_chunks, read_observation
from .config import RunConfig, parse_args

__all__ = ["RunConfig", "iter_flip_chunks", "parse_args", "read_observation"]
