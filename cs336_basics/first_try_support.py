"""Helper utilities for logging, result persistence, and profiling support."""

from __future__ import annotations

import json
import logging
import pstats
from io import StringIO
from pathlib import Path
from typing import Dict, List, Tuple

import cProfile

LOGGER = logging.getLogger("first_try")


def setup_logging(log_file: Path) -> None:
    """Configure logging for monitoring BPE progress."""
    if LOGGER.handlers:
        return

    LOGGER.setLevel(logging.DEBUG)
    LOGGER.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s %(levelname)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)

    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)

    LOGGER.addHandler(stream_handler)
    LOGGER.addHandler(file_handler)


def save_results(output_path: Path, vocab: Dict[int, bytes], merges: List[Tuple[bytes, bytes]]) -> None:
    """Persist BPE training results to disk with byte-safe serialization."""
    serializable_vocab = {str(idx): list(token) for idx, token in vocab.items()}
    serializable_merges = [[list(left), list(right)] for left, right in merges]

    payload = {
        "vocab_size": len(vocab),
        "merge_count": len(merges),
        "vocab": serializable_vocab,
        "merges": serializable_merges,
    }

    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("Saved final results to %s", output_path)


def write_profile_stats(
    profile: cProfile.Profile,
    output_path: Path,
    entries: int = 30,
) -> None:
    """Write readable cProfile stats limited to the top entries."""
    stats_stream = StringIO()
    stats = pstats.Stats(profile, stream=stats_stream).sort_stats("cumulative")
    stats.print_stats(max(1, entries))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(stats_stream.getvalue(), encoding="utf-8")
    LOGGER.info("cProfile summary saved to %s", output_path)


__all__ = [
    "LOGGER",
    "save_results",
    "setup_logging",
    "write_profile_stats",
]
