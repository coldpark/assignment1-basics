"""
Parallel BPE trainer with minimal logging.
"""

from __future__ import annotations

import argparse
import heapq
import json
import logging
import os
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice
from multiprocessing import Pipe, Process
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import regex as re

LOGGER = logging.getLogger("parallel_BPE")

DEFAULT_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


@lru_cache(maxsize=None)
def _gpt2_bytes_to_unicode() -> Dict[int, str]:
    """
    Return GPT-2 byte to Unicode encoder mapping.
    """
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, (chr(n) for n in cs)))


def _format_token(token_bytes: bytes) -> str:
    encoder = _gpt2_bytes_to_unicode()
    return "".join(encoder[b] for b in token_bytes)


@dataclass(frozen=True)
class ChunkSpec:
    start: int
    end: int


def find_chunk_boundaries(
    file_obj,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> List[int]:
    file_obj.seek(0, os.SEEK_END)
    file_size = file_obj.tell()
    file_obj.seek(0)

    if file_size == 0 or desired_num_chunks <= 1:
        return [0, file_size]

    chunk_size = file_size // desired_num_chunks
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file_obj.seek(initial_position)
        while True:
            mini_chunk = file_obj.read(mini_chunk_size)
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    return sorted(set(chunk_boundaries))


def _filtered_segments_from_bytes(
    data: bytes,
    special_tokens: Sequence[str],
    pat: str,
    decode_errors: str,
) -> List[bytes]:
    specials_b = [s.encode("utf-8") for s in special_tokens]
    specials_b_sorted = sorted(specials_b, key=len, reverse=True)

    if specials_b_sorted:
        split_pat_b = b"(" + b"|".join(re.escape(t) for t in specials_b_sorted) + b")"
        parts = re.split(split_pat_b, data)
    else:
        parts = [data]

    segments: List[bytes] = []
    for part in parts:
        if not part:
            continue
        if specials_b_sorted and part in specials_b_sorted:
            segments.append(b"")
            continue

        text = part.decode("utf-8", errors=decode_errors)
        matches = [m.group(0).encode("utf-8") for m in re.finditer(pat, text)]
        if matches:
            segments.extend(matches)
        else:
            segments.append(b"")

    return segments


def _segments_to_sequences(segments: Iterable[bytes]) -> List[List[bytes]]:
    sequences: List[List[bytes]] = []
    for seg in segments:
        if not seg:
            sequences.append([])
            continue
        sequences.append([bytes([b]) for b in seg])
    return sequences


class _PairHeapItem:
    __slots__ = ("neg_freq", "pair")

    def __init__(self, neg_freq: int, pair: Tuple[bytes, bytes]) -> None:
        self.neg_freq = neg_freq
        self.pair = pair

    def __lt__(self, other: "_PairHeapItem") -> bool:
        if self.neg_freq != other.neg_freq:
            return self.neg_freq < other.neg_freq
        # Favor lexicographically greater pairs when frequencies match.
        return self.pair > other.pair


def _compute_chunk_specs(
    input_path: str,
    desired_chunks: int,
    special_tokens: Sequence[str],
) -> List[ChunkSpec]:
    file_size = os.path.getsize(input_path)
    if desired_chunks <= 1 or file_size == 0:
        return [ChunkSpec(0, file_size)]

    if special_tokens:
        split_token = special_tokens[0].encode("utf-8")
        with open(input_path, "rb") as f:
            boundaries = find_chunk_boundaries(f, desired_chunks, split_token)
    else:
        step = max(1, file_size // desired_chunks)
        boundaries = [i * step for i in range(desired_chunks + 1)]
        boundaries[-1] = file_size

    boundaries = sorted(set(boundaries))
    if not boundaries or boundaries[0] != 0:
        boundaries.insert(0, 0)
    if boundaries[-1] != file_size:
        boundaries.append(file_size)

    specs: List[ChunkSpec] = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        if start < end:
            specs.append(ChunkSpec(start, end))

    if not specs:
        specs.append(ChunkSpec(0, file_size))

    return specs


def _load_sequences_for_chunk(
    input_path: str,
    chunk: ChunkSpec,
    special_tokens: Sequence[str],
    pat: str,
    decode_errors: str,
) -> List[List[bytes]]:
    length = chunk.end - chunk.start
    if length <= 0:
        return []

    with open(input_path, "rb") as f:
        f.seek(chunk.start)
        data = f.read(length)

    segments = _filtered_segments_from_bytes(data, special_tokens, pat, decode_errors)
    sequences = _segments_to_sequences(segments)

    if sequences and sequences[-1] != []:
        sequences.append([])

    if chunk.start != 0 and (not sequences or sequences[0] != []):
        sequences.insert(0, [])

    return sequences


def _count_pairs_in_sequences(sequences: Sequence[Sequence[bytes]]) -> Counter[Tuple[bytes, bytes]]:
    pair_counts: Counter[Tuple[bytes, bytes]] = Counter()
    for seq in sequences:
        if len(seq) >= 2:
            pair_counts.update(zip(seq, islice(seq, 1, None)))
    return pair_counts


def _apply_merge_to_sequences(
    sequences: Sequence[List[bytes]],
    best_l: bytes,
    best_r: bytes,
) -> Tuple[int, Dict[Tuple[bytes, bytes], int]]:
    new_tok = best_l + best_r
    merges_applied = 0
    delta_counts: Counter[Tuple[bytes, bytes]] = Counter()

    for i, seq in enumerate(sequences):
        seq_len = len(seq)
        if seq_len < 2:
            continue
        j = 0
        last_index = seq_len - 1
        out: Optional[List[bytes]] = None
        mutated = False
        while j < seq_len:
            if j < last_index and seq[j] == best_l and seq[j + 1] == best_r:
                if not mutated:
                    out = seq[:j]
                    mutated = True
                prev_tok = out[-1] if out else None
                next_tok = seq[j + 2] if j + 2 < seq_len else None

                delta_counts[(best_l, best_r)] -= 1
                if prev_tok is not None:
                    delta_counts[(prev_tok, best_l)] -= 1
                    delta_counts[(prev_tok, new_tok)] += 1
                if next_tok is not None:
                    delta_counts[(best_r, next_tok)] -= 1
                    delta_counts[(new_tok, next_tok)] += 1

                out.append(new_tok)
                merges_applied += 1
                j += 2
            else:
                if mutated and out is not None:
                    out.append(seq[j])
                j += 1
        if mutated and out is not None:
            sequences[i] = out

    if delta_counts:
        zero_keys = [pair for pair, delta in delta_counts.items() if delta == 0]
        for pair in zero_keys:
            del delta_counts[pair]

    return merges_applied, dict(delta_counts)


def _build_vocab_from_merges(
    merges: Sequence[Tuple[bytes, bytes]],
    special_tokens: Sequence[str],
    vocab_size: int,
) -> Dict[int, bytes]:
    vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    cur_id = 256

    for left, right in merges:
        vocab[cur_id] = left + right
        cur_id += 1

    for s in special_tokens:
        vocab[cur_id] = s.encode("utf-8")
        cur_id += 1

    if len(vocab) > vocab_size:
        vocab = dict(list(vocab.items())[:vocab_size])

    return vocab


class _ChunkWorker(Process):
    def __init__(
        self,
        worker_id: int,
        conn: Connection,
        input_path: str,
        chunk: ChunkSpec,
        special_tokens: Sequence[str],
        pat: str,
        decode_errors: str,
    ) -> None:
        super().__init__(daemon=True)
        self.worker_id = worker_id
        self._conn = conn
        self._input_path = input_path
        self._chunk = chunk
        self._special_tokens = list(special_tokens)
        self._pat = pat
        self._decode_errors = decode_errors

    def run(self) -> None:  # pragma: no cover - worker process
        try:
            sequences = _load_sequences_for_chunk(
                self._input_path,
                self._chunk,
                self._special_tokens,
                self._pat,
                self._decode_errors,
            )
        except Exception as exc:
            try:
                self._conn.send(("error", repr(exc)))
            finally:
                self._conn.close()
            return

        self._conn.send(("ready", len(sequences)))

        while True:
            try:
                message = self._conn.recv()
            except EOFError:
                break

            command = message[0]
            if command == "count_pairs":
                counts = _count_pairs_in_sequences(sequences)
                self._conn.send(("pairs", counts))
            elif command == "apply_merge":
                best_l, best_r = message[1]
                merges, delta = _apply_merge_to_sequences(sequences, best_l, best_r)
                self._conn.send(("merged", (merges, delta)))
            elif command == "shutdown":
                self._conn.close()
                break
            else:
                self._conn.send(("error", f"unknown command: {command}"))


def _spawn_chunk_workers(
    input_path: str,
    chunk_specs: Sequence[ChunkSpec],
    special_tokens: Sequence[str],
    pat: str,
    decode_errors: str,
) -> List[Tuple[Connection, _ChunkWorker]]:
    workers: List[Tuple[Connection, _ChunkWorker]] = []
    for worker_id, chunk in enumerate(chunk_specs):
        parent_conn, child_conn = Pipe()
        worker = _ChunkWorker(
            worker_id=worker_id,
            conn=child_conn,
            input_path=input_path,
            chunk=chunk,
            special_tokens=special_tokens,
            pat=pat,
            decode_errors=decode_errors,
        )
        worker.start()
        child_conn.close()

        status = parent_conn.recv()
        if status[0] == "error":
            worker.join(timeout=5)
            raise RuntimeError(f"Worker {worker_id} failed to start: {status[1]}")
        LOGGER.debug(
            "Worker %d ready with %d sequences (chunk=%s)",
            worker_id,
            status[1],
            chunk,
        )
        workers.append((parent_conn, worker))

    return workers


def _shutdown_workers(workers: Sequence[Tuple[Connection, _ChunkWorker]]) -> None:
    for conn, _ in workers:
        try:
            conn.send(("shutdown", None))
        except (EOFError, BrokenPipeError):
            continue

    for conn, worker in workers:
        conn.close()
        worker.join(timeout=5)


def _train_bpe_single_process(
    input_path: str,
    vocab_size: int,
    special_tokens: List[str],
    pat: str = DEFAULT_PAT,
    decode_errors: str = "strict",
) -> Tuple[Dict[int, bytes], List[Tuple[bytes, bytes]]]:
    data = Path(input_path).read_bytes()
    segments = _filtered_segments_from_bytes(
        data,
        special_tokens,
        pat,
        decode_errors,
    )
    sequences = _segments_to_sequences(segments)

    max_new_tokens = max(0, vocab_size - 256 - len(special_tokens))
    if max_new_tokens == 0:
        vocab = _build_vocab_from_merges([], special_tokens, vocab_size)
        return vocab, []

    pair_counts = _count_pairs_in_sequences(sequences)
    if not pair_counts:
        vocab = _build_vocab_from_merges([], special_tokens, vocab_size)
        return vocab, []

    merges: List[Tuple[bytes, bytes]] = []
    pair_heap: List[_PairHeapItem] = [_PairHeapItem(-count, pair) for pair, count in pair_counts.items()]
    heapq.heapify(pair_heap)

    for step in range(max_new_tokens):
        if not pair_counts:
            break

        while pair_heap:
            entry = heapq.heappop(pair_heap)
            neg_freq, pair = entry.neg_freq, entry.pair
            current = pair_counts.get(pair)
            if current is None:
                continue
            if current != -neg_freq:
                heapq.heappush(pair_heap, _PairHeapItem(-current, pair))
                continue
            best_l, best_r = pair
            best_freq = current
            break
        else:
            break

        merges.append((best_l, best_r))

        merges_applied, delta = _apply_merge_to_sequences(sequences, best_l, best_r)
        if merges_applied == 0:
            break

        for pair, change in delta.items():
            new_count = pair_counts.get(pair, 0) + change
            if new_count > 0:
                pair_counts[pair] = new_count
                heapq.heappush(pair_heap, _PairHeapItem(-new_count, pair))
            else:
                pair_counts.pop(pair, None)

        if step < 5 or step % 500 == 0 or step + 1 == max_new_tokens:
            LOGGER.info(
                "[BPE] Step %d/%d, best_pair=%s, freq=%d",
                step,
                max_new_tokens,
                list(best_l + best_r),
                best_freq,
            )

    vocab = _build_vocab_from_merges(merges, special_tokens, vocab_size)
    LOGGER.info(
        "Final vocabulary size: %d (merges=%d, special_tokens=%d)",
        len(vocab),
        len(merges),
        len(special_tokens),
    )
    return vocab, merges


def _train_bpe_parallel(
    input_path: str,
    vocab_size: int,
    special_tokens: List[str],
    pat: str,
    decode_errors: str,
    num_workers: int,
) -> Tuple[Dict[int, bytes], List[Tuple[bytes, bytes]]]:
    max_new_tokens = max(0, vocab_size - 256 - len(special_tokens))
    if max_new_tokens == 0:
        vocab = _build_vocab_from_merges([], special_tokens, vocab_size)
        return vocab, []

    chunk_specs = _compute_chunk_specs(input_path, num_workers, special_tokens)
    LOGGER.info("Launching %d worker processes over %d chunks", num_workers, len(chunk_specs))
    workers = _spawn_chunk_workers(
        input_path=input_path,
        chunk_specs=chunk_specs,
        special_tokens=special_tokens,
        pat=pat,
        decode_errors=decode_errors,
    )

    try:
        for conn, _ in workers:
            conn.send(("count_pairs", None))

        pair_counts: Counter[Tuple[bytes, bytes]] = Counter()
        for conn, _ in workers:
            kind, payload = conn.recv()
            if kind == "pairs":
                pair_counts.update(payload)
            else:
                raise RuntimeError(f"Worker failed to provide pair counts: {kind}")

        pair_heap: List[_PairHeapItem] = [_PairHeapItem(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(pair_heap)

        merges: List[Tuple[bytes, bytes]] = []

        for step in range(max_new_tokens):
            if not pair_counts:
                LOGGER.info("Stopping early at step %d due to lack of merge candidates", step)
                break

            while pair_heap:
                entry = heapq.heappop(pair_heap)
                neg_freq, pair = entry.neg_freq, entry.pair
                current = pair_counts.get(pair)
                if current is None:
                    continue
                if current != -neg_freq:
                    heapq.heappush(pair_heap, _PairHeapItem(-current, pair))
                    continue
                best_l, best_r = pair
                best_freq = current
                break
            else:
                LOGGER.info("Stopping early at step %d because heap was exhausted", step)
                break

            merges.append((best_l, best_r))

            for conn, _ in workers:
                conn.send(("apply_merge", (best_l, best_r)))

            total_merges = 0
            pending_merge = {conn for conn, _ in workers}
            delta_accumulator: Counter[Tuple[bytes, bytes]] = Counter()

            while pending_merge:
                ready = wait(list(pending_merge))
                for conn in ready:
                    kind, payload = conn.recv()
                    pending_merge.remove(conn)
                    if kind == "merged":
                        merges_applied, delta = payload
                        total_merges += merges_applied
                        if delta:
                            delta_accumulator.update(delta)
                    elif kind == "error":
                        raise RuntimeError(f"Worker error during merge: {payload}")
                    else:
                        raise RuntimeError(f"Unexpected worker response: {kind}")

            if total_merges == 0:
                LOGGER.info("Stopping early at step %d because merge pair was absent", step)
                break

            for pair, change in delta_accumulator.items():
                if change == 0:
                    continue
                new_count = pair_counts.get(pair, 0) + change
                if new_count > 0:
                    pair_counts[pair] = new_count
                    heapq.heappush(pair_heap, _PairHeapItem(-new_count, pair))
                else:
                    pair_counts.pop(pair, None)

            if step < 5 or step % 500 == 0 or step + 1 == max_new_tokens:
                LOGGER.info(
                    "[BPE] Step %d/%d, best_pair=%s, freq=%d",
                    step,
                    max_new_tokens,
                    list(best_l + best_r),
                    best_freq,
                )

        vocab = _build_vocab_from_merges(merges, special_tokens, vocab_size)
        LOGGER.info(
            "Final vocabulary size: %d (merges=%d, special_tokens=%d)",
            len(vocab),
            len(merges),
            len(special_tokens),
        )
        return vocab, merges
    finally:
        _shutdown_workers(workers)


def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: List[str],
    pat: str = DEFAULT_PAT,
    decode_errors: str = "strict",
    num_workers: Optional[int] = None,
) -> Tuple[Dict[int, bytes], List[Tuple[bytes, bytes]]]:
    worker_count = num_workers if num_workers is not None else os.cpu_count() or 1
    if worker_count < 1:
        worker_count = 1

    if worker_count == 1:
        return _train_bpe_single_process(
            input_path=input_path,
            vocab_size=vocab_size,
            special_tokens=special_tokens,
            pat=pat,
            decode_errors=decode_errors,
        )

    return _train_bpe_parallel(
        input_path=input_path,
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        pat=pat,
        decode_errors=decode_errors,
        num_workers=worker_count,
    )


def _load_input_path_from_config(config_file: Path) -> str:
    try:
        config = json.loads(config_file.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Configuration file not found: {config_file}") from exc

    raw_input_path = config.get("input_path")
    if not raw_input_path:
        raise ValueError(f"`input_path` missing in configuration file: {config_file}")

    input_path = Path(raw_input_path)
    if not input_path.is_absolute():
        input_path = (config_file.parent / input_path).resolve()

    return str(input_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train byte-level BPE (lean parallel version).")
    parser.add_argument("--config", type=str, default="parallel_BPE_config.json", help="Path to JSON config containing `input_path`.")
    parser.add_argument("--workers", type=int, help="Number of worker processes to use (default: os.cpu_count()).")
    parser.add_argument("--vocab-size", type=int, default=1000, help="Target vocabulary size.")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    config_path = project_root / args.config

    if not LOGGER.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    input_path = _load_input_path_from_config(config_path)
    LOGGER.info("Training BPE from %s", input_path)

    vocab, merges = train_bpe(
        input_path=input_path,
        vocab_size=args.vocab_size,
        special_tokens=["<|endoftext|>"],
        num_workers=args.workers,
    )

    merges_path = project_root / "parallel_BPE_merges.txt"
    with merges_path.open("w", encoding="utf-8", newline="\n") as merges_file:
        for left, right in merges:
            merges_file.write(f"{_format_token(left)} {_format_token(right)}\n")
    LOGGER.info("Saved merges to %s", merges_path)

    vocab_items = {_format_token(token_bytes): token_id for token_id, token_bytes in sorted(vocab.items())}
    vocab_path = project_root / "parallel_BPE_vocab.json"
    vocab_serialized = json.dumps(vocab_items, ensure_ascii=False, indent=4)
    vocab_path.write_text(vocab_serialized + "\n", encoding="utf-8")
    LOGGER.info("Saved vocab to %s", vocab_path)


if __name__ == "__main__":
    main()
