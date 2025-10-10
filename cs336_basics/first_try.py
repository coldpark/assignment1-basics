import argparse
import cProfile
import logging
import heapq
import json
import os
from collections import Counter
from dataclasses import dataclass, field
from itertools import islice
from multiprocessing import Pipe, Process
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from time import perf_counter

import regex as re

from first_try_support import LOGGER, save_results, setup_logging, write_profile_stats

# 你的过滤规则（默认：保留英文缩写、各语言单词、数字、标点与特殊字符、空白）
DEFAULT_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


@dataclass(frozen=True)
class ChunkSpec:
    start: int
    end: int


@dataclass
class WorkerMetrics:
    worker_id: int
    chunk: ChunkSpec
    sequence_count: int = 0
    load_time: Optional[float] = None
    initial_count_time: Optional[float] = None
    merge_timings: List[float] = field(default_factory=list)
    merges_processed: int = 0
    delta_entries_total: int = 0
    delta_updates_total: int = 0

    def record_merge(self, elapsed: Optional[float], delta_entries: int, delta_updates: int) -> None:
        if elapsed is not None:
            self.merge_timings.append(elapsed)
        self.merges_processed += 1
        self.delta_entries_total += delta_entries
        self.delta_updates_total += delta_updates

    @property
    def avg_merge_time(self) -> Optional[float]:
        if not self.merge_timings:
            return None
        return sum(self.merge_timings) / len(self.merge_timings)

    @property
    def max_merge_time(self) -> Optional[float]:
        if not self.merge_timings:
            return None
        return max(self.merge_timings)


@dataclass
class WorkerHandle:
    worker_id: int
    conn: Connection
    process: Process
    chunk: ChunkSpec
    metrics: WorkerMetrics


def _format_seconds(value: Optional[float]) -> str:
    return f"{value:.3f}s" if value is not None else "N/A"


def find_chunk_boundaries(
    file_obj,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> List[int]:
    """Replicated helper from pretokenization_example without usage code side effects."""

    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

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
            if mini_chunk == b"": # file.read(...) returns b"" when it has reached end-of-file (EOF)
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
        # special tokens as separate segments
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
        # collect all matches of the filtering pattern
        kept = "".join(m.group(0) for m in re.finditer(pat, text))
        kept_b = kept.encode("utf-8")
        if kept_b:
            segments.append(kept_b)
        else:
            segments.append(b"")

    return segments


def _filtered_byte_segments_from_file(
    input_path: str,
    special_tokens: List[str],
    pat: str = DEFAULT_PAT,
    decode_errors: str = "strict",  # 如需稳妥可用 "replace"
) -> List[bytes]:
    """
    读取文件为 bytes，在 bytes 层按特殊 token 切段；
    对“非特殊片段”执行 PAT 过滤（在 str 层），再编码回 bytes；
    返回过滤后的字节片段列表（特殊 token 不在结果中，只作为边界）。
    """
    with open(input_path, "rb") as f:
        data = f.read()

    LOGGER.debug("Loaded %d raw bytes from input", len(data))

    segments = _filtered_segments_from_bytes(data, special_tokens, pat, decode_errors)

    boundary_count = sum(1 for seg in segments if not seg)
    LOGGER.info(
        "Constructed %d segments after filtering (%d boundary markers)",
        len(segments),
        boundary_count,
    )

    sample_payload = [seg for seg in segments if seg][:3]
    if sample_payload:
        LOGGER.debug(
            "Sample segments: %s",
            pretty(sample_payload),
        )
    return segments

def pretty(seq):
    return [tok.decode("utf-8", errors="replace") if isinstance(tok, bytes) else str(tok) for tok in seq]


def _segments_to_sequences(segments: Iterable[bytes]) -> List[List[bytes]]:
    sequences: List[List[bytes]] = []
    for seg in segments:
        if not seg:
            sequences.append([])
            continue
        sequences.append([bytes([b]) for b in seg])
    return sequences


def _peek_top_pairs(
    heap: List[Tuple[int, Tuple[bytes, bytes]]],
    counts: Counter[Tuple[bytes, bytes]],
    limit: int,
) -> List[Tuple[Tuple[bytes, bytes], int]]:
    temp: List[Tuple[int, Tuple[bytes, bytes]]] = []
    results: List[Tuple[Tuple[bytes, bytes], int]] = []
    while heap and len(results) < limit:
        neg_freq, pair = heapq.heappop(heap)
        freq = -neg_freq
        current = counts.get(pair)
        if current is None:
            continue
        if current != freq:
            heapq.heappush(heap, (-current, pair))
            continue
        results.append((pair, current))
        temp.append((neg_freq, pair))
    for item in temp:
        heapq.heappush(heap, item)
    return results

# mark boundaries for splitting
def _compute_chunk_specs(
    input_path: str,
    desired_chunks: int,
    special_tokens: Sequence[str],
) -> List[ChunkSpec]:
    file_size = os.path.getsize(input_path)
    if desired_chunks <= 1 or file_size == 0:
        return [ChunkSpec(0, file_size)]

    boundaries: List[int]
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

    # seperate text by specials
    segments = _filtered_segments_from_bytes(data, special_tokens, pat, decode_errors)
    # transfer text to byte tokens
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

    def run(self) -> None:
        try:
            load_start = perf_counter()
            sequences = _load_sequences_for_chunk(
                self._input_path,
                self._chunk,
                self._special_tokens,
                self._pat,
                self._decode_errors,
            )
            load_time = perf_counter() - load_start
        except Exception as exc:  # pragma: no cover - defensive reporting
            try:
                self._conn.send(("error", repr(exc)))
            finally:
                self._conn.close()
            return

        self._conn.send(
            (
                "ready",
                {
                    "sequence_count": len(sequences),
                    "load_time": load_time,
                    "worker_id": self.worker_id,
                },
            )
        )

        while True:
            try:  # Listen for commands
                message = self._conn.recv()
            except EOFError:
                break

            command = message[0]
            if command == "count_pairs":
                count_start = perf_counter()
                counts = _count_pairs_in_sequences(sequences)
                elapsed = perf_counter() - count_start
                self._conn.send(
                    (
                        "pairs",
                        {
                            "counts": counts,
                            "elapsed": elapsed,
                            "worker_id": self.worker_id,
                        },
                    )
                )
            elif command == "apply_merge":
                merge_start = perf_counter()
                best_l, best_r = message[1]
                merges, delta = _apply_merge_to_sequences(sequences, best_l, best_r)
                elapsed = perf_counter() - merge_start
                delta_entries = len(delta)
                delta_updates = sum(abs(change) for change in delta.values()) if delta else 0
                self._conn.send(
                    (
                        "merged",
                        {
                            "result": (merges, delta),
                            "elapsed": elapsed,
                            "worker_id": self.worker_id,
                            "delta_entries": delta_entries,
                            "delta_updates": delta_updates,
                        },
                    )
                )
            elif command == "shutdown":
                self._conn.close()
                break
            else:  # pragma: no cover - unexpected command
                self._conn.send(("error", f"unknown command: {command}"))



def _spawn_chunk_workers(
    input_path: str,
    chunk_specs: Sequence[ChunkSpec],
    special_tokens: Sequence[str],
    pat: str,
    decode_errors: str,
) -> List[WorkerHandle]:
    workers: List[WorkerHandle] = []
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
        if status[0] != "ready":
            worker.join(timeout=5)
            raise RuntimeError(f"Worker {worker_id} returned unexpected status: {status[0]}")

        ready_payload = status[1]
        metrics = WorkerMetrics(worker_id=worker_id, chunk=chunk)
        if isinstance(ready_payload, dict):
            metrics.sequence_count = int(ready_payload.get("sequence_count", 0))
            metrics.load_time = ready_payload.get("load_time")
        else:
            metrics.sequence_count = int(ready_payload)

        LOGGER.debug(
            "Worker %d ready with %d sequences (chunk=%s, load_time=%s)",
            worker_id,
            metrics.sequence_count,
            chunk,
            _format_seconds(metrics.load_time),
        )
        workers.append(
            WorkerHandle(
                worker_id=worker_id,
                conn=parent_conn,
                process=worker,
                chunk=chunk,
                metrics=metrics,
            )
        )

    return workers



def _shutdown_workers(workers: Sequence[WorkerHandle]) -> None:
    for handle in workers:
        try:
            handle.conn.send(("shutdown", None))
        except (EOFError, BrokenPipeError):
            continue

    for handle in workers:
        handle.conn.close()
        handle.process.join(timeout=5)



def _train_bpe_single_process(
    input_path: str,
    vocab_size: int,
    special_tokens: List[str],
    pat: str = DEFAULT_PAT,
    decode_errors: str = "strict",
    profile: Optional[cProfile.Profile] = None,
    profile_limit: Optional[int] = None,
    profile_output: Optional[Path] = None,
    profile_entries: int = 30,
) -> Tuple[Dict[int, bytes], List[Tuple[bytes, bytes]]]:
    """
    在“经 PAT 过滤后的 UTF-8 字节语料”上训练字节级 BPE（不跨越特殊 token 边界）。

    Args:
        input_path: 训练语料文本（UTF-8）
        vocab_size: 最终词表大小上限（包含 256 个基础字节、新合并 token、以及 special tokens）
        special_tokens: 以字符串给出的特殊 token（仅追加到词表，不影响训练）
        pat: 过滤用正则（在 str 层），默认保留英文缩写/词/数字/标点/空白
        decode_errors: 解码错误策略（"strict"/"replace"）
        profile: 可选 cProfile.Profile 实例，用于在训练期间动态控制 profiler
        profile_limit: 搭配 profile 使用，指定需要采样的合并轮次；None 表示全程
        profile_output: 若提供 profiler，则指定中途写入统计报告的目标文件
        profile_entries: 中途写报告时保留的统计项数量

    Returns:
        vocab:  {token_id: token_bytes}
        merges: [(left_bytes, right_bytes), ...]（按创建顺序）
    """
    # 0) 过滤后字节片段（特殊 token 只作为边界，不参与）
    segments = _filtered_byte_segments_from_file(
        input_path=input_path,
        special_tokens=special_tokens,
        pat=pat,
        decode_errors=decode_errors,
    )

    # 1) 初始符号序列：将每个非空片段展开为单字节 tokens；空片段表示边界（不跨界统计）
    sequences: List[List[bytes]] = []
    for seg in segments:
        if not seg:
            sequences.append([])  # 边界
            continue
        sequences.append([bytes([b]) for b in seg])

    LOGGER.info("Prepared %d token sequences for BPE training", len(sequences))
    for i, seq in enumerate(sequences[:3]):
        if seq:
            LOGGER.debug("seq[%d]: %s", i, pretty(seq))
        else:
            LOGGER.debug("seq[%d]: <boundary>", i)

    pair_counts: Counter[Tuple[bytes, bytes]] = Counter()
    for seq in sequences:
        seq_len = len(seq)
        if seq_len >= 2:
            pair_counts.update(zip(seq, islice(seq, 1, None)))

    # 2) 准备 BPE 训练
    merges: List[Tuple[bytes, bytes]] = []

    # 可新增长度 = vocab_size - (基础 256) - (特殊 token 数量)
    max_new_tokens = max(0, vocab_size - 256 - len(special_tokens))
    if max_new_tokens == 0:
        # 仅返回基础+特殊词表
        vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        cur_id = 256
        for s in special_tokens:
            vocab[cur_id] = s.encode("utf-8")
            cur_id += 1
        # 如超限（极少见），可截断或抛错
        if len(vocab) > vocab_size:
            vocab = dict(list(vocab.items())[:vocab_size])
        LOGGER.info("No room for new merges; returning base vocab with %d tokens", len(vocab))
        return vocab, merges

    profile_cutoff = None
    if profile is not None and profile_limit is not None and profile_limit > 0:
        profile_cutoff = profile_limit
        LOGGER.info("Profiling limited to first %d merge iterations", profile_limit)


    # 3) 迭代：计数 → 选择最高频 pair → 合并（仅段内）
    for step in range(max_new_tokens):
        if not pair_counts:
            LOGGER.info("Stopping early at step %d due to lack of merge candidates", step)
            break  # 没有可合并的 pair

        (best_l, best_r), best_freq = pair_counts.most_common(1)[0]
        merges.append((best_l, best_r))
        new_tok = best_l + best_r

        # 3.2 在所有序列里应用一次贪心合并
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

                    # remove disappearing pairs
                    count = pair_counts.get((best_l, best_r))
                    if count is not None:
                        if count <= 1:
                            pair_counts.pop((best_l, best_r), None)
                        else:
                            pair_counts[(best_l, best_r)] = count - 1
                    if prev_tok is not None:
                        pair = (prev_tok, best_l)
                        prev_count = pair_counts.get(pair)
                        if prev_count is not None:
                            if prev_count <= 1:
                                pair_counts.pop(pair, None)
                            else:
                                pair_counts[pair] = prev_count - 1
                    if next_tok is not None:
                        pair = (best_r, next_tok)
                        next_count = pair_counts.get(pair)
                        if next_count is not None:
                            if next_count <= 1:
                                pair_counts.pop(pair, None)
                            else:
                                pair_counts[pair] = next_count - 1

                    out.append(new_tok)

                    if prev_tok is not None:
                        pair_counts[(prev_tok, new_tok)] += 1
                    if next_tok is not None:
                        pair_counts[(new_tok, next_tok)] += 1

                    j += 2
                else:
                    if mutated and out is not None:
                        out.append(seq[j])
                    j += 1
            if mutated and out is not None:
                sequences[i] = out

        if LOGGER.isEnabledFor(logging.DEBUG):
            top_pairs = [
                {"pair": list(left + right), "freq": freq}
                for (left, right), freq in pair_counts.most_common(3)
            ]
            LOGGER.debug("Top merge candidates: %s", top_pairs)

        if step < 5 or step % 500 == 0 or step + 1 == max_new_tokens:
            LOGGER.info(
                "[BPE] Step %d/%d, best_pair=%s, freq=%d",
                step,
                max_new_tokens,
                list(best_l + best_r),
                best_freq,
            )
        if profile_cutoff is not None and profile is not None and step + 1 >= profile_cutoff:
            profile.disable()
            setattr(profile, "_snapshot_written", True)
            if profile_output is not None:
                write_profile_stats(profile, profile_output, entries=profile_entries)
            LOGGER.info("Profiler disabled after %d merge iterations", step + 1)
            profile_cutoff = None
            profile = None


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
    profile: Optional[cProfile.Profile],
    profile_limit: Optional[int],
    profile_output: Optional[Path],
    profile_entries: int,
    num_workers: int,
) -> Tuple[Dict[int, bytes], List[Tuple[bytes, bytes]]]:
    max_new_tokens = max(0, vocab_size - 256 - len(special_tokens))
    if max_new_tokens == 0:
        vocab = _build_vocab_from_merges([], special_tokens, vocab_size)
        LOGGER.info("No room for new merges; returning base vocab with %d tokens", len(vocab))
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
        conn_to_handle = {handle.conn: handle for handle in workers}

        for handle in workers:
            handle.conn.send(("count_pairs", None))

        pair_counts: Counter[Tuple[bytes, bytes]] = Counter()
        pending_counts = {handle.conn for handle in workers}
        count_collection_start = perf_counter()
        while pending_counts:
            ready = wait(list(pending_counts))
            for conn in ready:
                pending_counts.remove(conn)
                kind, payload = conn.recv()
                handle = conn_to_handle[conn]
                if kind == "pairs":
                    if isinstance(payload, dict):
                        counts = payload.get("counts") or {}
                        elapsed = payload.get("elapsed")
                        if elapsed is not None:
                            handle.metrics.initial_count_time = elapsed
                    else:
                        counts = payload
                        elapsed = None
                    pair_counts.update(counts)
                elif kind == "error":
                    raise RuntimeError(f"Worker failed to provide pair counts: {payload}")
                else:
                    raise RuntimeError(f"Worker failed to provide pair counts: {kind}")
        initial_count_elapsed = perf_counter() - count_collection_start

        for handle in workers:
            metrics = handle.metrics
            LOGGER.info(
                "[Metrics] Worker %d init: chunk=[%d,%d) sequences=%d load_time=%s count_time=%s",
                metrics.worker_id,
                metrics.chunk.start,
                metrics.chunk.end,
                metrics.sequence_count,
                _format_seconds(metrics.load_time),
                _format_seconds(metrics.initial_count_time),
            )

        LOGGER.info(
            "[Metrics] Initial counting completed in %s (unique_pairs=%d)",
            _format_seconds(initial_count_elapsed),
            len(pair_counts),
        )

        # Negating counts makes the min-heap behave like a max-heap: when you pop from the heap you get the largest original count first
        pair_heap: List[Tuple[int, Tuple[bytes, bytes]]] = [(-count, pair) for pair, count in pair_counts.items()]
        heapq.heapify(pair_heap)

        merges: List[Tuple[bytes, bytes]] = []
        profile_cutoff = None
        if profile is not None and profile_limit is not None and profile_limit > 0:
            profile_cutoff = profile_limit
            LOGGER.info("Profiling limited to first %d merge iterations", profile_limit)


        for step in range(max_new_tokens):
            if not pair_counts:
                LOGGER.info("Stopping early at step %d due to lack of merge candidates", step)
                break
            
            #update best pair from heap
            while pair_heap:
                neg_freq, pair = heapq.heappop(pair_heap)
                current = pair_counts.get(pair)
                if current is None:
                    continue
                # 当序列中把某些相邻token合并成新token之后，原来以这些token为边界的pair可能被删除或变为新的pair，从而导致计数下降
                if current != -neg_freq:
                    heapq.heappush(pair_heap, (-current, pair))
                    continue
                best_l, best_r = pair
                best_freq = current
                break
            else:
                LOGGER.info("Stopping early at step %d because heap was exhausted", step)
                break

            merges.append((best_l, best_r))

            for handle in workers:
                handle.conn.send(("apply_merge", (best_l, best_r)))

            total_merges = 0
            pending_merge = {handle.conn for handle in workers}
            delta_accumulator: Counter[Tuple[bytes, bytes]] = Counter()
            iteration_start = perf_counter()
            iteration_worker_stats: List[Dict[str, object]] = []

            while pending_merge:
                ready = wait(list(pending_merge))
                for conn in ready:
                    handle = conn_to_handle[conn]
                    kind, payload = conn.recv()
                    pending_merge.remove(conn)
                    if kind == "merged":
                        if isinstance(payload, dict):
                            merges_applied, delta = payload.get("result", (0, {}))
                            elapsed = payload.get("elapsed")
                            delta_entries = int(payload.get("delta_entries", 0))
                            delta_updates = int(payload.get("delta_updates", 0))
                        else:
                            merges_applied, delta = payload
                            elapsed = None
                            delta_entries = len(delta) if delta else 0
                            delta_updates = sum(abs(change) for change in delta.values()) if delta else 0
                        total_merges += merges_applied
                        if delta:
                            delta_accumulator.update(delta)
                        handle.metrics.record_merge(elapsed, delta_entries, delta_updates)
                        iteration_worker_stats.append(
                            {
                                "worker_id": handle.worker_id,
                                "elapsed": elapsed,
                                "merges_applied": merges_applied,
                                "delta_entries": delta_entries,
                                "delta_updates": delta_updates,
                            }
                        )
                    elif kind == "error":
                        raise RuntimeError(f"Worker error during merge: {payload}")
                    else:
                        raise RuntimeError(f"Unexpected worker response: {kind}")

            iteration_elapsed = perf_counter() - iteration_start

            if total_merges == 0:
                LOGGER.info("Stopping early at step %d because merge pair was absent", step)
                break

            for pair, change in delta_accumulator.items():
                if change == 0:
                    continue
                new_count = pair_counts.get(pair, 0) + change
                if new_count > 0:
                    pair_counts[pair] = new_count
                    heapq.heappush(pair_heap, (-new_count, pair))
                else:
                    pair_counts.pop(pair, None)

            if iteration_worker_stats:
                elapsed_values = [entry["elapsed"] for entry in iteration_worker_stats if entry["elapsed"] is not None]
                max_elapsed = max(elapsed_values) if elapsed_values else None
                avg_elapsed = (
                    sum(elapsed_values) / len(elapsed_values) if elapsed_values else None
                )
                total_delta_entries = sum(entry["delta_entries"] for entry in iteration_worker_stats)
                total_delta_updates = sum(entry["delta_updates"] for entry in iteration_worker_stats)
                LOGGER.info(
                    "[Metrics] Merge step %d: iteration_time=%s worker_max=%s worker_avg=%s merges=%d delta_entries=%d delta_updates=%d",
                    step,
                    _format_seconds(iteration_elapsed),
                    _format_seconds(max_elapsed),
                    _format_seconds(avg_elapsed),
                    total_merges,
                    total_delta_entries,
                    total_delta_updates,
                )
                if LOGGER.isEnabledFor(logging.DEBUG):
                    LOGGER.debug("Worker breakdown for step %d: %s", step, iteration_worker_stats)


            if LOGGER.isEnabledFor(logging.DEBUG):
                debug_pairs = [{"pair": list(best_l + best_r), "freq": best_freq}]
                for (left, right), freq in _peek_top_pairs(pair_heap, pair_counts, limit=2):
                    debug_pairs.append({"pair": list(left + right), "freq": freq})
                LOGGER.debug("Top merge candidates: %s", debug_pairs)

            if step < 5 or step % 500 == 0 or step + 1 == max_new_tokens:
                LOGGER.info(
                    "[BPE] Step %d/%d, best_pair=%s, freq=%d",
                    step,
                    max_new_tokens,
                    list(best_l + best_r),
                    best_freq,
                )

            if profile_cutoff is not None and profile is not None and step + 1 >= profile_cutoff:
                profile.disable()
                setattr(profile, "_snapshot_written", True)
                if profile_output is not None:
                    write_profile_stats(profile, profile_output, entries=profile_entries)
                LOGGER.info("Profiler disabled after %d merge iterations", step + 1)
                profile_cutoff = None
                profile = None

        for handle in workers:
            metrics = handle.metrics
            LOGGER.info(
                "[Metrics] Worker %d summary: merges=%d avg_merge=%s max_merge=%s delta_entries=%d delta_updates=%d",
                metrics.worker_id,
                metrics.merges_processed,
                _format_seconds(metrics.avg_merge_time),
                _format_seconds(metrics.max_merge_time),
                metrics.delta_entries_total,
                metrics.delta_updates_total,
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
    profile: Optional[cProfile.Profile] = None,
    profile_limit: Optional[int] = None,
    profile_output: Optional[Path] = None,
    profile_entries: int = 30,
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
            profile=profile,
            profile_limit=profile_limit,
            profile_output=profile_output,
            profile_entries=profile_entries,
        )

    if profile is not None:
        LOGGER.warning("cProfile only captures coordinator overhead when running with workers")

    return _train_bpe_parallel(
        input_path=input_path,
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        pat=pat,
        decode_errors=decode_errors,
        profile=profile,
        profile_limit=profile_limit,
        profile_output=profile_output,
        profile_entries=profile_entries,
        num_workers=worker_count,
    )


def _load_input_path_from_config(config_file: Path) -> str:
    try:
        with config_file.open("r", encoding="utf-8") as fh:
            config = json.load(fh)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Configuration file not found: {config_file}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in configuration file: {config_file}") from exc

    raw_input_path = config.get("input_path")
    if not raw_input_path:
        raise ValueError(f"`input_path` missing in configuration file: {config_file}")

    resolved_path = Path(raw_input_path)
    if not resolved_path.is_absolute():
        resolved_path = (config_file.parent / resolved_path).resolve()

    return str(resolved_path)


def main() -> None:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train byte-level BPE with optional profiling support.")
    parser.add_argument("--profile", choices=["none", "cprofile"], default="none", help="Enable runtime profiling (default: cprofile).")
    parser.add_argument("--profile-output", type=str, help="File to store profiling summary (defaults to first_try_cprofile.log).")
    parser.add_argument("--profile-entries", type=int, default=30, help="Number of entries to include in the profiling report.")
    parser.add_argument("--profile-first-steps", type=int, default=500, help="Number of merge iterations to profile (use 0 for full run).")
    parser.add_argument("--workers", type=int, help="Number of worker processes to use (default: os.cpu_count()).")
    args = parser.parse_args()

    log_file = project_root / "first_try.log"
    output_file = project_root / "first_try_results.json"
    profile_output = Path(args.profile_output) if args.profile_output else project_root / "first_try_cprofile.log"
    entries = args.profile_entries if args.profile_entries > 0 else 30
    profile_limit = args.profile_first_steps if args.profile_first_steps > 0 else None

    auto_workers = os.cpu_count() or 1
    worker_count = auto_workers if args.workers is None else max(1, args.workers)
    LOGGER.info("Worker processes requested: %d", worker_count)

    setup_logging(log_file)
    LOGGER.info("Starting byte-level BPE training")
    LOGGER.info("Log file: %s", log_file)

    config_file = project_root / "first_try_config.json"
    input_path = _load_input_path_from_config(config_file)
    LOGGER.info("Using input data file: %s", input_path)

    def execute_training(
        profile_obj: Optional[cProfile.Profile] = None,
        profile_limit_override: Optional[int] = None,
    ) -> Tuple[Dict[int, bytes], List[Tuple[bytes, bytes]]]:
        return train_bpe(
            input_path=input_path,
            vocab_size=10000,
            special_tokens=["<|endoftext|>"],
            profile=profile_obj,
            profile_limit=profile_limit_override,
            profile_output=profile_output if profile_obj is not None else None,
            profile_entries=entries,
            num_workers=worker_count,
        )

    if args.profile == "cprofile":
        LOGGER.info("Profiling enabled (cProfile); stats will be written to %s", profile_output)
        if profile_limit is None:
            LOGGER.info("Profiling will cover the entire merge loop")
        else:
            LOGGER.info("Profiling window limited to first %d merge iterations", profile_limit)
        profile = cProfile.Profile()
        profile.enable()
        vocab, merges = execute_training(profile_obj=profile, profile_limit_override=profile_limit)
        profile.disable()
        if getattr(profile, "_snapshot_written", False):
            LOGGER.info("Profiling snapshot was already saved during training; skipping final write")
        else:
            write_profile_stats(profile, profile_output, entries=entries)
    else:
        vocab, merges = execute_training()

    LOGGER.info("Results will be written to %s", output_file)
    save_results(output_file, vocab, merges)


if __name__ == "__main__":
    main()
