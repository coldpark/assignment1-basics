import argparse
import cProfile
import logging
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from itertools import islice

import regex as re

from first_try_support import LOGGER, save_results, setup_logging, write_profile_stats

# 你的过滤规则（默认：保留英文缩写、各语言单词、数字、标点与特殊字符、空白）
DEFAULT_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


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
    # n = 1011   # 想要前 100 行
    # LOGGER.info("Reading up to %d lines from %s", n, input_path)
    # with open(input_path, "rb") as f:
    #     lines = []
    #     for i, line in enumerate(f):
    #         if i >= n:
    #             break
    #         lines.append(line)
    #     data = b"".join(lines)  # 拼接成一个 bytes 对象

    LOGGER.debug("Loaded %d raw bytes from input", len(data))


    specials_b = [s.encode("utf-8") for s in special_tokens]
    # 避免前缀冲突：按长度降序匹配；使用 bytes 模式 re.split，并保留分隔符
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
            # 特殊 token 仅作为边界：不进入训练语料
            segments.append(b"")  # 用空片段表达“硬边界”，上层不跨片统计
            continue

        # 非特殊片段：解码到 str，应用 PAT 过滤，再编码回 bytes
        text = part.decode("utf-8", errors=decode_errors)
        kept = "".join(m.group(0) for m in re.finditer(pat, text))
        kept_b = kept.encode("utf-8")
        if kept_b:
            segments.append(kept_b)
        else:
            segments.append(b"")  # 仍然保留边界语义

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


    # 4) 组装最终 vocab：0..255 → 合并产物（按 merges 顺序）→ special tokens
    vocab: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    cur_id = 256

    created_tokens: List[bytes] = []
    for l, r in merges:
        tok = l + r
        vocab[cur_id] = tok
        created_tokens.append(tok)
        cur_id += 1

    for s in special_tokens:
        vocab[cur_id] = s.encode("utf-8")
        cur_id += 1

    # 防御性截断（通常不会触发，因为 max_new_tokens 已控制）
    if len(vocab) > vocab_size:
        vocab = dict(list(vocab.items())[:vocab_size])

    LOGGER.info(
        "Final vocabulary size: %d (merges=%d, special_tokens=%d)",
        len(vocab),
        len(merges),
        len(special_tokens),
    )
    return vocab, merges

def main() -> None:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Train byte-level BPE with optional profiling support.")
    parser.add_argument("--profile", choices=["none", "cprofile"], default="cprofile", help="Enable runtime profiling (default: cprofile).")
    parser.add_argument("--profile-output", type=str, help="File to store profiling summary (defaults to first_try_cprofile.log).")
    parser.add_argument("--profile-entries", type=int, default=30, help="Number of entries to include in the profiling report.")
    parser.add_argument("--profile-first-steps", type=int, default=50, help="Number of merge iterations to profile (use 0 for full run).")
    args = parser.parse_args()

    log_file = project_root / "first_try.log"
    output_file = project_root / "first_try_results.json"
    profile_output = Path(args.profile_output) if args.profile_output else project_root / "first_try_cprofile.log"
    entries = args.profile_entries if args.profile_entries > 0 else 30
    profile_limit = args.profile_first_steps if args.profile_first_steps > 0 else None

    setup_logging(log_file)
    LOGGER.info("Starting byte-level BPE training")
    LOGGER.info("Log file: %s", log_file)

    def execute_training(
        profile_obj: Optional[cProfile.Profile] = None,
        profile_limit_override: Optional[int] = None,
    ) -> Tuple[Dict[int, bytes], List[Tuple[bytes, bytes]]]:
        return train_bpe(
            input_path=r"D:\Projects\assignment1-basics\data\TinyStoriesV2-GPT4-valid.txt",
            vocab_size=10000,
            special_tokens=["<|endoftext|>"],
            profile=profile_obj,
            profile_limit=profile_limit_override,
            profile_output=profile_output if profile_obj is not None else None,
            profile_entries=entries,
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
