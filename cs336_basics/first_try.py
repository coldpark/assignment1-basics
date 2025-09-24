import os
import regex as re
from collections import Counter
from typing import List, Tuple, Dict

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
    # with open(input_path, "rb") as f:
    #     data = f.read()
    n = 1011   # 想要前 100 行
    with open(input_path, "rb") as f:
        lines = []
        for i, line in enumerate(f):
            if i >= n:
                break
            lines.append(line)
        data = b"".join(lines)  # 拼接成一个 bytes 对象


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
    return segments

def pretty(seq):
    return [tok.decode("utf-8", errors="replace") if isinstance(tok, bytes) else str(tok) for tok in seq]

def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: List[str],
    pat: str = DEFAULT_PAT,
    decode_errors: str = "strict",
) -> Tuple[Dict[int, bytes], List[Tuple[bytes, bytes]]]:
    """
    在“经 PAT 过滤后的 UTF-8 字节语料”上训练字节级 BPE（不跨越特殊 token 边界）。

    Args:
        input_path: 训练语料文本（UTF-8）
        vocab_size: 最终词表大小上限（包含 256 个基础字节、新合并 token、以及 special tokens）
        special_tokens: 以字符串给出的特殊 token（仅追加到词表，不影响训练）
        pat: 过滤用正则（在 str 层），默认保留英文缩写/词/数字/标点/空白
        decode_errors: 解码错误策略（"strict"/"replace"）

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

    print("Total segments:", len(sequences))
    for i, seq in enumerate(sequences):
        print(f"seq[{i}]:", pretty(seq))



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
        return vocab, merges

    # 3) 迭代：计数 → 选择最高频 pair → 合并（仅段内）
    for step in range(max_new_tokens):
        pair_counter: Counter[Tuple[bytes, bytes]] = Counter()

        # 3.1 全语料计数（不跨越边界，不跨越空序列）
        for seq in sequences:
            if len(seq) >= 2:
                pair_counter.update(zip(seq, seq[1:]))

        if not pair_counter:
            break  # 没有可合并的 pair

        (best_l, best_r), _ = pair_counter.most_common(1)[0]
        merges.append((best_l, best_r))
        new_tok = best_l + best_r

        # 3.2 在所有序列里应用一次贪心合并
        for i, seq in enumerate(sequences):
            if len(seq) < 2:
                continue
            out: List[bytes] = []
            j = 0
            while j < len(seq):
                if j + 1 < len(seq) and seq[j] == best_l and seq[j + 1] == best_r:
                    out.append(new_tok)
                    j += 2
                else:
                    out.append(seq[j])
                    j += 1
            sequences[i] = out

        if step % 500 == 0:
            (best_l, best_r), freq = pair_counter.most_common(1)[0]
            print(f"[BPE] Step {step}/{max_new_tokens}, best_pair={best_l+best_r}, freq={freq}")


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

    return vocab, merges

vocab, merges = train_bpe(
    input_path=r"D:\Projects\assignment1-basics\data\TinyStoriesV2-GPT4-valid.txt",
    vocab_size=10000,
    special_tokens=["<|endoftext|>"],
)
print(f"Vocab size: {len(vocab)}")
for i in range(10):
    print(f"Token {i}: {vocab[i]}")