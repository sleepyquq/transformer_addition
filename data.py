"""
字符级多位数加法数据集：0-9, +, =, 空格 padding。格式 a+b=结果
"""
import random
from typing import List, Tuple

# 字符表：数字、符号、空格（padding）
CHARS = list("0123456789+= ")
STOI = {c: i for i, c in enumerate(CHARS)}
ITOS = {i: c for i, c in enumerate(CHARS)}
PAD_IDX = STOI[" "]
VOCAB_SIZE = len(CHARS)


def _sample_one(max_len: int, rng: random.Random) -> str:
    """随机生成一条 a+b=结果，长度不超过 max_len（0..9999 便于模型收敛，仍为多位数加法）。"""
    for _ in range(1000):
        a = rng.randint(0, 9999)
        b = rng.randint(0, 9999)
        s = f"{a}+{b}={a + b}"
        if len(s) <= max_len:
            return s
    return "0+0=0"


def encode(s: str, max_len: int) -> List[int]:
    ids = [STOI[c] for c in s]
    if len(ids) > max_len:
        raise ValueError(f"序列过长: {len(ids)} > {max_len}")
    while len(ids) < max_len:
        ids.append(PAD_IDX)
    return ids


def decode(ids: List[int]) -> str:
    return "".join(ITOS[i] for i in ids).rstrip()


def make_dataset(
    n_train: int = 20_000,
    n_val: int = 2_000,
    max_len: int = 16,
    seed: int = 42,
) -> Tuple[List[List[int]], List[List[int]]]:
    """
    生成训练集与验证集（token id 序列，已 padding 到 max_len）。
    训练集 n_train 条，验证集 n_val 条。
    """
    rng_train = random.Random(seed)
    rng_val = random.Random(seed + 1)

    def gen(n: int, rng: random.Random) -> List[List[int]]:
        return [encode(_sample_one(max_len, rng), max_len) for _ in range(n)]

    train = gen(n_train, rng_train)
    val = gen(n_val, rng_val)
    return train, val


if __name__ == "__main__":
    tr, va = make_dataset(100, 20, 16, 0)
    print("样例:", decode(tr[0]), "| len ids", len(tr[0]))
