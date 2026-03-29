"""
训练 TinyTransformerLM，记录 train/val loss，绘制曲线，自回归测试。
用法: python train.py  |  python main.py train
也可: python main.py test -c tiny_transformer_lm.pt -p "789+987="
"""
import argparse
import os
import re
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import ITOS, PAD_IDX, VOCAB_SIZE, encode, make_dataset
from model import TinyTransformerLM

MAX_LEN = 16
N_TRAIN_DEFAULT = 20_000
N_VAL_DEFAULT = 2_000
BATCH_SIZE = 256
EPOCHS_DEFAULT = 60
LR = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def collate_batch(batch):
    x = torch.tensor(batch, dtype=torch.long)
    return x


def run_epoch(model, loader, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss = 0.0
    n_tokens = 0
    ce = nn.CrossEntropyLoss(ignore_index=PAD_IDX, reduction="sum")

    for batch in loader:
        batch = batch.to(DEVICE)
        logits = model(batch)
        logits_flat = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))
        targets = batch[:, 1:].contiguous().view(-1)
        loss = ce(logits_flat, targets)

        if train:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item()
        n_tokens += (targets != PAD_IDX).sum().item()

    return total_loss / max(n_tokens, 1)


@torch.no_grad()
def autoregressive_generate(model, prefix: str) -> str:
    """
    自回归生成：输入前缀（如 123+456=），返回答案数字串。
    由前缀解析 a、b，答案位数为 len(str(a+b))，逐步贪心预测，与作业示例一致。
    """
    model.eval()
    prefix = prefix.strip()
    m = re.match(r"^(\d+)\+(\d+)=$", prefix)
    if m is None:
        raise ValueError("前缀格式应为 a+b=，例如 123+456=")
    a, b = int(m.group(1)), int(m.group(2))
    n_ans = len(str(a + b))

    ids = [encode(c, 1)[0] for c in prefix if c != " "]
    if len(ids) + n_ans > MAX_LEN:
        raise ValueError("前缀过长或答案位数超出 max_len")

    chars = []
    for _ in range(n_ans):
        cur = ids + [PAD_IDX] * (MAX_LEN - len(ids))
        inp = torch.tensor([cur], dtype=torch.long, device=DEVICE)
        logits = model(inp)
        pos = len(ids) - 1
        next_id = int(logits[0, pos].argmax().item())
        ids.append(next_id)
        if next_id in range(10):
            chars.append(ITOS[next_id])
        else:
            chars.append("?")

    return "".join(chars)


def resolve_checkpoint_path(path: str) -> str:
    """支持相对当前工作目录或本模块所在目录下的权重路径。"""
    if os.path.isabs(path) and os.path.isfile(path):
        return path
    if os.path.isfile(path):
        return os.path.abspath(path)
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    if os.path.isfile(here):
        return here
    return path


def load_model_from_checkpoint(ckpt_path: str) -> TinyTransformerLM:
    path = resolve_checkpoint_path(ckpt_path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到检查点: {ckpt_path}（已尝试 {path}）")
    try:
        ckpt = torch.load(path, map_location=DEVICE, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=DEVICE)

    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
        max_len_ckpt = int(ckpt.get("max_len", MAX_LEN))
        vocab_ckpt = int(ckpt.get("vocab_size", VOCAB_SIZE))
        arch = ckpt.get("arch")
    else:
        state = ckpt
        max_len_ckpt = MAX_LEN
        vocab_ckpt = VOCAB_SIZE
        arch = None

    arch_candidates = []
    if arch is not None:
        arch_candidates = [arch]
    else:
        # 兼容旧版未保存 arch 的 .pt：依次尝试当前项目的两种结构
        arch_candidates = [
            dict(d_model=256, n_heads=8, n_layers=6, d_ff=1024),
            dict(d_model=128, n_heads=4, n_layers=4, d_ff=512),
        ]

    last_err: Optional[Exception] = None
    for arch_i in arch_candidates:
        try:
            model = TinyTransformerLM(
                vocab_size=vocab_ckpt,
                max_len=max_len_ckpt,
                dropout=0.1,
                **arch_i,
            ).to(DEVICE)
            model.load_state_dict(state, strict=True)
            model.eval()
            return model
        except Exception as e:
            last_err = e
    raise ValueError(
        "无法加载检查点：既不是带 arch 的新格式，也与默认大/小模型结构均不匹配。"
    ) from last_err


def run_inference_on_prompts(model: TinyTransformerLM, prompts: Sequence[str]) -> None:
    for raw in prompts:
        p = raw.strip()
        m = re.match(r"^(\d+)\+(\d+)=$", p)
        expect = str(int(m.group(1)) + int(m.group(2))) if m else "?"
        try:
            out = autoregressive_generate(model, raw)
        except ValueError as e:
            print(f"输入： {raw!r}\n  错误: {e}\n")
            continue
        ok = "一致" if out == expect else "不一致"
        print(f"输入： {p!r}")
        print(f"模型输出：{out!r}  (期望: {expect}) [{ok}]\n")


def plot_losses(train_losses, val_losses, out_path: str):
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label="train loss")
    plt.plot(val_losses, label="val loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def build_train_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="训练 TinyTransformerLM（从头训练或重新训练）",
        add_help=False,
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="小规模快速验证（2000/200 样本，8 epoch）",
    )
    p.add_argument("--epochs", type=int, default=None, help="训练轮数（默认 60）")
    p.add_argument(
        "--small",
        action="store_true",
        help="使用较小模型 (d_model=128, 4 层)，CPU 上更快",
    )
    return p


def run_train(args: argparse.Namespace) -> None:
    n_train = N_TRAIN_DEFAULT
    n_val = N_VAL_DEFAULT
    epochs = EPOCHS_DEFAULT if args.epochs is None else args.epochs
    if args.quick:
        n_train, n_val, epochs = 2000, 200, 8
        if args.epochs is not None:
            epochs = args.epochs

    set_seed(42)

    root = os.path.dirname(os.path.abspath(__file__))
    out_png = os.path.join(root, "loss_curve.png")

    print("设备:", DEVICE, flush=True)
    print("Step 1: make_dataset()", flush=True)
    train_data, val_data = make_dataset(n_train, n_val, MAX_LEN, seed=42)
    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_batch,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_batch,
    )

    print("Step 2: TinyTransformerLM")
    if args.small:
        arch = dict(d_model=128, n_heads=4, n_layers=4, d_ff=512)
    else:
        arch = dict(d_model=256, n_heads=8, n_layers=6, d_ff=1024)
    model = TinyTransformerLM(
        vocab_size=VOCAB_SIZE,
        max_len=MAX_LEN,
        dropout=0.1,
        **arch,
    ).to(DEVICE)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    train_losses, val_losses = [], []
    print("Step 3: 训练", flush=True)
    for ep in range(1, epochs + 1):
        tl = run_epoch(model, train_loader, opt)
        vl = run_epoch(model, val_loader, None)
        sched.step()
        train_losses.append(tl)
        val_losses.append(vl)
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"epoch {ep:3d}  train_loss={tl:.4f}  val_loss={vl:.4f}")

    print("Step 4: 绘制 loss 曲线 ->", out_png)
    plot_losses(train_losses, val_losses, out_png)

    test_in = "123+456="
    out = autoregressive_generate(model, test_in)
    print("Step 5: 测试自回归生成")
    print(f"输入： {test_in!r}")
    print(f"模型输出：{out!r}  (期望: 579)")

    ckpt = os.path.join(root, "tiny_transformer_lm.pt")
    torch.save(
        {
            "model": model.state_dict(),
            "arch": arch,
            "max_len": MAX_LEN,
            "vocab_size": VOCAB_SIZE,
            "train_losses": train_losses,
            "val_losses": val_losses,
        },
        ckpt,
    )
    print("已保存:", ckpt)


def main_train_cli() -> None:
    parser = build_train_argparser()
    run_train(parser.parse_args())


if __name__ == "__main__":
    main_train_cli()
