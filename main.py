"""
主入口：训练 或 加载已有权重做推理。

  python main.py train [--quick] [--small] [--epochs N]
  python main.py test [-c tiny_transformer_lm.pt] [-p "789+987="] [-p "12+34="]
"""
import argparse

from train import (
    build_train_argparser,
    load_model_from_checkpoint,
    resolve_checkpoint_path,
    run_inference_on_prompts,
    run_train,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="字符级加法 Transformer：训练 / 仅推理")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser(
        "train",
        help="从头训练或重新训练（覆盖保存检查点）",
        parents=[build_train_argparser()],
    )

    p_test = sub.add_parser("test", help="加载已有 .pt，对给定算式前缀做自回归测试")
    p_test.add_argument(
        "--checkpoint",
        "-c",
        default="tiny_transformer_lm.pt",
        help="检查点路径（默认 tiny_transformer_lm.pt，可在当前目录或本程序目录下）",
    )
    p_test.add_argument(
        "--prompt",
        "-p",
        action="append",
        dest="prompts",
        help='算式前缀，须为 "a+b=" 形式，可多次指定（默认: 123+456=）',
    )

    args = parser.parse_args()

    if args.command == "train":
        run_train(args)
        return

    prompts = args.prompts
    if not prompts:
        prompts = ["123+456="]
    ckpt = resolve_checkpoint_path(args.checkpoint)
    print("设备: 从", ckpt, "加载", flush=True)
    model = load_model_from_checkpoint(args.checkpoint)
    run_inference_on_prompts(model, prompts)


if __name__ == "__main__":
    main()
