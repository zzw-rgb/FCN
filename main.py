import argparse
from pathlib import Path

import torch

import config as cfg
from train import run_predict


def parse_args():
    """单张图片测试脚本的命令行参数。

    这个文件只负责测试图片，不负责训练。
    如果不传参数，会默认读取项目根目录下的 test.jpg，并尝试加载
    weights/best_fcn_resnet50.pth。
    """
    parser = argparse.ArgumentParser(description="Test FCN-ResNet50 on one image")
    parser.add_argument("--image", default=str(cfg.PROJECT_ROOT / "test.jpg"))
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--data-root", default=str(cfg.DATA_ROOT))
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--image-size", type=int, nargs=2, default=list(cfg.IMAGE_SIZE))
    parser.add_argument("--weights-dir", default=str(cfg.WEIGHTS_DIR))
    parser.add_argument("--out-dir", default=str(cfg.OUT_DIR))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def main():
    args = parse_args()

    # Path 先规范化一次，避免 Windows 下相对路径和反斜杠带来的小问题。
    args.image = str(Path(args.image))

    # 复用 train.py 中已经写好的预测逻辑：
    # 读取图片 -> resize/normalize -> 模型推理 -> 保存 mask 和 overlay。
    run_predict(args)


if __name__ == "__main__":
    main()
