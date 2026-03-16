"""
train.py - 학습 실행 스크립트

사용법:
  # 기본 (EVA-02 Large, 5-Fold)
  python train.py

  # 특정 프리셋
  python train.py --preset eva02_large

  # 멀티 아키텍처 학습
  python train.py --preset eva02_large
  python train.py --preset convnextv2_large
  python train.py --preset caformer_b36

  # 커스텀 설정
  python train.py --preset eva02_large --epochs 40 --batch_size 6 --lr 3e-5
"""
import argparse
import os
import sys

# 프로젝트 루트를 sys.path에 추가
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import Config, MODEL_PRESETS
from src.trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description="구조물 안정성 예측 - 학습")
    parser.add_argument(
        "--preset", type=str, default="eva02_large",
        choices=list(MODEL_PRESETS.keys()),
        help="모델 프리셋 선택",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--n_folds", type=int, default=None)
    parser.add_argument("--folds", type=str, default=None, help="학습할 폴드 (e.g. '0,1,2')")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--no_ema", action="store_true")
    parser.add_argument("--no_mixup", action="store_true")
    parser.add_argument("--label_smoothing", type=float, default=None)
    parser.add_argument("--grad_accum", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    # 아키텍처별 output 디렉토리 분리
    base_output = os.path.join(
        r"c:\Users\SYJ\Desktop\데이컨 공모전\outputs", args.preset
    )

    # Config 생성
    overrides = {"output_dir": base_output}
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.lr is not None:
        overrides["lr"] = args.lr
    if args.n_folds is not None:
        overrides["n_folds"] = args.n_folds
    if args.folds is not None:
        overrides["train_folds"] = [int(f) for f in args.folds.split(",")]
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.no_ema:
        overrides["use_ema"] = False
    if args.no_mixup:
        overrides["use_mixup"] = False
    if args.label_smoothing is not None:
        overrides["label_smoothing"] = args.label_smoothing
    if args.grad_accum is not None:
        overrides["grad_accum_steps"] = args.grad_accum
    if args.num_workers is not None:
        overrides["num_workers"] = args.num_workers

    cfg = Config.from_preset(args.preset, **overrides)

    print(f"\n{'='*60}")
    print(f"  구조물 안정성 예측 - 학습 시작")
    print(f"{'='*60}")
    print(f"  모델: {cfg.model_name}")
    print(f"  이미지 크기: {cfg.img_size}")
    print(f"  배치: {cfg.batch_size} x {cfg.grad_accum_steps} = {cfg.batch_size * cfg.grad_accum_steps}")
    print(f"  Epochs: {cfg.epochs}")
    print(f"  LR: {cfg.lr:.2e} (head: {cfg.lr * cfg.head_lr_mult:.2e})")
    print(f"  Folds: {cfg.train_folds}")
    print(f"  Output: {cfg.output_dir}")
    print(f"{'='*60}\n")

    trainer = Trainer(cfg)
    results = trainer.run()

    return results


if __name__ == "__main__":
    main()
