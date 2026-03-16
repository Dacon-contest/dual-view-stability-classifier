"""
predict.py - 추론 및 제출 파일 생성 스크립트

사용법:
  # 단일 아키텍처 앙상블 (폴드 앙상블 + TTA)
  python predict.py --preset eva02_large

  # 멀티 아키텍처 앙상블
  python predict.py --multi_arch

  # TTA 비활성화
  python predict.py --preset eva02_large --no_tta
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import Config, MODEL_PRESETS
from src.dataset import load_test_df
from src.inference import Inferencer


def parse_args():
    parser = argparse.ArgumentParser(description="구조물 안정성 예측 - 추론")
    parser.add_argument(
        "--preset", type=str, default="eva02_large",
        choices=list(MODEL_PRESETS.keys()),
        help="단일 아키텍처 추론 시 프리셋",
    )
    parser.add_argument(
        "--multi_arch", action="store_true",
        help="멀티 아키텍처 앙상블 모드",
    )
    parser.add_argument("--no_tta", action="store_true", help="TTA 비활성화")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--output", type=str, default=None,
        help="제출 파일 경로 (기본: outputs/submission.csv)",
    )
    parser.add_argument(
        "--clip_eps", type=float, default=0.005,
        help="확률 클리핑 엡실론 (LogLoss 안정화)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    base_output = r"c:\Users\SYJ\Desktop\데이컨 공모전\outputs"

    if args.multi_arch:
        # 멀티 아키텍처 앙상블
        cfg = Config(
            output_dir=base_output,
            use_tta=not args.no_tta,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        print(f"\n{'='*60}")
        print(f"  멀티 아키텍처 앙상블 추론")
        print(f"  아키텍처: {cfg.ensemble_presets}")
        print(f"  TTA: {cfg.use_tta}")
        print(f"{'='*60}\n")

        test_df = load_test_df(cfg)
        inferencer = Inferencer(cfg)
        probs = inferencer.predict_multi_architecture(test_df)
    else:
        # 단일 아키텍처 폴드 앙상블
        arch_dir = os.path.join(base_output, args.preset)
        cfg = Config.from_preset(
            args.preset,
            output_dir=arch_dir,
            use_tta=not args.no_tta,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        print(f"\n{'='*60}")
        print(f"  단일 아키텍처 폴드 앙상블 추론")
        print(f"  모델: {cfg.model_name}")
        print(f"  이미지 크기: {cfg.img_size}")
        print(f"  TTA: {cfg.use_tta}")
        print(f"{'='*60}\n")

        test_df = load_test_df(cfg)
        inferencer = Inferencer(cfg)
        probs = inferencer.predict_fold_ensemble(test_df)

    # 제출 파일 생성
    output_path = args.output or os.path.join(base_output, "submission.csv")
    Inferencer.create_submission(test_df, probs, output_path, clip_eps=args.clip_eps)

    print(f"\n  완료!")


if __name__ == "__main__":
    main()
