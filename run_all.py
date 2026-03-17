"""
run_all.py - 전체 파이프라인 실행 (멀티 아키텍처 학습 → 앙상블 추론)

사용법:
  # 전체 파이프라인 (3 아키텍처 학습 + 앙상블)
  python run_all.py

  # 단일 아키텍처만
  python run_all.py --presets eva02_large

  # 특정 아키텍처들만
  python run_all.py --presets eva02_large convnextv2_large
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.config import Config, MODEL_PRESETS
from src.trainer import Trainer
from src.inference import Inferencer
from src.dataset import load_test_df


def parse_args():
    parser = argparse.ArgumentParser(description="전체 파이프라인 실행")
    parser.add_argument(
        "--presets", nargs="+",
        default=["eva02_large", "convnextv2_large", "caformer_b36"],
        choices=list(MODEL_PRESETS.keys()),
        help="학습할 아키텍처 리스트",
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=24)
    parser.add_argument("--no_tta", action="store_true")
    parser.add_argument("--skip_train", action="store_true", help="학습 스킵, 추론만")
    parser.add_argument("--num_workers", type=int, default=4)
    return parser.parse_args()


def main():
    args = parse_args()
    base_output = r"c:\Users\SYJ\Desktop\데이컨 공모전\outputs"
    os.makedirs(base_output, exist_ok=True)

    total_start = time.time()
    all_results = {}

    # ──────── 1. 학습 ────────
    if not args.skip_train:
        for preset_name in args.presets:
            print(f"\n{'='*70}")
            print(f"  [{preset_name}] 학습 시작")
            print(f"{'='*70}")

            arch_dir = os.path.join(base_output, preset_name)
            cfg = Config.from_preset(
                preset_name,
                output_dir=arch_dir,
                epochs=args.epochs,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )
            trainer = Trainer(cfg)
            results = trainer.run()
            all_results[preset_name] = results

    # ──────── 2. 추론 (멀티 아키텍처 앙상블) ────────
    print(f"\n{'='*70}")
    print(f"  앙상블 추론 시작")
    print(f"{'='*70}")

    # 실제 학습 완료된 아키텍처만 앙상블
    available_presets = []
    for p in args.presets:
        arch_dir = os.path.join(base_output, p)
        if os.path.isdir(arch_dir) and any(
            f.startswith("best_fold") for f in os.listdir(arch_dir)
        ):
            available_presets.append(p)
        else:
            print(f"  [SKIP] {p}: 체크포인트 없음")

    if not available_presets:
        print("  앙상블할 모델이 없습니다!")
        return

    cfg = Config(
        output_dir=base_output,
        use_tta=not args.no_tta,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        ensemble_presets=available_presets,
    )
    test_df = load_test_df(cfg)

    if len(available_presets) > 1:
        # 멀티 아키텍처 앙상블
        inferencer = Inferencer(cfg)
        probs = inferencer.predict_multi_architecture(test_df)
        output_name = "submission_ensemble.csv"
    else:
        # 단일 아키텍처
        preset = available_presets[0]
        arch_dir = os.path.join(base_output, preset)
        arch_cfg = Config.from_preset(
            preset,
            output_dir=arch_dir,
            use_tta=not args.no_tta,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
        inferencer = Inferencer(arch_cfg)
        probs = inferencer.predict_fold_ensemble(test_df, arch_dir)
        output_name = f"submission_{preset}.csv"

    submission_path = os.path.join(base_output, output_name)
    Inferencer.create_submission(test_df, probs, submission_path)

    elapsed = time.time() - total_start
    print(f"\n{'='*70}")
    print(f"  전체 파이프라인 완료! ({elapsed/60:.1f}분)")
    print(f"  제출 파일: {submission_path}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
