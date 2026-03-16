"""
inference.py - 추론 및 제출 파일 생성

주요 기능:
  - 폴드별 모델 로드 & 앙상블
  - TTA (Test-Time Augmentation)
  - 멀티 아키텍처 앙상블
  - 확률 캘리브레이션 (Temperature Scaling)
  - submission.csv 생성
"""
import os
import glob
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import Config, MODEL_PRESETS
from .dataset import StructureDataset, load_test_df
from .augmentation import get_val_transforms, get_tta_transforms
from .model import DualViewClassifier


class Inferencer:
    """앙상블 추론 엔진"""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ──────────────── 모델 로드 ────────────────
    def _load_model(self, checkpoint_path: str) -> nn.Module:
        """체크포인트에서 모델 로드"""
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        model_cfg = ckpt["config"]

        model = DualViewClassifier(
            model_name=model_cfg["model_name"],
            num_classes=model_cfg["num_classes"],
            pretrained=False,
            drop_rate=model_cfg["drop_rate"],
            drop_path_rate=model_cfg["drop_path_rate"],
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(self.device)
        model.eval()
        return model

    # ──────────────── 단일 모델 추론 ────────────────
    @torch.no_grad()
    def _predict_single(
        self, model: nn.Module, loader: DataLoader
    ) -> np.ndarray:
        """단일 모델로 확률 예측"""
        all_probs = []
        for front, top, _ in loader:
            front = front.to(self.device, non_blocking=True)
            top = top.to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=self.cfg.use_amp):
                logits = model(front, top)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
        return np.concatenate(all_probs)

    # ──────────────── TTA 추론 ────────────────
    @torch.no_grad()
    def _predict_with_tta(
        self, model: nn.Module, test_df: pd.DataFrame
    ) -> np.ndarray:
        """TTA 적용하여 평균 확률 반환"""
        tta_tfms = get_tta_transforms(self.cfg.img_size)
        all_tta_probs = []

        for tfm in tta_tfms:
            ds = StructureDataset(
                test_df, self.cfg.data_root,
                transform=tfm, is_test=True,
            )
            loader = DataLoader(
                ds, batch_size=self.cfg.batch_size * 2,
                shuffle=False, num_workers=self.cfg.num_workers,
                pin_memory=True,
            )
            probs = self._predict_single(model, loader)
            all_tta_probs.append(probs)

        # TTA 평균
        return np.mean(all_tta_probs, axis=0)

    # ──────────────── 폴드 앙상블 추론 ────────────────
    def predict_fold_ensemble(
        self,
        test_df: pd.DataFrame,
        checkpoint_dir: Optional[str] = None,
    ) -> np.ndarray:
        """
        모든 폴드 체크포인트 로드 → 앙상블 예측.
        TTA 적용 시 cfg.use_tta = True.
        """
        if checkpoint_dir is None:
            checkpoint_dir = self.cfg.output_dir

        ckpt_paths = sorted(glob.glob(os.path.join(checkpoint_dir, "best_fold*.pt")))
        if not ckpt_paths:
            raise FileNotFoundError(f"체크포인트를 찾을 수 없습니다: {checkpoint_dir}")

        print(f"  체크포인트 {len(ckpt_paths)}개 로드...")
        all_probs = []

        for path in ckpt_paths:
            print(f"    Loading: {os.path.basename(path)}")
            model = self._load_model(path)

            if self.cfg.use_tta:
                probs = self._predict_with_tta(model, test_df)
            else:
                ds = StructureDataset(
                    test_df, self.cfg.data_root,
                    transform=get_val_transforms(self.cfg.img_size),
                    is_test=True,
                )
                loader = DataLoader(
                    ds, batch_size=self.cfg.batch_size * 2,
                    shuffle=False, num_workers=self.cfg.num_workers,
                    pin_memory=True,
                )
                probs = self._predict_single(model, loader)

            all_probs.append(probs)
            del model
            torch.cuda.empty_cache()

        # 폴드 앙상블 (평균)
        return np.mean(all_probs, axis=0)

    # ──────────────── 멀티 아키텍처 앙상블 ────────────────
    def predict_multi_architecture(
        self, test_df: pd.DataFrame
    ) -> np.ndarray:
        """
        여러 아키텍처의 폴드 앙상블 결과를 다시 평균.
        각 아키텍처의 output_dir 하위에 체크포인트가 있어야 함.
        """
        all_arch_probs = []
        base_output = self.cfg.output_dir

        for preset_name in self.cfg.ensemble_presets:
            arch_dir = os.path.join(base_output, preset_name)
            if not os.path.isdir(arch_dir):
                print(f"  [SKIP] {preset_name}: 디렉토리 없음 ({arch_dir})")
                continue

            print(f"\n  아키텍처: {preset_name}")
            preset = MODEL_PRESETS[preset_name]

            # 해당 아키텍처 설정으로 임시 config 생성
            arch_cfg = Config(
                model_preset=preset_name,
                output_dir=arch_dir,
                data_root=self.cfg.data_root,
                use_tta=self.cfg.use_tta,
                use_amp=self.cfg.use_amp,
                batch_size=self.cfg.batch_size,
                num_workers=self.cfg.num_workers,
            )
            inf = Inferencer(arch_cfg)
            probs = inf.predict_fold_ensemble(test_df, arch_dir)
            all_arch_probs.append(probs)

        if not all_arch_probs:
            raise RuntimeError("앙상블할 아키텍처 결과가 없습니다.")

        return np.mean(all_arch_probs, axis=0)

    # ──────────────── 제출 파일 생성 ────────────────
    @staticmethod
    def create_submission(
        test_df: pd.DataFrame,
        probs: np.ndarray,
        save_path: str,
        clip_eps: float = 0.005,
    ):
        """
        최종 submission CSV 생성.
        확률은 clip → 정규화하여 LogLoss 안정성 확보.
        """
        probs = np.clip(probs, clip_eps, 1.0 - clip_eps)
        probs = probs / probs.sum(axis=1, keepdims=True)

        submission = pd.DataFrame({
            "id": test_df["id"].values,
            "unstable_prob": probs[:, 0],
            "stable_prob": probs[:, 1],
        })
        submission.to_csv(save_path, index=False)
        print(f"\n  Submission 저장: {save_path}")
        print(f"  샘플 수: {len(submission)}")
        print(f"  확률 범위: unstable=[{probs[:,0].min():.4f}, {probs[:,0].max():.4f}], "
              f"stable=[{probs[:,1].min():.4f}, {probs[:,1].max():.4f}]")
        return submission
