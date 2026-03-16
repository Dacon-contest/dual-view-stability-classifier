"""
dataset.py - 구조물 안정성 예측 데이터셋 모듈

각 샘플은 front.png(정면)과 top.png(상면) 두 시점의 이미지를 포함하며,
라벨은 unstable(0) / stable(1)로 인코딩됩니다.
"""
import os
from typing import Optional, List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import albumentations as A


LABEL_MAP = {"unstable": 0, "stable": 1}
LABEL_INV = {v: k for k, v in LABEL_MAP.items()}


class StructureDataset(Dataset):
    """
    구조물 이중 시점(front+top) 이미지 데이터셋.

    Parameters
    ----------
    df : pd.DataFrame
        id, label 컬럼을 포함하는 데이터프레임.
    data_root : str
        train/, dev/, test/ 폴더의 상위 경로.
    transform : A.Compose, optional
        albumentations 변환 파이프라인.
    is_test : bool
        True이면 라벨 없이 이미지만 반환.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        data_root: str,
        transform: Optional[A.Compose] = None,
        is_test: bool = False,
    ):
        self.df = df.reset_index(drop=True)
        self.data_root = data_root
        self.transform = transform
        self.is_test = is_test

    def __len__(self) -> int:
        return len(self.df)

    def _get_folder(self, sample_id: str) -> str:
        """샘플 ID로부터 이미지 폴더 경로 결정"""
        if sample_id.startswith("TRAIN"):
            return os.path.join(self.data_root, "train", sample_id)
        elif sample_id.startswith("DEV"):
            return os.path.join(self.data_root, "dev", sample_id)
        elif sample_id.startswith("TEST"):
            return os.path.join(self.data_root, "test", sample_id)
        raise ValueError(f"Unknown sample ID prefix: {sample_id}")

    def _load_image(self, path: str) -> np.ndarray:
        """이미지 로드 (한글 경로 호환, BGR→RGB 변환)"""
        # cv2.imread는 한글 경로 미지원 → np.fromfile 우회
        buf = np.fromfile(path, dtype=np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"이미지를 찾을 수 없습니다: {path}")
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        sample_id = row["id"]
        folder = self._get_folder(sample_id)

        front_img = self._load_image(os.path.join(folder, "front.png"))
        top_img = self._load_image(os.path.join(folder, "top.png"))

        if self.transform is not None:
            front_img = self.transform(image=front_img)["image"]
            top_img = self.transform(image=top_img)["image"]

        if self.is_test:
            return front_img, top_img, sample_id

        label = LABEL_MAP[row["label"]]
        return front_img, top_img, torch.tensor(label, dtype=torch.long)


# ──────────────────────── 데이터 로딩 헬퍼 ────────────────────────
def load_train_dev_df(cfg) -> pd.DataFrame:
    """
    train.csv + dev.csv를 결합하여 단일 DataFrame 반환.
    cfg.oversample_dev > 1이면 dev 데이터를 오버샘플링.
    """
    train_df = pd.read_csv(cfg.train_csv)
    train_df["source"] = "train"

    dev_df = pd.read_csv(cfg.dev_csv)
    dev_df["source"] = "dev"

    # dev 오버샘플링 (도메인 균형)
    if cfg.oversample_dev > 1:
        dev_df = pd.concat([dev_df] * cfg.oversample_dev, ignore_index=True)

    combined = pd.concat([train_df, dev_df], ignore_index=True)
    return combined


def load_test_df(cfg) -> pd.DataFrame:
    """sample_submission.csv 기반으로 테스트 DataFrame 생성"""
    return pd.read_csv(cfg.sample_submission)
