"""
utils.py - 유틸리티 함수 모음 (시드, 메트릭, 로깅, EMA 등)
"""
import os
import random
import logging
import copy
from typing import Optional

import numpy as np
import torch
import torch.nn as nn


# ──────────────────────── 시드 고정 ────────────────────────
def set_seed(seed: int = 42):
    """재현성을 위한 전역 시드 고정"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ──────────────────────── 메트릭 ────────────────────────
def compute_logloss(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-15) -> float:
    """
    대회 평가 산식과 동일한 LogLoss 계산.
    y_true: (N, 2) one-hot  |  y_pred: (N, 2) probabilities
    """
    y_pred = np.clip(y_pred, eps, 1 - eps)
    y_pred = y_pred / np.sum(y_pred, axis=1, keepdims=True)
    loss = -np.sum(y_true * np.log(y_pred), axis=1)
    return float(np.mean(loss))


def labels_to_onehot(labels: np.ndarray, num_classes: int = 2) -> np.ndarray:
    """정수 라벨 → one-hot 변환"""
    onehot = np.zeros((len(labels), num_classes), dtype=np.float32)
    onehot[np.arange(len(labels)), labels] = 1.0
    return onehot


# ──────────────────────── AverageMeter ────────────────────────
class AverageMeter:
    """학습 중 loss/metric 이동 평균 추적"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


# ──────────────────────── ModelEMA ────────────────────────
class ModelEMA:
    """
    Exponential Moving Average of model parameters.
    학습 안정성 및 일반화 향상.
    """

    def __init__(self, model: nn.Module, decay: float = 0.9998):
        self.decay = decay
        self.ema_model = copy.deepcopy(model)
        self.ema_model.eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        for ema_p, model_p in zip(self.ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(self.decay).add_(model_p.data, alpha=1.0 - self.decay)

    def state_dict(self):
        return self.ema_model.state_dict()

    def load_state_dict(self, state_dict):
        self.ema_model.load_state_dict(state_dict)

    def module(self) -> nn.Module:
        return self.ema_model


# ──────────────────────── Mixup / CutMix (Dual-View) ────────────────────────
def rand_bbox(size, lam):
    """CutMix용 랜덤 박스 좌표 생성"""
    H, W = size[2], size[3]
    cut_rat = np.sqrt(1.0 - lam)
    cut_h = int(H * cut_rat)
    cut_w = int(W * cut_rat)
    cy = np.random.randint(H)
    cx = np.random.randint(W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    y2 = np.clip(cy + cut_h // 2, 0, H)
    x1 = np.clip(cx - cut_w // 2, 0, W)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    return y1, x1, y2, x2


def dual_view_mixup(front, top, labels, alpha=0.3):
    """두 뷰 이미지에 동일한 lambda로 Mixup 적용"""
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = front.size(0)
    index = torch.randperm(batch_size, device=front.device)
    mixed_front = lam * front + (1 - lam) * front[index]
    mixed_top = lam * top + (1 - lam) * top[index]
    return mixed_front, mixed_top, labels, labels[index], lam


def dual_view_cutmix(front, top, labels, alpha=1.0):
    """두 뷰 이미지에 동일한 영역으로 CutMix 적용"""
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = front.size(0)
    index = torch.randperm(batch_size, device=front.device)
    y1, x1, y2, x2 = rand_bbox(front.size(), lam)
    front[:, :, y1:y2, x1:x2] = front[index, :, y1:y2, x1:x2]
    top[:, :, y1:y2, x1:x2] = top[index, :, y1:y2, x1:x2]
    lam = 1.0 - ((y2 - y1) * (x2 - x1) / (front.size(-2) * front.size(-1)))
    return front, top, labels, labels[index], lam


def apply_mix(front, top, labels, cfg):
    """확률적으로 Mixup 또는 CutMix 선택 적용"""
    if np.random.rand() > cfg.mix_prob:
        return front, top, labels, labels, 1.0
    if np.random.rand() < 0.5:
        return dual_view_mixup(front, top, labels, cfg.mixup_alpha)
    else:
        return dual_view_cutmix(front, top, labels, cfg.cutmix_alpha)


# ──────────────────────── 로깅 ────────────────────────
def get_logger(name: str, log_file: Optional[str] = None) -> logging.Logger:
    """콘솔 + 파일 로거 생성 (unbuffered)"""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", datefmt="%H:%M:%S")

    # 콘솔 핸들러 (flush 강제)
    import sys
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    if log_file:
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger
