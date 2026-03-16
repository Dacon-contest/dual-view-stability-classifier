"""
trainer.py - K-Fold 학습 엔진

주요 기능:
  - StratifiedKFold 교차 검증
  - AMP(FP16) 혼합 정밀도
  - Gradient Accumulation
  - Mixup / CutMix (dual-view)
  - EMA (Exponential Moving Average)
  - Cosine Annealing + Warm-up 스케줄러
  - Early Stopping
  - 폴드별 최적 모델 저장
"""
import os
import time
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from sklearn.model_selection import StratifiedKFold

from .config import Config
from .dataset import StructureDataset, load_train_dev_df, LABEL_MAP
from .augmentation import get_train_transforms, get_val_transforms
from .model import build_model
from .utils import (
    set_seed, get_logger, AverageMeter, ModelEMA,
    compute_logloss, labels_to_onehot, apply_mix,
)


class Trainer:
    """K-Fold 학습 관리자"""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.logger = get_logger(
            "Trainer",
            os.path.join(cfg.output_dir, "train.log"),
        )
        set_seed(cfg.seed)
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Model: {cfg.model_name} | img_size: {cfg.img_size}")

    # ──────────────────── 데이터 분할 ────────────────────
    def _create_folds(self, df: pd.DataFrame):
        """StratifiedKFold 분할 (source-aware)"""
        skf = StratifiedKFold(
            n_splits=self.cfg.n_folds, shuffle=True, random_state=self.cfg.seed
        )
        df["fold"] = -1
        # label 기반 stratification
        for fold_idx, (_, val_idx) in enumerate(skf.split(df, df["label"])):
            df.loc[val_idx, "fold"] = fold_idx
        return df

    # ──────────────────── 데이터로더 ────────────────────
    def _get_dataloaders(self, df: pd.DataFrame, fold: int):
        train_df = df[df["fold"] != fold].reset_index(drop=True)
        val_df = df[df["fold"] == fold].reset_index(drop=True)

        train_ds = StructureDataset(
            train_df, self.cfg.data_root,
            transform=get_train_transforms(self.cfg.img_size),
        )
        val_ds = StructureDataset(
            val_df, self.cfg.data_root,
            transform=get_val_transforms(self.cfg.img_size),
        )

        nw = self.cfg.num_workers

        train_loader = DataLoader(
            train_ds,
            batch_size=self.cfg.batch_size,
            shuffle=True,
            num_workers=nw,
            pin_memory=True,
            drop_last=True,
            persistent_workers=(nw > 0),
            prefetch_factor=2 if nw > 0 else None,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=self.cfg.batch_size * 2,
            shuffle=False,
            num_workers=nw,
            pin_memory=True,
            persistent_workers=(nw > 0),
            prefetch_factor=2 if nw > 0 else None,
        )
        return train_loader, val_loader

    # ──────────────────── 1 에폭 학습 ────────────────────
    def _train_one_epoch(
        self,
        model: nn.Module,
        loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler,
        scaler: Optional[torch.amp.GradScaler],
        ema: Optional[ModelEMA],
        epoch: int,
    ) -> float:
        model.train()
        loss_meter = AverageMeter()
        criterion = nn.CrossEntropyLoss(label_smoothing=self.cfg.label_smoothing)
        optimizer.zero_grad()
        total_steps = len(loader)
        log_interval = max(1, total_steps // 5)  # 에폭 당 5번 중간 로그

        for step, (front, top, labels) in enumerate(loader):
            front = front.to(self.device, non_blocking=True)
            top = top.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # Mixup / CutMix
            if self.cfg.use_mixup:
                front, top, labels_a, labels_b, lam = apply_mix(
                    front, top, labels, self.cfg
                )
                use_mix = (lam < 1.0)
            else:
                use_mix = False

            with torch.amp.autocast("cuda", enabled=self.cfg.use_amp):
                logits = model(front, top)
                if use_mix:
                    loss = lam * criterion(logits, labels_a) + \
                           (1 - lam) * criterion(logits, labels_b)
                else:
                    loss = criterion(logits, labels)
                loss = loss / self.cfg.grad_accum_steps

            if self.cfg.use_amp and scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            if (step + 1) % self.cfg.grad_accum_steps == 0:
                if self.cfg.use_amp and scaler is not None:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(
                        model.parameters(), self.cfg.max_grad_norm
                    )
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    nn.utils.clip_grad_norm_(
                        model.parameters(), self.cfg.max_grad_norm
                    )
                    optimizer.step()
                optimizer.zero_grad()
                scheduler.step()

                if ema is not None:
                    ema.update(model)

            loss_meter.update(loss.item() * self.cfg.grad_accum_steps, front.size(0))

            # 중간 진행 로그
            if (step + 1) % log_interval == 0:
                self.logger.info(
                    f"    [Epoch {epoch+1}] Step {step+1}/{total_steps} | "
                    f"loss={loss_meter.avg:.4f}"
                )

        return loss_meter.avg

    # ──────────────────── 검증 ────────────────────
    @torch.no_grad()
    def _validate(self, model: nn.Module, loader: DataLoader) -> tuple:
        model.eval()
        all_preds = []
        all_labels = []

        for front, top, labels in loader:
            front = front.to(self.device, non_blocking=True)
            top = top.to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=self.cfg.use_amp):
                logits = model(front, top)

            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_preds.append(probs)
            all_labels.append(labels.numpy())

        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        onehot = labels_to_onehot(all_labels, self.cfg.num_classes)
        logloss = compute_logloss(onehot, all_preds)
        return logloss, all_preds, all_labels

    # ──────────────────── 스케줄러 생성 ────────────────────
    def _create_scheduler(self, optimizer, steps_per_epoch: int):
        warmup_steps = self.cfg.warmup_epochs * steps_per_epoch
        total_steps = self.cfg.epochs * steps_per_epoch
        cosine_steps = max(total_steps - warmup_steps, 1)

        warmup = LinearLR(
            optimizer, start_factor=0.01, total_iters=warmup_steps
        )
        cosine = CosineAnnealingLR(
            optimizer, T_max=cosine_steps, eta_min=self.cfg.min_lr
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_steps],
        )
        return scheduler

    # ──────────────────── 폴드 학습 ────────────────────
    def _train_fold(self, df: pd.DataFrame, fold: int) -> dict:
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"Fold {fold} 시작")
        self.logger.info(f"{'='*60}")

        set_seed(self.cfg.seed + fold)
        train_loader, val_loader = self._get_dataloaders(df, fold)

        # 모델 생성
        model = build_model(self.cfg).to(self.device)
        param_groups = model.get_optimizer_params(self.cfg)
        optimizer = torch.optim.AdamW(param_groups)

        steps_per_epoch = len(train_loader) // self.cfg.grad_accum_steps
        scheduler = self._create_scheduler(optimizer, steps_per_epoch)

        scaler = torch.amp.GradScaler("cuda") if self.cfg.use_amp else None
        ema = ModelEMA(model, self.cfg.ema_decay) if self.cfg.use_ema else None

        best_logloss = float("inf")
        patience_counter = 0
        best_path = os.path.join(
            self.cfg.output_dir, f"best_fold{fold}.pt"
        )

        for epoch in range(self.cfg.epochs):
            t0 = time.time()

            train_loss = self._train_one_epoch(
                model, train_loader, optimizer, scheduler, scaler, ema, epoch
            )

            # 검증: EMA 모델 사용 (있으면)
            val_model = ema.module() if ema is not None else model
            val_logloss, _, _ = self._validate(val_model, val_loader)

            elapsed = time.time() - t0
            lr_now = optimizer.param_groups[0]["lr"]
            self.logger.info(
                f"  Epoch {epoch+1:02d}/{self.cfg.epochs} | "
                f"train_loss={train_loss:.4f} | val_logloss={val_logloss:.4f} | "
                f"lr={lr_now:.2e} | time={elapsed:.0f}s"
            )

            # Best 모델 저장
            if val_logloss < best_logloss:
                best_logloss = val_logloss
                patience_counter = 0
                save_dict = {
                    "model_state_dict": (
                        ema.state_dict() if ema is not None
                        else model.state_dict()
                    ),
                    "fold": fold,
                    "epoch": epoch,
                    "val_logloss": val_logloss,
                    "config": {
                        "model_name": self.cfg.model_name,
                        "img_size": self.cfg.img_size,
                        "num_classes": self.cfg.num_classes,
                        "drop_rate": self.cfg.drop_rate,
                        "drop_path_rate": self.cfg.drop_path_rate,
                    },
                }
                torch.save(save_dict, best_path)
                self.logger.info(f"  ★ Best model saved: {val_logloss:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= self.cfg.early_stopping_patience:
                    self.logger.info(f"  Early stopping at epoch {epoch+1}")
                    break

        self.logger.info(f"Fold {fold} 완료 | Best LogLoss: {best_logloss:.4f}")

        # 메모리 정리
        del model, optimizer, scheduler, scaler, ema
        torch.cuda.empty_cache()

        return {"fold": fold, "best_logloss": best_logloss, "checkpoint": best_path}

    # ──────────────────── 전체 학습 실행 ────────────────────
    def run(self) -> list:
        """전체 K-Fold 학습 수행"""
        df = load_train_dev_df(self.cfg)
        df = self._create_folds(df)

        self.logger.info(f"총 데이터: {len(df)} | 라벨분포: {df['label'].value_counts().to_dict()}")
        self.logger.info(f"소스분포: {df['source'].value_counts().to_dict()}")
        self.logger.info(f"학습 Folds: {self.cfg.train_folds}")

        results = []
        for fold in self.cfg.train_folds:
            result = self._train_fold(df, fold)
            results.append(result)

        # 전체 결과 요약
        avg_logloss = np.mean([r["best_logloss"] for r in results])
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"전체 CV LogLoss 평균: {avg_logloss:.4f}")
        for r in results:
            self.logger.info(f"  Fold {r['fold']}: {r['best_logloss']:.4f}")
        self.logger.info(f"{'='*60}")

        return results
