"""
config.py - 학습/추론 설정 관리 모듈
"""
from dataclasses import dataclass, field
from typing import List, Optional
import os


# ──────────────────────── 모델 프리셋 ────────────────────────
MODEL_PRESETS = {
    "eva02_large": {
        "model_name": "eva02_large_patch14_448.mim_in22k_ft_in22k_in1k",
        "img_size": 448,
        "lr": 2e-5,
    },
    "eva02_clip": {
        "model_name": "eva02_large_patch14_clip_336.merged2b",
        "img_size": 336,
        "lr": 2e-5,
    },
    "convnextv2_large": {
        "model_name": "convnextv2_large.fcmae_ft_in22k_in1k_384",
        "img_size": 384,
        "lr": 5e-5,
    },
    "caformer_b36": {
        "model_name": "caformer_b36.sail_in22k_ft_in1k_384",
        "img_size": 384,
        "lr": 3e-5,
    },
}


@dataclass
class Config:
    """전체 파이프라인 설정 (dataclass)"""

    # ── 경로 ──
    data_root: str = r"c:\Users\SYJ\Desktop\데이컨 공모전"
    output_dir: str = r"c:\Users\SYJ\Desktop\데이컨 공모전\outputs"

    # ── 모델 ──
    model_preset: str = "eva02_large"          # MODEL_PRESETS 키
    model_name: str = ""                       # 직접 지정 시 preset 무시
    img_size: int = 0                          # 0이면 preset에서 자동 설정
    num_classes: int = 2
    pretrained: bool = True
    drop_rate: float = 0.3
    drop_path_rate: float = 0.2
    gradient_checkpointing: bool = True

    # ── 학습 ──
    epochs: int = 300
    batch_size: int = 24
    grad_accum_steps: int = 1                  # effective batch = 32
    lr: float = 0.0                            # 0이면 preset에서 자동 설정
    backbone_lr_mult: float = 1.0              # backbone lr = lr * mult
    head_lr_mult: float = 10.0                 # head lr = lr * mult
    weight_decay: float = 0.05
    warmup_epochs: int = 3
    min_lr: float = 1e-7
    label_smoothing: float = 0.05
    max_grad_norm: float = 1.0

    # ── Mixup / CutMix ──
    use_mixup: bool = True
    mixup_alpha: float = 0.3
    cutmix_alpha: float = 1.0
    mix_prob: float = 0.5                      # mixup or cutmix 적용 확률

    # ── K-Fold ──
    n_folds: int = 5
    train_folds: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])

    # ── AMP ──
    use_amp: bool = True

    # ── EMA ──
    use_ema: bool = True
    ema_decay: float = 0.9998

    # ── 데이터 ──
    num_workers: int = 4
    oversample_dev: int = 3                    # dev 데이터 오버샘플링 배수

    # ── TTA ──
    use_tta: bool = True

    # ── 앙상블 ──
    ensemble_presets: List[str] = field(
        default_factory=lambda: ["eva02_large", "convnextv2_large", "caformer_b36"]
    )

    # ── 기타 ──
    seed: int = 42
    early_stopping_patience: int = 7

    def __post_init__(self):
        """preset에서 빈 필드 자동 채움"""
        preset = MODEL_PRESETS.get(self.model_preset, {})
        if not self.model_name:
            self.model_name = preset.get("model_name", "eva02_large_patch14_448.mim_in22k_ft_in22k_in1k")
        if self.img_size == 0:
            self.img_size = preset.get("img_size", 448)
        if self.lr == 0.0:
            self.lr = preset.get("lr", 2e-5)
        os.makedirs(self.output_dir, exist_ok=True)

    # ── 편의 프로퍼티 ──
    @property
    def train_csv(self) -> str:
        return os.path.join(self.data_root, "train.csv")

    @property
    def dev_csv(self) -> str:
        return os.path.join(self.data_root, "dev.csv")

    @property
    def sample_submission(self) -> str:
        return os.path.join(self.data_root, "sample_submission.csv")

    @property
    def train_dir(self) -> str:
        return os.path.join(self.data_root, "train")

    @property
    def dev_dir(self) -> str:
        return os.path.join(self.data_root, "dev")

    @property
    def test_dir(self) -> str:
        return os.path.join(self.data_root, "test")

    @classmethod
    def from_preset(cls, preset_name: str, **overrides):
        """프리셋 이름으로 Config 생성"""
        cfg = cls(model_preset=preset_name, **overrides)
        return cfg
