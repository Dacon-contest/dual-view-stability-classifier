"""
model.py - 이중 시점(Dual-View) 구조물 분류 모델

아키텍처:
  1) 공유 백본(timm pretrained)이 front/top 이미지를 각각 처리
  2) 두 뷰의 특징 벡터를 결합(concatenate)
  3) MLP Head로 안정/불안정 확률 예측
"""
import torch
import torch.nn as nn
import timm


class DualViewClassifier(nn.Module):
    """
    이중 시점(front + top) 구조물 안정성 분류기.

    Parameters
    ----------
    model_name : str
        timm 모델 이름 (e.g., 'eva02_large_patch14_448.mim_in22k_ft_in22k_in1k')
    num_classes : int
        출력 클래스 수 (default: 2, [unstable, stable])
    pretrained : bool
        사전학습 가중치 사용 여부
    drop_rate : float
        Head 드롭아웃 비율
    drop_path_rate : float
        Backbone stochastic depth 비율
    """

    def __init__(
        self,
        model_name: str,
        num_classes: int = 2,
        pretrained: bool = True,
        drop_rate: float = 0.3,
        drop_path_rate: float = 0.2,
    ):
        super().__init__()
        self.model_name = model_name

        # 백본 (분류 헤드 제거, 풀링된 피처 벡터 출력)
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,          # 분류 헤드 제거 → pooled features 반환
            drop_path_rate=drop_path_rate,
        )
        self.feat_dim = self.backbone.num_features

        # 분류 헤드: concat(front_feat, top_feat) → logits
        self.head = nn.Sequential(
            nn.Linear(self.feat_dim * 2, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(drop_rate),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(drop_rate * 0.5),
            nn.Linear(256, num_classes),
        )

        self._init_head()

    def _init_head(self):
        """Head 가중치 초기화 (Xavier)"""
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def enable_gradient_checkpointing(self):
        """메모리 절약을 위한 gradient checkpointing 활성화"""
        if hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)
        elif hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable()

    def forward(self, front: torch.Tensor, top: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        front : (B, 3, H, W) 정면 이미지
        top   : (B, 3, H, W) 상면 이미지

        Returns
        -------
        logits : (B, num_classes)
        """
        front_feat = self.backbone(front)   # (B, feat_dim)
        top_feat = self.backbone(top)       # (B, feat_dim)
        combined = torch.cat([front_feat, top_feat], dim=1)  # (B, feat_dim * 2)
        logits = self.head(combined)        # (B, num_classes)
        return logits

    def get_optimizer_params(self, cfg) -> list:
        """
        레이어별 학습률 차등 적용:
          - backbone: cfg.lr * backbone_lr_mult (낮은 lr로 pretrained 보존)
          - head: cfg.lr * head_lr_mult (빠른 수렴)
          - bias/norm: weight decay 제외
        """
        backbone_wd = []
        backbone_no_wd = []
        head_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("head"):
                head_params.append(param)
            elif "bias" in name or "norm" in name or "bn" in name or "ln" in name:
                backbone_no_wd.append(param)
            else:
                backbone_wd.append(param)

        param_groups = [
            {
                "params": backbone_wd,
                "lr": cfg.lr * cfg.backbone_lr_mult,
                "weight_decay": cfg.weight_decay,
                "name": "backbone_wd",
            },
            {
                "params": backbone_no_wd,
                "lr": cfg.lr * cfg.backbone_lr_mult,
                "weight_decay": 0.0,
                "name": "backbone_no_wd",
            },
            {
                "params": head_params,
                "lr": cfg.lr * cfg.head_lr_mult,
                "weight_decay": cfg.weight_decay,
                "name": "head",
            },
        ]
        return param_groups


def build_model(cfg) -> DualViewClassifier:
    """Config 기반으로 모델 생성"""
    model = DualViewClassifier(
        model_name=cfg.model_name,
        num_classes=cfg.num_classes,
        pretrained=cfg.pretrained,
        drop_rate=cfg.drop_rate,
        drop_path_rate=cfg.drop_path_rate,
    )
    if cfg.gradient_checkpointing:
        model.enable_gradient_checkpointing()
    return model
