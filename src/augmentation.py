"""
augmentation.py - 데이터 증강 파이프라인 (albumentations v2 호환)

핵심 전략: train(실험실)→test(랜덤 환경) 도메인 갭을 줄이기 위해
  조명·카메라 변동을 시뮬레이션하는 강한 증강 적용.
"""
import albumentations as A
from albumentations.pytorch import ToTensorV2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _crop_size(img_size: int) -> int:
    """크롭 전 리사이즈 크기. 원본(384)보다 작은 경우 원본 유지, 아니면 +32."""
    return max(img_size + 32, 384)


def get_train_transforms(img_size: int) -> A.Compose:
    """학습용 강한 증강. 조명/카메라 도메인 갭 대응."""
    resize_to = _crop_size(img_size)
    return A.Compose([
        A.Resize(resize_to, resize_to),
        A.RandomCrop(img_size, img_size),
        # ── 기하학적 변환 (카메라 위치 변동 시뮬레이션) ──
        A.HorizontalFlip(p=0.5),
        A.Affine(
            translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)},
            scale=(0.85, 1.15),
            rotate=(-15, 15),
            p=0.5,
        ),
        A.Perspective(scale=(0.02, 0.06), p=0.3),
        # ── 색상/조명 변환 (광원 변동 시뮬레이션) ──
        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=0.3, contrast_limit=0.3, p=1.0
            ),
            A.ColorJitter(
                brightness=(0.7, 1.3), contrast=(0.7, 1.3),
                saturation=(0.7, 1.3), hue=(-0.1, 0.1), p=1.0,
            ),
        ], p=0.8),
        A.RandomGamma(gamma_limit=(70, 130), p=0.3),
        A.HueSaturationValue(
            hue_shift_limit=15, sat_shift_limit=25, val_shift_limit=20, p=0.3
        ),
        # ── 노이즈/블러 (카메라 품질 변동) ──
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            A.MotionBlur(blur_limit=(3, 7), p=1.0),
        ], p=0.2),
        A.GaussNoise(p=0.2),
        # ── 정규화 (드롭아웃) ──
        A.CoarseDropout(
            num_holes_range=(4, 8),
            hole_height_range=(0.03, 0.08),
            hole_width_range=(0.03, 0.08),
            p=0.3,
        ),
        # ── Normalize & Tensor ──
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transforms(img_size: int) -> A.Compose:
    """검증/추론용 기본 변환 (증강 없음)."""
    resize_to = _crop_size(img_size)
    return A.Compose([
        A.Resize(resize_to, resize_to),
        A.CenterCrop(img_size, img_size),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_tta_transforms(img_size: int) -> list:
    """
    TTA(Test-Time Augmentation) 변환 리스트.
    원본 + 좌우반전 + 밝기변동 등.
    """
    resize_to = _crop_size(img_size)
    base_resize = [A.Resize(resize_to, resize_to), A.CenterCrop(img_size, img_size)]
    base_norm = [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()]

    transforms_list = [
        # 1) 원본
        A.Compose(base_resize + base_norm),
        # 2) 좌우 반전
        A.Compose(base_resize + [A.HorizontalFlip(p=1.0)] + base_norm),
        # 3) 약간 밝게
        A.Compose(base_resize + [
            A.RandomBrightnessContrast(brightness_limit=(0.1, 0.1), contrast_limit=(0, 0), p=1.0),
        ] + base_norm),
        # 4) 약간 어둡게
        A.Compose(base_resize + [
            A.RandomBrightnessContrast(brightness_limit=(-0.1, -0.1), contrast_limit=(0, 0), p=1.0),
        ] + base_norm),
        # 5) 약간 회전
        A.Compose(base_resize + [
            A.Rotate(limit=(5, 5), border_mode=0, p=1.0),
        ] + base_norm),
    ]
    return transforms_list
