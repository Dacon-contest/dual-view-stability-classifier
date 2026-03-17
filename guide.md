# 📖 프로젝트 상세 가이드 (신입 개발자용)

> 이 문서는 **구조물 안정성 물리 추론 AI** 프로젝트의 전체 구조와 각 모듈의 설계 의도를 신입 개발자가 이해할 수 있도록 작성된 기술 명세서입니다.

---

## 목차

1. [프로젝트 배경 및 문제 정의](#1-프로젝트-배경-및-문제-정의)
2. [데이터 구조](#2-데이터-구조)
3. [전체 파이프라인 흐름](#3-전체-파이프라인-흐름)
4. [모듈별 상세 설명](#4-모듈별-상세-설명)
   - 4.1 [config.py — 설정 관리](#41-configpy--설정-관리)
   - 4.2 [utils.py — 유틸리티](#42-utilspy--유틸리티)
   - 4.3 [augmentation.py — 이미지 증강](#43-augmentationpy--이미지-증강)
   - 4.4 [dataset.py — 데이터셋](#44-datasetpy--데이터셋)
   - 4.5 [model.py — 모델 아키텍처](#45-modelpy--모델-아키텍처)
   - 4.6 [trainer.py — 학습 엔진](#46-trainerpy--학습-엔진)
   - 4.7 [inference.py — 추론 엔진](#47-inferencepy--추론-엔진)
5. [실행 스크립트](#5-실행-스크립트)
6. [핵심 설계 결정 및 근거](#6-핵심-설계-결정-및-근거)
7. [성능 최적화 테크닉](#7-성능-최적화-테크닉)
8. [트러블슈팅](#8-트러블슈팅)
9. [확장 및 개선 방향](#9-확장-및-개선-방향)

---

## 1. 프로젝트 배경 및 문제 정의

### 대회 개요

- **주최**: 데이콘(Dacon)
- **과제**: 구조물의 2D 이미지(정면, 상면)를 보고 물리적 안정성을 예측
- **평가 지표**: **LogLoss** (이진 분류, 낮을수록 좋음)

### 입·출력 정의

```
입력:  front.png (정면 이미지, 384×384 RGB)
       top.png   (상면 이미지, 384×384 RGB)

출력:  unstable_prob  (불안정 확률, 0~1)
       stable_prob    (안정 확률, 0~1)
       ※ 두 확률의 합 = 1
```

### LogLoss 수식

$$\text{LogLoss} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{j=1}^{2} y_{ij} \log(\hat{p}_{ij})$$

- $N$: 샘플 수, $y_{ij}$: 정답 one-hot, $\hat{p}_{ij}$: 예측 확률
- 극단적 확률(0이나 1에 가까운 값)이 오답이면 LogLoss가 급격히 증가 → **확률 캘리브레이션이 핵심**

---

## 2. 데이터 구조

### 2.1 디렉토리 레이아웃

```
data_root/
├── train/          1000개 폴더 (TRAIN_001 ~ TRAIN_1000)
│   └── TRAIN_XXX/
│       ├── front.png          정면 이미지
│       ├── top.png            상면 이미지
│       └── simulation.mp4    시뮬레이션 영상 (학습에서 미사용)
│
├── dev/            100개 폴더 (DEV_001 ~ DEV_100)
│   └── DEV_XXX/
│       ├── front.png
│       └── top.png
│
├── test/           테스트 폴더 (TEST_0001 ~ ...)
│   └── TEST_XXXX/
│       ├── front.png
│       └── top.png
│
├── train.csv                  id, label (unstable/stable)
├── dev.csv                    id, label
└── sample_submission.csv      id, unstable_prob, stable_prob
```

### 2.2 라벨 분포

| 데이터셋 | unstable | stable | 합계 |
| -------- | -------- | ------ | ---- |
| train    | 500      | 500    | 1000 |
| dev      | 52       | 48     | 100  |

- **균형 데이터**: train은 정확히 50:50이므로 클래스 가중치 조정이 불필요합니다.
- **dev 데이터**: 양이 적으므로 오버샘플링(3배)하여 학습 데이터에 합침.

### 2.3 이미지 특성

- **해상도**: 384 × 384 px (정사각형)
- **채널**: RGB 3채널
- **특이사항**: 합성 이미지(시뮬레이션), 실사 이미지와 도메인 차이 존재

---

## 3. 전체 파이프라인 흐름

```
┌─────────────────────────────────────────────────────────────────┐
│                       1. 데이터 준비                              │
│  train.csv + dev.csv 로드 → dev 3배 오버샘플링 → StratifiedKFold  │
└─────────────────────────┬───────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                       2. 모델 학습 (K-Fold)                      │
│  for fold in [0, 1, 2, 3, 4]:                                   │
│    ├─ 모델 생성 (DualViewClassifier + pretrained backbone)       │
│    ├─ for epoch in [1..30]:                                      │
│    │   ├─ Train: AMP + Mixup/CutMix + Grad Accum + EMA         │
│    │   ├─ Validate: LogLoss 계산                                 │
│    │   └─ Early Stopping 체크                                    │
│    └─ best_foldN.pt 체크포인트 저장                               │
└─────────────────────────┬───────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│                       3. 추론 (앙상블)                            │
│  ├─ 각 fold checkpoint 로드                                      │
│  ├─ TTA(5종) 적용 → 평균                                        │
│  ├─ Fold 간 평균                                                 │
│  ├─ (선택) 멀티 아키텍처 간 평균                                   │
│  └─ 확률 클리핑 & 정규화 → submission.csv                         │
└─────────────────────────────────────────────────────────────────┘
```

---

## 4. 모듈별 상세 설명

### 4.1 config.py — 설정 관리

**역할**: 전체 파이프라인의 하이퍼파라미터를 중앙 집중 관리합니다.

#### 핵심 구조

```python
MODEL_PRESETS = {
    "eva02_large": {"model_name": "eva02_large_patch14_448...", "img_size": 448, "lr": 2e-5},
    "convnextv2_large": {...},
    "caformer_b36": {...},
    ...
}

@dataclass
class Config:
    model_preset: str = "eva02_large"    # 프리셋 선택
    epochs: int = 30
    batch_size: int = 4
    ...
```

#### 설계 포인트

1. **`@dataclass` 사용**: 불변 설정 객체로 관리하여 실수로 설정이 변경되는 것을 방지합니다.
2. **프리셋 시스템**: `MODEL_PRESETS` 딕셔너리에 아키텍처별 최적 설정(모델명, 이미지 크기, LR)을 미리 정의. `Config.from_preset("eva02_large")`로 간편 생성.
3. **`__post_init__`**: 프리셋에서 비어있는 필드(`model_name`, `img_size`, `lr`)를 자동으로 채웁니다.
4. **프로퍼티**: `train_csv`, `dev_csv`, `train_dir` 등 경로를 `data_root` 기반으로 자동 생성.

#### 주요 파라미터 설명

| 파라미터                  | 기본값 | 설명                                  |
| ------------------------- | ------ | ------------------------------------- |
| `batch_size`              | 4      | GPU 메모리 제한으로 작은 값           |
| `grad_accum_steps`        | 4      | 실효 배치 크기 = 4 × 4 = **16**       |
| `backbone_lr_mult`        | 1.0    | 백본 LR = base_lr × 1.0               |
| `head_lr_mult`            | 10.0   | 헤드 LR = base_lr × 10.0 (빠른 수렴)  |
| `label_smoothing`         | 0.05   | 과적합 방지 + 확률 캘리브레이션       |
| `ema_decay`               | 0.9998 | EMA 감쇠율 (높을수록 느리게 업데이트) |
| `oversample_dev`          | 3      | dev 데이터 3배 복제                   |
| `early_stopping_patience` | 7      | 7 에폭 개선 없으면 조기 종료          |

---

### 4.2 utils.py — 유틸리티

**역할**: 프로젝트 전반에서 사용하는 헬퍼 함수와 클래스를 모아둡니다.

#### 주요 구성 요소

**① `set_seed(seed)`**  
재현성을 위해 Python, NumPy, PyTorch, CUDA의 랜덤 시드를 고정합니다.

```python
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
```

**② `compute_logloss(y_true, y_pred)`**  
대회 평가 지표를 정확히 재현합니다. `eps=1e-15`로 클리핑하여 `log(0)` 방지.

**③ `AverageMeter`**  
에폭 내 손실값의 이동 평균을 추적하는 클래스. 배치 크기 가중 평균을 계산합니다.

```python
meter = AverageMeter()
meter.update(loss_value, batch_size)
print(meter.avg)  # 가중 평균
```

**④ `ModelEMA`**  
Exponential Moving Average — 모델 가중치의 지수 이동 평균을 유지합니다.

```
EMA_weight = decay × EMA_weight + (1 - decay) × model_weight
```

- 학습 중 노이즈를 평활화하여 더 안정적인 가중치를 얻습니다.
- 검증과 추론에 EMA 모델을 사용하면 일반적으로 0.5~2%p 성능 향상.

**⑤ `dual_view_mixup()` / `dual_view_cutmix()` / `apply_mix()`**  
Dual-View 특화 데이터 증강. 핵심: front와 top에 **같은 λ값(Mixup)** 또는 **같은 영역(CutMix)** 을 적용해 두 뷰의 정합성을 유지합니다.

```python
# Mixup: 같은 λ로 두 뷰 모두 선형 보간
front = λ × front_i + (1-λ) × front_j
top   = λ × top_i   + (1-λ) × top_j

# CutMix: 같은 bounding box 영역을 두 뷰 모두에서 패치 교환
front[:, :, y1:y2, x1:x2] = front[indices, :, y1:y2, x1:x2]
top[:, :, y1:y2, x1:x2]   = top[indices, :, y1:y2, x1:x2]
```

**⑥ `get_logger(name, log_file)`**  
콘솔(stdout)과 파일에 동시에 로그를 기록합니다.

---

### 4.3 augmentation.py — 이미지 증강

**역할**: albumentations 기반 이미지 변환 파이프라인을 정의합니다.

#### 세 가지 변환 모드

| 모드   | 함수                     | 용도                                           |
| ------ | ------------------------ | ---------------------------------------------- |
| 학습용 | `get_train_transforms()` | Resize(+32) → RandomCrop + 강한 공간·색상 증강 |
| 검증용 | `get_val_transforms()`   | Resize(+32) → CenterCrop + Normalize           |
| TTA용  | `get_tta_transforms()`   | Resize(+32) → CenterCrop + 5가지 약한 변형     |

#### 학습 변환 파이프라인 (순서)

```python
1. Resize(img_size + 32)         # 목표보다 크게 리사이즈 (크롭 여백 확보)
                                 #   e.g. eva02_large: 448 → 480
                                 #        convnextv2:  384 → 416
                                 #        eva02_clip:  336 → 384 (원본 유지)
2. RandomCrop(img_size)          # 랜덤 위치 크롭 → 위치 기반 augmentation 효과
3. HorizontalFlip(p=0.5)         # 좌우 반전
4. Affine(                       # 공간 변환
     scale=(0.85, 1.15),         #   ± 15% 확대/축소
     translate_percent=(-0.1, 0.1), # ± 10% 이동
     rotate=(-15, 15))           #   ± 15° 회전
5. Perspective(scale=0.05)       # 원근 왜곡
6. ColorJitter(...)              # 밝기/대비/채도/색조 변환
7. GaussNoise(std=(0.01, 0.05)) # 가우시안 노이즈
8. GaussianBlur(blur_limit=3)   # 블러
9. CoarseDropout(...)            # 랜덤 영역 마스킹 (CutOut 효과)
10. Normalize(ImageNet)          # ImageNet 평균/분산 정규화
11. ToTensorV2()                 # numpy → torch.Tensor
```

> **검증/TTA**: `Resize(img_size + 32)` → `CenterCrop(img_size)` 로 항상 정중앙만 크롭합니다.

#### 설계 근거

- 합성 이미지 → 실물 테스트 이미지의 도메인 갭이 클 수 있으므로 **강한 증강**을 사용합니다.
- `CoarseDropout`은 모델이 특정 지역 패턴에 의존하지 않도록 유도합니다.

#### TTA (Test-Time Augmentation) 5종

```python
# 공통: Resize(img_size + 32) → CenterCrop(img_size)
[0] 원본 (CenterCrop + Normalize)
[1] 좌우 반전 (CenterCrop + HorizontalFlip)
[2] 밝게 (CenterCrop + brightness +0.1)
[3] 어둡게 (CenterCrop + brightness -0.1)
[4] 약간 회전 (CenterCrop + rotate 5°)
```

추론 시 5가지 변형의 예측을 평균내어 더 안정적인 확률을 얻습니다.

---

### 4.4 dataset.py — 데이터셋

**역할**: PyTorch `Dataset`을 구현하고, CSV에서 DataFrame을 로드합니다.

#### 클래스: `StructureDataset`

```python
class StructureDataset(Dataset):
    def __getitem__(self, idx):
        # 1. CSV에서 id 읽기 (e.g., "TRAIN_001")
        # 2. 정면/상면 이미지 경로 조합
        # 3. 이미지 로드 (Korean path 호환)
        # 4. 증강 적용
        # 5. (front_tensor, top_tensor, label) 반환
```

#### 한글 경로 문제 해결

Windows에서 경로에 한글이 포함되면 `cv2.imread()`가 실패합니다. 이를 해결하기 위해:

```python
# ❌ 실패: cv2.imread("c:/Users/SYJ/Desktop/데이컨 공모전/train/TRAIN_001/front.png")

# ✅ 성공: 바이트 버퍼로 읽은 후 디코딩
buf = np.fromfile(path, dtype=np.uint8)
img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
```

#### 데이터 로딩 함수

**`load_train_dev_df(cfg)`**:

1. `train.csv` 로드 → `source="train"` 태그
2. `dev.csv` 로드 → `source="dev"` 태그
3. dev를 `oversample_dev`배(기본 3배) 복제하여 학습 데이터 보강
4. 결합된 DataFrame 반환 (총 1,300행 = 1000 + 100×3)

**`load_test_df(cfg)`**:

- `sample_submission.csv`에서 id만 추출하여 반환

#### 폴더 매핑 로직

`id`에서 접두사(`TRAIN_`, `DEV_`, `TEST_`)를 감지하여 적절한 디렉토리로 매핑:

| id 접두사 | 디렉토리           |
| --------- | ------------------ |
| `TRAIN_`  | `data_root/train/` |
| `DEV_`    | `data_root/dev/`   |
| `TEST_`   | `data_root/test/`  |

---

### 4.5 model.py — 모델 아키텍처

**역할**: Dual-View(이중 시점) 분류 모델을 정의합니다.

#### 아키텍처 상세

```
               ┌───────────────────────────────────┐
front.png ──→  │         Shared Backbone            │ ──→ front_feat (1024d)
(B,3,H,W)      │   (timm pretrained, num_classes=0) │                          ┌─────────────────────┐
               │   예: EVA-02 Large                  │                     ──→  │      MLP Head       │ ──→ logits (B, 2)
               │   (ViT-L/14, 동일 가중치 공유)      │                          │ 2048→512→256→2      │
top.png   ──→  │                                     │ ──→ top_feat  (1024d)    └─────────────────────┘
(B,3,H,W)      └───────────────────────────────────┘         │
                                                              ▼
                                                       concat (B, 2048d)
```

#### 핵심 설계 결정

1. **공유 백본(Shared Backbone)**: front와 top에 같은 백본 사용.
   - 장점: 파라미터 절감(별도 백본 대비 50%), 두 뷰에서 일관된 특징 추출
   - 근거: 같은 구조물을 다른 각도에서 본 것이므로 특징 추출기를 공유하는 것이 자연스러움

2. **`num_classes=0`**: timm 모델의 분류 헤드를 제거하고 풀링된 특징 벡터만 추출

3. **MLP Head 구조**: 점진적 차원 축소 (2048 → 512 → 256 → 2)
   - `LayerNorm`: 학습 안정성
   - `GELU`: ReLU보다 부드러운 활성화
   - `Dropout`: 과적합 방지 (Head 첫 번째 0.3, 두 번째 0.15)

4. **Xavier 초기화**: Head의 Linear 레이어에 Xavier 균등 초기화 적용. 사전학습되지 않은 Head를 안정적으로 학습 시작

5. **Gradient Checkpointing**: 메모리 절약을 위해 순전파 중간 결과를 저장하지 않고, 역전파 시 재계산. GPU 메모리 사용량 ~40% 절감, 학습 속도 ~20% 감소.

#### 레이어별 학습률 (`get_optimizer_params`)

```python
param_groups = [
    {"params": backbone_wd,    "lr": lr × 1.0,  "weight_decay": 0.05},  # 백본 (decay 적용)
    {"params": backbone_no_wd, "lr": lr × 1.0,  "weight_decay": 0.0},   # bias, norm (decay 제외)
    {"params": head_params,    "lr": lr × 10.0, "weight_decay": 0.05},  # 헤드 (10배 LR)
]
```

- **백본**: 사전학습된 가중치를 보존하기 위해 낮은 LR (예: 2e-5)
- **헤드**: 랜덤 초기화이므로 높은 LR (예: 2e-4)로 빠르게 수렴
- **bias/norm**: Weight Decay를 적용하면 오히려 성능이 떨어지므로 0으로 설정

---

### 4.6 trainer.py — 학습 엔진

**역할**: K-Fold Cross Validation 기반 학습 전체 루프를 관리합니다.

#### 클래스: `Trainer`

```python
class Trainer:
    def __init__(self, cfg: Config)    # 설정 로드, 디바이스 설정
    def run(self) -> list              # 전체 K-Fold 실행 (진입점)
    def _create_folds(df)              # StratifiedKFold 분할
    def _get_dataloaders(df, fold)     # DataLoader 생성
    def _train_one_epoch(...)          # 1 에폭 학습 루프
    def _validate(model, loader)       # 검증 루프
    def _create_scheduler(...)         # LR 스케줄러 생성
    def _train_fold(df, fold)          # 단일 폴드 전체 학습
```

#### 학습 흐름 (1 에폭)

```
for step, (front, top, labels) in enumerate(train_loader):
    │
    ├── 1) Mixup / CutMix 적용 (50% 확률)
    │   └── front, top에 같은 변환 적용
    │
    ├── 2) Forward (AMP autocast)
    │   └── logits = model(front, top)
    │
    ├── 3) Loss 계산
    │   ├── 일반: CrossEntropy(logits, labels)
    │   └── Mix: λ·CE(logits, labels_a) + (1-λ)·CE(logits, labels_b)
    │   └── loss = loss / grad_accum_steps
    │
    ├── 4) Backward
    │   └── scaler.scale(loss).backward()
    │
    ├── 5) Gradient Accumulation (매 4 스텝)
    │   ├── Gradient Unscale
    │   ├── Gradient Clipping (max_norm=1.0)
    │   ├── Optimizer Step
    │   ├── Scheduler Step
    │   └── EMA Update
    │
    └── 6) 로깅 (에폭의 약 20% 간격)
```

#### StratifiedKFold 분할

```python
StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
```

- **Stratified**: 각 폴드의 클래스 비율이 전체와 동일하도록 보장
- 총 1300개 데이터 → 4개 폴드 학습(1040개), 1개 폴드 검증(260개)

#### 스케줄러: Warmup + Cosine

```
LR
│   ╱──────────────────╲
│  ╱  Linear Warmup      ╲  Cosine Annealing
│ ╱   (3 epochs)           ╲
│╱                           ╲──────────
└────────────────────────────── Step →
```

1. **Linear Warmup** (3 epochs): LR을 1%에서 100%까지 선형 증가. 사전학습 가중치를 급격히 변경하지 않도록 함.
2. **Cosine Annealing** (나머지): LR을 코사인 곡선으로 점진적 감소 → `min_lr (1e-7)` 도달.

#### Early Stopping

```python
if val_logloss < best_logloss:
    # 개선됨 → 모델 저장, patience 초기화
else:
    patience_counter += 1
    if patience_counter >= 7:
        break  # 학습 중단
```

검증 LogLoss가 7 에폭 연속 개선되지 않으면 과적합으로 판단하고 학습을 중단합니다.

#### 체크포인트 구조

```python
checkpoint = {
    "model_state_dict": ...,    # EMA 모델 가중치 (EMA 사용 시)
    "fold": 0,
    "epoch": 15,
    "val_logloss": 0.6732,
    "config": {                 # 추론 시 모델 재구성에 필요한 정보
        "model_name": "eva02_large_patch14_448...",
        "img_size": 448,
        "num_classes": 2,
        "drop_rate": 0.3,
        "drop_path_rate": 0.2,
    },
}
```

---

### 4.7 inference.py — 추론 엔진

**역할**: 학습된 체크포인트를 로드하여 앙상블 추론을 수행하고, 제출 파일을 생성합니다.

#### 클래스: `Inferencer`

```python
class Inferencer:
    def _load_model(checkpoint_path)           # 체크포인트 → 모델 복원
    def _predict_single(model, loader)          # 단일 모델 추론
    def _predict_with_tta(model, test_df)       # TTA 적용 추론
    def predict_fold_ensemble(test_df)          # 폴드 앙상블
    def predict_multi_architecture(test_df)     # 멀티 아키텍처 앙상블
    def create_submission(test_df, probs, path) # CSV 생성
```

#### 앙상블 계층 구조

```
Level 3: 멀티 아키텍처 앙상블 (최종 평균)
  │
  ├── EVA-02 Large
  │   └── Level 2: 폴드 앙상블 (5개 폴드 평균)
  │       ├── Fold 0 ── Level 1: TTA 앙상블 (5종 평균)
  │       ├── Fold 1 ── Level 1: TTA 앙상블
  │       ├── Fold 2 ── Level 1: TTA 앙상블
  │       ├── Fold 3 ── Level 1: TTA 앙상블
  │       └── Fold 4 ── Level 1: TTA 앙상블
  │
  ├── ConvNeXtV2 Large
  │   └── (동일 구조)
  │
  └── CAFormer B36
      └── (동일 구조)

총 예측 수: 3 아키텍처 × 5 폴드 × 5 TTA = 75회 → 최종 1개의 확률값
```

#### 확률 후처리

```python
# 1. 클리핑: 극단값 방지 (LogLoss 안정화)
probs = np.clip(probs, 0.005, 0.995)

# 2. 정규화: 두 확률의 합 = 1 보장
probs = probs / probs.sum(axis=1, keepdims=True)
```

`clip_eps=0.005`는 LogLoss에서 극단적 오답의 페널티를 제한합니다:

- $\log(0.005) \approx -5.3$ vs $\log(0.001) \approx -6.9$ → 1.6 차이

---

## 5. 실행 스크립트

### train.py (학습)

```bash
python train.py [옵션]
```

| 옵션            | 기본값        | 설명                                                                          |
| --------------- | ------------- | ----------------------------------------------------------------------------- |
| `--preset`      | `eva02_large` | 모델 프리셋 (`eva02_large`, `convnextv2_large`, `caformer_b36`, `eva02_clip`) |
| `--epochs`      | 30            | 최대 에폭 수                                                                  |
| `--batch_size`  | 4             | 배치 크기 (GPU 메모리에 따라 조절)                                            |
| `--lr`          | 프리셋별      | 기본 학습률                                                                   |
| `--n_folds`     | 5             | K-Fold 수                                                                     |
| `--folds`       | `0,1,2,3,4`   | 학습할 특정 폴드 (쉼표 구분)                                                  |
| `--no_ema`      | False         | EMA 비활성화                                                                  |
| `--no_mixup`    | False         | Mixup/CutMix 비활성화                                                         |
| `--grad_accum`  | 4             | Gradient Accumulation 스텝                                                    |
| `--num_workers` | 4             | DataLoader 워커 수                                                            |

### predict.py (추론)

```bash
python predict.py [옵션]
```

| 옵션           | 기본값                   | 설명                         |
| -------------- | ------------------------ | ---------------------------- |
| `--preset`     | `eva02_large`            | 단일 아키텍처 추론 시 프리셋 |
| `--multi_arch` | False                    | 멀티 아키텍처 앙상블 모드    |
| `--no_tta`     | False                    | TTA 비활성화                 |
| `--batch_size` | 4                        | 추론 배치 크기               |
| `--output`     | `outputs/submission.csv` | 제출 파일 경로               |
| `--clip_eps`   | 0.005                    | 확률 클리핑 엡실론           |

### run_all.py (전체 파이프라인)

```bash
python run_all.py [옵션]
```

| 옵션           | 기본값                                      | 설명                                              |
| -------------- | ------------------------------------------- | ------------------------------------------------- |
| `--presets`    | `eva02_large convnextv2_large caformer_b36` | 학습할 아키텍처 목록                              |
| `--epochs`     | 30                                          | 최대 에폭 수                                      |
| `--skip_train` | False                                       | 학습 스킵 (이미 체크포인트가 있을 때 추론만 실행) |

---

## 6. 핵심 설계 결정 및 근거

### Q1. 왜 Dual-View 아키텍처인가?

입력이 2장의 이미지(정면, 상면)이므로 둘을 따로 인코딩한 뒤 결합하는 것이 가장 직관적입니다. 대안으로 채널 방향 결합(6채널 입력)이나 별도 백본 사용이 있지만:

| 방법                   | 장단점                             |
| ---------------------- | ---------------------------------- |
| 6채널 입력             | 사전학습 가중치(3채널용) 활용 불가 |
| 별도 백본              | 파라미터 2배, 과적합 위험          |
| **공유 백본 + Concat** | ✅ 사전학습 활용 + 파라미터 효율   |

### Q2. 왜 EVA-02를 메인 모델로 선택했는가?

| 모델             | ImageNet Top-1 | 특징                        |
| ---------------- | -------------- | --------------------------- |
| **EVA-02 Large** | **90.0%**      | ViT 기반, MIM+CLIP 사전학습 |
| ConvNeXtV2 Large | 87.3%          | CNN 기반, FCMAE 사전학습    |
| CAFormer B36     | 87.4%          | MetaFormer 구조             |

EVA-02가 ImageNet 성능 1위이며, 대규모 사전학습(IN-22K+CLIP)으로 범용 표현력이 뛰어남.

### Q3. 왜 dev 데이터를 3배 오버샘플링하는가?

- dev 데이터는 **라벨이 있는 추가 데이터**입니다.
- 100개로 원본 1000개에 비해 적으므로, 3배 복제하여 300개로 만듦.
- 너무 많이 복제하면(예: 10배) dev 데이터에 과적합될 수 있으므로 3배가 적절.
- 결과적으로 총 1300개 데이터를 사용하며, dev 비중은 약 23%.

### Q4. 왜 EMA를 사용하는가?

- 학습 과정에서 가중치가 진동할 때, EMA는 지수 이동 평균으로 "평활화된 가중치"를 유지.
- LogLoss는 확률의 정밀도에 민감하므로, 더 안정적인 EMA 가중치가 유리.
- 추가 메모리 비용은 약 1× 파라미터 크기(~1.2GB).

### Q5. 왜 Gradient Accumulation을 사용하는가?

| 설정                 | 메모리            | Effective Batch |
| -------------------- | ----------------- | --------------- |
| batch=4, accum=1     | ~2.4GB            | 4               |
| **batch=4, accum=4** | **~2.4GB**        | **16**          |
| batch=16, accum=1    | ~9.6GB (OOM 위험) | 16              |

RTX 4080 Super(16GB)에서 EVA-02 Large(305M 파라미터, 448×448)는 batch=4가 안전한 최대치. Gradient Accumulation으로 effective batch를 16으로 올려서 학습 안정성을 확보합니다.

---

## 7. 성능 최적화 테크닉

### AMP (Automatic Mixed Precision)

```python
with torch.amp.autocast("cuda"):
    logits = model(front, top)
```

- FP16으로 연산하면 메모리 약 50% 절감, 속도 약 30% 향상.
- `GradScaler`가 FP16의 언더플로를 방지.

### Gradient Checkpointing

```python
model.enable_gradient_checkpointing()
```

- 순전파 중간 활성값을 저장하지 않고, 역전파 시 재계산.
- 메모리 ~40% 절감, 속도 ~20% 감소 (메모리↔속도 트레이드오프).

### DataLoader 최적화

```python
DataLoader(
    pin_memory=True,          # CPU→GPU 전송 속도 향상
    persistent_workers=True,  # 워커 프로세스 재활용
    prefetch_factor=2,        # 2배치 미리 로드
    drop_last=True,           # 마지막 불완전 배치 제거 (BatchNorm 안정)
)
```

---

## 8. 트러블슈팅

### 문제: 한글 경로에서 이미지 로드 실패

```
cv2.imread("c:/Users/SYJ/Desktop/데이컨 공모전/...") → None
```

**해결**: `np.fromfile` + `cv2.imdecode`로 바이트 단위 로드

```python
buf = np.fromfile(path, dtype=np.uint8)
img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
```

### 문제: albumentations v2 호환

```
DeprecationWarning: ShiftScaleRotate is deprecated. Use Affine instead.
```

**해결**: `A.ShiftScaleRotate(...)` → `A.Affine(scale=..., translate_percent=..., rotate=...)`

### 문제: GPU 메모리 부족 (OOM)

**해결 순서** (우선순위):

1. `batch_size` 줄이기 (4 → 2)
2. `gradient_checkpointing` 활성화
3. `img_size` 줄이기 (448 → 384)
4. 더 작은 모델 프리셋 사용 (`caformer_b36`)

### 문제: 학습이 진행되지 않음 (loss 변화 없음)

**확인 사항**:

1. 학습률이 너무 낮은지 확인 (`lr` 10배 증가 테스트)
2. `use_amp=False`로 FP32 학습 테스트
3. 데이터 로딩 확인 (이미지가 제대로 읽히는지)

---

## 9. 확장 및 개선 방향

### 단기 개선

| 방향                     | 설명                                                 |
| ------------------------ | ---------------------------------------------------- |
| **시뮬레이션 영상 활용** | `simulation.mp4`에서 키 프레임 추출 → 추가 입력      |
| **레이블 캘리브레이션**  | Temperature Scaling 또는 Platt Scaling               |
| **학습률 탐색**          | 각 아키텍처별 최적 LR을 Grid/Bayesian Search         |
| **Semi-Supervised**      | 테스트 예측이 확실한 샘플을 Pseudo-Label로 추가 학습 |

### 중기 개선

| 방향                       | 설명                                      |
| -------------------------- | ----------------------------------------- |
| **Stacking**               | 폴드 OOF 예측을 메타 모델의 입력으로 사용 |
| **학습 데이터 증량**       | 물리 시뮬레이션 엔진으로 합성 데이터 생성 |
| **Knowledge Distillation** | 대형 앙상블 → 경량 single model           |

### 장기 개선

| 방향                 | 설명                                                  |
| -------------------- | ----------------------------------------------------- |
| **3D 특징 추출**     | front/top을 3D reconstruction 후 3D CNN/PointNet      |
| **물리 인코더 통합** | 물리 방정식(역학, 구조 해석)을 인코딩하여 모델에 주입 |

---

## 부록: 용어 사전

| 용어                      | 설명                                                         |
| ------------------------- | ------------------------------------------------------------ |
| **LogLoss**               | 이진 교차 엔트로피 손실. 확률 예측의 품질을 측정             |
| **K-Fold CV**             | 데이터를 K개 폴드로 나눠 교대로 검증하는 교차 검증 방법      |
| **TTA**                   | Test-Time Augmentation. 추론 시 여러 변형 입력의 예측을 평균 |
| **EMA**                   | Exponential Moving Average. 모델 가중치의 지수 이동 평균     |
| **AMP**                   | Automatic Mixed Precision. FP16/FP32 혼합 연산               |
| **Mixup**                 | 두 이미지를 선형 보간하여 새 학습 샘플 생성                  |
| **CutMix**                | 한 이미지의 일부 영역을 다른 이미지로 교체                   |
| **Gradient Accumulation** | 여러 미니배치의 그래디언트를 누적 후 한 번에 업데이트        |
| **Label Smoothing**       | 정답 확률을 1.0이 아닌 0.95로 설정하여 과적합 방지           |
| **Drop Path**             | ViT의 일부 레이어를 확률적으로 생략 (Stochastic Depth)       |
| **Warm-up**               | 학습 초기에 LR을 서서히 올려 가중치 급변 방지                |

---

> 📌 **이 문서는 프로젝트 코드 v1.0 기준으로 작성되었습니다.**  
> 질문이나 개선 제안은 팀 채널에 공유해주세요.
