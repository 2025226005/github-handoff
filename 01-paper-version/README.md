# 01 PAPER · 재해 전 흑백 영상 복원

## 3줄 요약

1. `01-paper-version/`에서 `python -m pip install -r requirements.txt`로 필요한 패키지를 설치합니다.
2. `CMDD_DATA_ROOT`에 `post/`와 `pre/`가 있는 학습 데이터 경로를 지정하고 `python train.py`를 실행합니다. 경로 설정은 `train.py`의 **147줄**입니다.
3. `results_gray/`에서 에포크별 복원 이미지를 확인하고, `checkpoints_gray/best_G_L1.pth`에서 최적 가중치를 확인합니다.

```bash
cd 01-paper-version
python -m pip install -r requirements.txt
export CMDD_DATA_ROOT="/path/to/train2"
python train.py
```

`CMDD_DATA_ROOT`를 지정하지 않으면 현재 작업 폴더의 `data/train2/`를 사용합니다. 처음 학습할 때는 VGG19 사전학습 가중치를 내려받을 수 있습니다.

## 파일 역할

| 파일 | 역할 |
| --- | --- |
| `train.py` | 재해 후 흑백 영상에서 재해 전 흑백 영상을 복원하도록 GAN을 학습합니다. |
| `src/dataset.py` | 재해 전·후 영상의 파일명을 매칭하고, 두 영상에 같은 전처리를 적용합니다. |
| `src/model.py` | 흑백 복원에 사용하는 생성기 구조를 정의합니다. |
| `requirements.txt` | 학습 실행에 필요한 파이썬 패키지 목록입니다. |
| `old code/train10.py` | 이전 학습 스크립트입니다. |

01 PAPER 버전의 실행 범위는 흑백 복원 학습과 에포크별 복원 샘플 저장까지입니다.

## 학습 데이터 형식

```text
train2/
├── post/
│   └── A_post_disaster.png   # 재해 후 입력 영상
└── pre/
    └── A_pre_disaster.png    # 같은 위치의 재해 전 정답 영상
```

로더는 파일명에서 확장자와 `_post_disaster`, `_pre_disaster`, `-post`, `-pre`, `_post`, `_pre`를 제거한 뒤 같은 이름끼리 짝짓습니다. 다른 데이터셋을 사용할 때는 이 규칙에 맞게 폴더와 파일명을 정리합니다.

## 코드 설명

### `train.py`

- `14~15` 데이터 로더와 생성기 불러오기
- `20~26` 출력 폴더 생성, CUDA 사용 여부 확인, cuDNN 설정
- `28~34` 상세 학습 설정. 기본값은 500에포크, 배치 크기 4, 학습률 `2e-4`입니다.
- `38~43` `512×512` 크기 변환, 흑백 1채널 변환, `[-1, 1]` 정규화
- `48~105` 사전학습 VGG19 특징 손실, Smooth L1 손실, SSIM 설정
- `110~142` 판별기 구조와 GAN 손실 함수
- `147` 학습 데이터 경로 설정. `CMDD_DATA_ROOT`를 읽으며 기본값은 `data/train2`입니다.
- `148~171` 데이터 로더, 생성기·판별기, 옵티마이저 설정. 기본값은 `num_workers=0`, `amp_enabled=False`입니다.
- `186~247` 판별기·생성기 학습과 에포크별 손실·SSIM 출력
- `249~260` 복원 샘플과 가중치 저장. `best_G_L1.pth`는 **학습 데이터의 에포크 평균 Smooth L1 오차가 가장 낮았던 시점**의 생성기 가중치이며, 체크포인트의 `G` 키에 담깁니다. `G_ep*.pth`는 5에포크 간격으로 저장합니다.

### `src/dataset.py`

- `11~34` `post/`, `pre/` 경로 구성과 데이터 매칭 캐시 옵션
- `36~58` 파일명 기준으로 재해 전·후 영상 매칭
- `63~110` 이미지 읽기, 같은 시드로 전처리 적용, 읽기 실패 시 다른 샘플로 재시도

### `src/model.py`

- `5~14` `UNetGenerator` 클래스와 입력·출력 채널 설정. `train.py`의 `159줄`에서 입력과 출력을 각각 1채널로 지정합니다.
- `16~42` 다운샘플링, 잔차 블록, 업샘플링, 출력 범위 설정
- `49~64` 잔차 블록 구조
