# 논문버전 · 흑백 재해 전 영상 복원

`논문버전.zip`의 학습 스크립트 2개, 데이터 로더, 모델을 담았습니다. PyTorch와 torchvision은 실행 장비에 맞는 조합으로 설치하세요. 학습 스크립트는 VGG19 사전학습 가중치를 처음 사용할 때 내려받을 수 있습니다. 원래 학습 환경의 패키지 버전은 ZIP에 기록되어 있지 않습니다.

`train.py`가 학습 실행 파일입니다. 같은 프로젝트의 `src/dataset.py`와 `src/model.py`를 불러옵니다. 이전 학습 스크립트는 `old code/train10.py`에 있습니다.

```bash
python -m pip install -r requirements.txt
export CMDD_DATA_ROOT=/path/to/train2
python train.py
```

`CMDD_DATA_ROOT`의 기본값은 저장소에서 실행할 때 `data/train2`입니다. 그 아래 `pre/`와 `post/`에 같은 장면의 재해 전후 이미지를 배치합니다. 로더는 파일명에서 `_pre_disaster`, `_post_disaster`, `-pre`, `-post`, `_pre`, `_post`를 제거한 이름으로 짝을 맞춥니다.

학습 결과는 현재 작업 디렉터리의 `results_gray/`와 `checkpoints_gray/`에 저장합니다.
