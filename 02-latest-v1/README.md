# 최신버전1 · ChangeMamba 기반 영상 복원

Linux 또는 WSL의 기존 CUDA 환경에서 실행합니다. 아래 예시는 저장소의 `changedetection/`을 포함하는 ChangeMamba 작업 트리와 해당 환경에 빌드된 selective-scan 확장을 사용합니다. `requirements.txt`는 이 소스가 직접 사용하는 패키지 목록입니다. 기존 ChangeMamba 커밋과 CUDA·PyTorch·확장 버전은 인수인계 시 별도로 기록하세요.

흑백 학습은 `train.py`, 컬러 학습은 `color_train.py`, 컬러 추론은 `inference.py`로 실행합니다. 데이터 로더와 모델은 `src/`에 있습니다.

## 체크포인트 및 데이터

최신버전1의 체크포인트 4개와 최신버전2의 흑백 체크포인트 1개는 이 폴더의 `ckpoint/` 아래에 있습니다. GitHub에 올리거나 다른 환경에서 받을 때는 Git LFS를 사용합니다.

| 저장소 기준 경로 | 크기 | 용도 |
| --- | ---: | --- |
| `ckpoint/runs_changemamba_guided/v1/best.pth` | 492.92 MiB | v1 흑백 복원 |
| `ckpoint/runs_changemamba_guided/v2/best.pth` | 492.92 MiB | v2 흑백 복원과 컬러 추론·학습에 쓰는 교사 모델 |
| `ckpoint/runs_newcolor_changemamba/best.pth` | 487.19 MiB | 컬러 복원 |
| `ckpoint/old/runs_newcolor_smoke/v2/best.pth` | 487.19 MiB | 이전 컬러 실험 |
| `ckpoint/old/runs_newcolor_smoke/v1/best.pth` | 183.53 MiB | 이전 컬러 실험 |

학습 데이터는 `train3/pre`, `train3/post`, `train3/label` 구조이며, `label/`에는 건물 폴리곤 JSON이 필요합니다. 데이터 로더는 파일명에서 `destroyed_`와 `_destroyed`를 제거한 이름으로 세 파일을 연결합니다.

## 추론

저장소 루트에서 경로를 환경에 맞게 지정하세요. `input/`은 입력 이미지 폴더입니다. 컬러 추론은 체크포인트가 기록한 흑백 교사 모델을 검증하므로 해당 파일을 사용합니다.

```bash
change=/path/to/ChangeMamba
cfg="$change/changedetection/configs/vssm1/vssm_tiny_224_0229flex.yaml"
python -m old.infer_changemamba_guided --changemamba-root "$change" --mamba-cfg "$cfg" \
  --checkpoint ckpoint/runs_changemamba_guided/v1/best.pth --input input/

python inference.py --changemamba-root "$change" --mamba-cfg "$cfg" \
  --color-checkpoint ckpoint/runs_newcolor_changemamba/best.pth \
  --gray-checkpoint ckpoint/runs_changemamba_guided/v2/best.pth --input input/
```

흑백 학습은 `train.py`에 `--data-root`, `--changemamba-root`, `--mamba-cfg`와 `--encoder-pretrained` 또는 `--bda-checkpoint`를 전달합니다. 컬러 학습은 `color_train.py`에 같은 데이터·환경 경로를 전달하고, 필요하면 `--gray-checkpoint`로 v2 파일 경로를 지정합니다. 컬러 코드의 기본 체크포인트 검색은 기존 학습 출력 경로를 먼저 확인한 뒤 이 폴더의 `ckpoint/`를 확인합니다.
