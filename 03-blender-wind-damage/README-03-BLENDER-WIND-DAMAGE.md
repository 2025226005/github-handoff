# 03 · Blender 강풍 피해 시뮬레이션

입력 좌표의 건물과 지형을 Blender로 구성한 뒤, 합성 강풍 피해를 적용해 재해 전·후 영상과 피해 마스크를 생성합니다.

## 3줄 요약

1. `03-blender-wind-damage/`에서 Python 3.12로 `setup_python.py`를 실행해 `.venv`와 라이브러리를 설치합니다.
2. Blender·Node.js와 원본 `data/` 자료를 준비한 뒤, `generate_coordinate.py`로 한 좌표를 생성하거나 `generate_random_dataset.py`로 여러 위치를 생성합니다.
3. `outputs/` 아래 날짜별 결과 폴더에서 `report.html`을 열어 재해 전·후 영상과 피해 마스크를 확인합니다.

## 실행 방법

Windows PowerShell에서 `03-blender-wind-damage/`로 이동한 뒤 실행합니다.

```powershell
py -3.12 setup_python.py
py -3.12 src/run.py check
py -3.12 generate_coordinate.py --lat 35.16046 --lon 129.17010 --buildings-only
```

`generate_coordinate.py`를 옵션 없이 실행하면 위도·경도와 피해 비율을 입력받습니다. `--buildings-only`는 건물과 지형만 생성하는 옵션입니다.

```powershell
# 전국 무작위 위치에서 1쌍 생성
py -3.12 generate_random_dataset.py --count 1

# 지정한 지역에서 생성
py -3.12 generate_random_dataset.py --region "서울 동작구" --count 5

# 중단된 데이터셋 이어서 생성
py -3.12 generate_random_dataset.py --resume "outputs/기존_결과_폴더"
```

`generate_random_dataset.py`를 옵션 없이 실행하면 생성 개수를 묻고 기본값은 `300`쌍입니다. `src/run.py`를 옵션 없이 실행하면 좌표 생성, 데이터셋 생성·재개, 환경 검사 메뉴가 열립니다.

## 파일 역할

| 파일 | 역할 |
| --- | --- |
| `setup_python.py`, `src/requirements.txt` | Python 3.12 가상환경과 라이브러리 설치 |
| `generate_coordinate.py` | 지정한 위도·경도의 전후 영상 한 쌍과 피해 마스크 생성 |
| `generate_random_dataset.py` | 전국 무작위 또는 지정 지역의 데이터셋 생성·재개 |
| `src/run.py`, `src/*.cmd` | 실행 메뉴와 Windows용 바로 실행 파일 |
| `src/Check_Handoff.py` | Blender, Node.js, 건물 DB, 텍스처, 기존 학습 자료 검사 |
| `src/region_scene/` | 지형·건물 준비, 피해 적용, Blender 렌더링, 결과 패키징 |
| `src/map3d/`, `src/building_matching/`, `src/street_scene/` | 지도 자료 조회, 건물 모델 매칭, 도로·시설물 처리 |

## 입력 자료와 결과

- **원본 자료.** ZIP의 `data/README.md`에 나오는 상대 경로대로 원본 자료를 복원합니다. 주요 입력은 `data/vworld_national_lod4/`의 건물 텍스처와 인덱스, `data/map/`의 지도·도로·시설물 자료, `data/building_matching/`의 건물 매칭 DB입니다. 자료 안내에 기록된 전체 `data/` 크기는 약 154 GiB입니다.
- **Blender와 API.** Blender는 `PATH`에서 찾거나 `BLENDER_EXECUTABLE`로 지정할 수 있습니다. 온라인으로 VWorld 자료를 조회할 때는 `VWORLD_API_KEY` 환경 변수 또는 `data/map/VWorld_API.txt`에 본인 키를 설정합니다. 도로·시설물 조회용 키 파일은 `data/README.md`를 참고합니다.
- **좌표 한 곳 결과.** `images/`에 전후 영상, `masks/`에 피해 마스크, `json/pair_metadata.json`에 좌표와 피해 정보가 저장됩니다. `report.html`은 비교 화면이고 `model.blend`는 Blender 장면입니다.
- **데이터셋 결과.** `images/before/`, `images/after/`, `masks/`, `json/manifest.json`에 저장됩니다. ChangeMamba용 건물 피해 평가와 시설물 변화탐지 형식으로 변환할 때는 `src/region_scene/export_changemamba_dataset.py`를 사용합니다.

## 코드 설명

### `src/run.py`

- `11~31` 작업 폴더, `.venv`, 실행 메뉴와 스크립트 연결
- `34~54` Python 3.12 검사, 가상환경 생성, 패키지 설치
- `57~84` 대화형 메뉴에서 개수·지역·출력 경로 입력
- `87~120` 명령 해석 후 가상환경에서 해당 작업 실행

### `src/region_scene/generate_coordinate_pair.py`

- `33~64` 영상·마스크·JSON 파일을 결과 폴더별로 정리
- `234~260` 설정 검증, 결과 경로 생성, 지형·건물 자료 준비
- `303~337` Blender 렌더링 요청, 결과 패키징, 보고서 경로 출력
- `349~369` 위도·경도, 촬영 범위, 피해 비율, 등급, 출력 경로 설정

### `src/region_scene/generate_dataset.py`

- `127~175` 전후 영상과 마스크 검사 및 파일 분류
- `307~351` 데이터셋 목록 JSON과 비교 보고서 생성
- `353~392` 데이터셋 생성·재개 설정과 결과 경로 준비
- `693~726` 생성 쌍 수, 행정구역, 피해 비율, 재개 폴더 설정

### `src/region_scene/build_scene.py`

- `16~18` Blender가 렌더링할 장면 계획 JSON 읽기
- `102~121` 재해 전·후 장면에 공통 카메라 설정
- `249~282` 영상과 마스크 렌더링
- `315~325` 좌표 생성용 Blender 장면 저장

### `src/region_scene/export_changemamba_dataset.py`

- `108~141` 전후 영상과 마스크를 `building_bda/`, `facility_bcd/` 형식으로 변환
- `228~235` 원본 결과 폴더, 변환 결과 경로, 데이터 분할 설정
