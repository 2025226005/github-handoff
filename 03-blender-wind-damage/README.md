# 03 · Blender 강풍 피해 시뮬레이션

입력 좌표의 건물과 지형을 Blender로 구성한 뒤, 합성 강풍 피해를 적용해 재해 전·후 영상과 피해 마스크를 생성합니다.

## 3줄 요약

1. Python 3.12, Blender, Node.js를 준비하고 `setup_python.py`로 가상환경을 설치합니다.
2. 인계받은 텍스처·건물 DB를 `data/`에 복원하고, 지도 파일과 API 키를 준비합니다.
3. 좌표 한 곳 또는 여러 위치의 데이터셋을 생성하고, `outputs/`의 `report.html`에서 전·후 영상과 피해 마스크를 확인합니다.

## 자료 준비

경로는 `setup_python.py`가 있는 `03-blender-wind-damage/` 폴더 기준입니다. 연구실에서 인계받은 자료는 기존 상대 경로를 유지합니다. 전국 LoD4 텍스처와 인덱스만 약 106.5 GiB이며, 전체 `data/` 보관본은 약 154 GiB입니다.

### 인수인계 자료

| 저장 경로 | 준비할 자료 |
| --- | --- |
| `data/vworld_national_lod4/` | 전국 LoD4 `textures/`, `download.sqlite3`, `progress.json` |
| `data/building_matching/` | `title_register.sqlite3`, `title_index_summary.json`, `model_catalog.sqlite3`, `model_metadata.sqlite3`, `national_matches.sqlite3`. 기존 조회 자료를 재사용할 경우 `national_gis_cache/`도 함께 복원합니다. |
| `data/building_register/2026-09/raw/` | 건축물대장 표제부 원본 `mart_djy_03.txt`입니다. SQLite가 원본 바이트 위치를 참조하므로 인코딩, 줄바꿈, 행 순서를 유지합니다. [건축HUB 대용량 제공 서비스](https://www.hub.go.kr/portal/opn/lps/idx-lgcpt-pvsn-srvc-list.do?pageIndex=14) |
| `data/building_height_comparison/`, `data/elcity_texture/` | `model_footprints.json`과 엘시티 텍스처 보관본 `converted_entries.json`, `tiles/` |
| `data/region_cache/` | 기존에 생성한 지역의 지형·영상 캐시입니다. 오프라인에서 같은 지역을 재현할 때 사용합니다. |
| `data/datasets/`, `data/changemamba_weights/` | 기존 ChangeMamba 실험용 데이터와 가중치입니다. 전체 인수인계 검사는 `data/datasets/`의 기존 파일도 확인합니다. |

### 지도 파일과 API 키

아래 지도 파일은 `data/map/`에 둡니다. SHP 자료는 ZIP 상태로 둡니다.

| 자료 | 파일명 | 다운로드 |
| --- | --- | --- |
| 도로 경계 | `(연속수치지형도)도로경계_면_001.zip`, `(연속수치지형도)도로경계_면_002.zip` | [브이월드](https://www.vworld.kr/dtmk/dtmk_ntads_s002.do?svcCde=MK&dsId=30179) |
| 주차장 | `N3A_C0430000.zip` | [브이월드](https://www.vworld.kr/dtmk/dtmk_ntads_s002.do?svcCde=MK&dsId=30229) |
| 가로수 | `산림청_도시숲가로수관리 가로수 현황_20250826.csv` | [공공데이터포털](https://www.data.go.kr/data/15120900/fileData.do) |
| 해안선 | `해양수산부 국립해양조사원_해안선_20251231.zip` | [공공데이터포털](https://www.data.go.kr/data/15083948/fileData.do) |

온라인 조회에는 아래 키를 각 경로에 UTF-8 한 줄로 저장합니다. `VWORLD_API_KEY` 환경 변수를 설정하면 VWorld 키 파일보다 먼저 읽습니다. API 키는 각자 발급받습니다.

| API | 저장 경로 | 발급 안내 |
| --- | --- | --- |
| VWorld | `data/map/VWorld_API.txt` | [브이월드 오픈 API](https://www.spacen.or.kr/business/vworld) |
| 신호등 | `data/map/전국신호등표준데이터_api.txt` | [공공데이터포털](https://www.data.go.kr/data/15028198/standard.do) |
| 횡단보도 | `data/map/전국횡단보도표준데이터_api.txt` | [공공데이터포털](https://www.data.go.kr/data/15028201/standard.do) |
| 주차장 | `data/map/전국주차장정보표준데이터_api.txt` | [공공데이터포털](https://www.data.go.kr/data/15012896/standard.do) |
| 가로등 | `data/map/행정안전부_공통POI_가로등_api.txt` | [재난안전데이터 공유플랫폼](https://www.safetydata.go.kr/disaster-data/view?dataSn=75) |

온라인 실행 시 지형 높이(Copernicus DEM), 수역·토지피복(ESA WorldCover), 전국 경계(geoBoundaries)는 코드가 조회합니다.

## 실행 방법

Windows PowerShell에서 `03-blender-wind-damage/`로 이동한 뒤 실행합니다. Blender는 `PATH` 또는 `BLENDER_EXECUTABLE`로 찾을 수 있게 하고, Node.js는 `PATH`에 등록합니다.

```powershell
py -3.12 setup_python.py
py -3.12 generate_coordinate.py --lat 35.16046 --lon 129.17010 --size 230 --damage-percent 80
```

`generate_coordinate.py`를 옵션 없이 실행하면 위도·경도와 피해 비율을 입력받습니다. `--buildings-only`를 붙이면 건물과 지형을 중심으로 생성합니다. 기존 학습 데이터까지 복원했다면 `py -3.12 src/run.py check`로 전체 인수인계 자료를 검사할 수 있습니다.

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

## 결과 확인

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
