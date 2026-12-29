# 03 · Blender 강풍 피해 시뮬레이션

입력 좌표의 건물과 지형을 Blender로 구성한 뒤, 합성 강풍 피해를 적용해 재해 전·후 영상과 피해 마스크를 생성합니다.

## 3줄 요약

1. Python 3.12, Blender, Node.js를 준비하고 `setup_python.py`로 가상환경을 설치합니다.
2. 아래 표에서 원본 파일을 각각 내려받고 API 키를 발급합니다. LoD4 텍스처와 건물 조회 DB는 별도 구축 자료입니다.
3. 좌표 한 곳 또는 여러 위치의 데이터셋을 생성하고, `outputs/`의 `report.html`에서 전·후 영상과 피해 마스크를 확인합니다.

## Blender와 Draco 준비

Windows용 Blender 4.5 LTS를 설치합니다. 이 프로그램은 Blender에 포함된 `extern_draco.dll`을 사용해 압축된 3D 건물 모델을 읽습니다. [Blender 4.5 LTS 다운로드](https://www.blender.org/releases/4-5/)

기본 위치에 설치했다면 아래 명령으로 실행 파일과 Draco 라이브러리 경로를 지정할 수 있습니다. 다른 폴더에 설치했다면 `$blenderRoot`를 실제 경로로 바꿉니다.

```powershell
$blenderRoot = 'C:\Program Files\Blender Foundation\Blender 4.5'
$env:BLENDER_EXECUTABLE = Join-Path $blenderRoot 'blender.exe'
$env:BLENDER_DRACO_LIBRARY = Join-Path $blenderRoot '4.5\scripts\addons_core\io_scene_gltf2\extern_draco.dll'
Test-Path -LiteralPath $env:BLENDER_EXECUTABLE
Test-Path -LiteralPath $env:BLENDER_DRACO_LIBRARY
```

두 명령이 모두 `True`를 출력하면 같은 PowerShell 창에서 실행합니다. Draco 파일이 다른 위치에 있으면 Blender 설치 폴더에서 `extern_draco.dll`을 찾아 해당 경로를 지정합니다. Blender 버전을 바꿀 때는 실행 파일과 DLL 모두 같은 설치본을 사용합니다.

## 자료 준비

경로는 `setup_python.py`가 있는 `03-blender-wind-damage/` 폴더 기준입니다. 제공 기관에서 파일을 개별로 내려받아 표의 경로에 저장합니다.

### 직접 다운로드할 파일

| 자료 | 내려받을 파일 | 저장 폴더 | 다운로드 |
| --- | --- | --- | --- |
| 도로 경계 | 로더에 맞는 도로경계면 SHP ZIP 두 개. 기존 파일명은 `(연속수치지형도)도로경계_면_001.zip`, `(연속수치지형도)도로경계_면_002.zip`입니다. | `data/map/` | [브이월드](https://www.vworld.kr/dtmk/dtmk_ntads_s002.do?svcCde=MK&dsId=30179) |
| 주차장 | `N3A_C0430000.zip` | `data/map/` | [브이월드](https://www.vworld.kr/dtmk/dtmk_ntads_s002.do?svcCde=MK&dsId=30229) |
| 가로수 | `산림청_도시숲가로수관리 가로수 현황_20250826.csv` | `data/map/` | [공공데이터포털](https://www.data.go.kr/data/15120900/fileData.do) |
| 해안선 | `해양수산부 국립해양조사원_해안선_20251231.zip` 형식의 전국 해안선 SHP ZIP | `data/map/` | [공공데이터포털](https://www.data.go.kr/data/15083948/fileData.do) |
| 건축물대장 표제부 | 건축HUB에서 제공년월 `2026-09`의 건축물대장 표제부 ZIP을 받은 뒤 `mart_djy_03.txt`를 꺼냅니다. | `data/building_register/2026-09/raw/` | [건축HUB](https://www.hub.go.kr/portal/opn/lps/idx-lgcpt-pvsn-srvc-list.do?pageIndex=14) |

지도 SHP는 ZIP 상태로 둡니다. 도로경계면이 지역별로 제공되는 경우 현재 로더의 ZIP 2개 조건과 형식이 맞는지 확인합니다. 건축물대장 TXT는 SQLite 인덱스가 바이트 위치를 참조하므로 인코딩, 줄바꿈, 행 순서를 유지합니다. [도로경계면 데이터 안내](https://data.edmgr.kr/dataView.do?id=vworld_open_30179)

### 별도 구축이 필요한 자료

위 표의 공개 원본을 내려받은 뒤 LoD4 텍스처와 건물 조회 DB 등 프로젝트용 자료를 준비해야 합니다. 현재 GitHub에는 이 자료를 처음부터 만드는 데 필요한 수집·인덱싱·매칭 코드의 일부가 빠져 있습니다. 아래 항목의 완성본 다운로드 링크도 확인되지 않아, **공개 파일만 받은 상태에서는 현재 코드로 첫 생성까지 완료할 수 없습니다.**

| 저장 경로 | 코드가 읽는 자료 |
| --- | --- |
| `data/vworld_national_lod4/` | LoD4 `textures/`, `download.sqlite3`, `progress.json`. 기존 구축본 기준 약 106.5 GiB입니다. |
| `data/building_matching/` | `title_register.sqlite3`, `title_index_summary.json`, `model_catalog.sqlite3`, `model_metadata.sqlite3`, `national_matches.sqlite3` |
| `data/building_height_comparison/`, `data/elcity_texture/` | `model_footprints.json`, `converted_entries.json`, 엘시티 텍스처 `tiles/` |

기존 지역을 오프라인으로 재현할 때는 `data/region_cache/`와 `data/building_matching/national_gis_cache/`가 필요합니다. 기존 ChangeMamba 실험 자료는 `data/datasets/`와 `data/changemamba_weights/`에 해당합니다.

### API 키

온라인 조회에는 아래 키를 각 경로에 UTF-8 한 줄로 저장합니다. `VWORLD_API_KEY` 환경 변수를 설정하면 VWorld 키 파일보다 먼저 읽습니다. API 키는 각자 발급받습니다.

| API | 저장 경로 | 발급 안내 |
| --- | --- | --- |
| VWorld | `data/map/VWorld_API.txt` | [브이월드 오픈 API](https://www.spacen.or.kr/business/vworld) |
| 신호등 | `data/map/전국신호등표준데이터_api.txt` | [공공데이터포털](https://www.data.go.kr/data/15028198/standard.do) |
| 횡단보도 | `data/map/전국횡단보도표준데이터_api.txt` | [공공데이터포털](https://www.data.go.kr/data/15028201/standard.do) |
| 주차장 | `data/map/전국주차장정보표준데이터_api.txt` | [공공데이터포털](https://www.data.go.kr/data/15012896/standard.do) |
| 가로등 | `data/map/행정안전부_공통POI_가로등_api.txt` | [재난안전데이터 공유플랫폼](https://www.safetydata.go.kr/disaster-data/view?dataSn=75) |

### VWorld 키 발급 순서

1. 브이월드에 로그인하고 **오픈API → 인증키 발급**을 엽니다. [브이월드 인증키 신청 안내](https://www.spacen.or.kr/business/vworld)
2. 서비스 URL을 `http://localhost/`로 등록합니다. 이 코드는 `localhost`로 요청합니다. 활용 API에서 **2D 데이터 API**와 **WMTS/TMS API**를 선택합니다. 각각 건물 정보와 항공영상 조회에 사용합니다.
3. 발급된 키만 `data/map/VWorld_API.txt`에 한 줄로 저장합니다. 이미 키가 있다면 인증키 관리에서 등록 URL과 활용 API를 확인합니다.

### 실행 중 자동으로 받는 자료

온라인 실행 시 코드는 VWorld에서 대상 지역의 건물 정보와 항공영상을 조회하고, Copernicus DEM에서 지형 높이, ESA WorldCover에서 수역·토지피복, geoBoundaries에서 전국 경계 자료를 가져옵니다.

## 실행 방법

Windows PowerShell에서 `03-blender-wind-damage/`로 이동한 뒤 실행합니다. Blender는 `PATH` 또는 `BLENDER_EXECUTABLE`로 찾을 수 있게 하고, Node.js는 `PATH`에 등록합니다.

```powershell
py -3.12 setup_python.py
```

### 첫 실행 확인

위의 별도 구축 자료와 VWorld 키까지 준비한 뒤, 먼저 건물과 지형만 `256×256`으로 한 쌍 생성합니다. `outputs/`에 생긴 날짜별 폴더에서 `report.html`을 열어 재해 전·후 영상과 피해 마스크를 확인합니다.

```powershell
py -3.12 generate_coordinate.py --lat 35.16046 --lon 129.17010 --size 230 --damage-percent 80 --buildings-only --render-size 256 --samples 1
```

지도 파일과 시설물 API 키까지 준비했다면 전체 장면을 생성합니다.

```powershell
py -3.12 generate_coordinate.py --lat 35.16046 --lon 129.17010 --size 230 --damage-percent 80
```

`generate_coordinate.py`를 옵션 없이 실행하면 위도·경도와 피해 비율을 입력받습니다. 기존 학습 데이터까지 복원했다면 `py -3.12 src/run.py check`로 전체 인수인계 자료를 검사할 수 있습니다.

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
