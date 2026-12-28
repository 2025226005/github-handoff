# 강풍 피해 시뮬레이션 자료 준비

다운로드와 키 발급은 각자 진행합니다. 모든 경로는 `setup_python.py`가 있는 폴더 기준입니다. 먼저 [지도 파일](#직접-다운로드하는-지도-파일)과 [건축물대장](#건축물대장-받기)을 받고, [API 키](#api-키-발급과-저장)를 설정한 뒤 [데이터 구축 명령](#vworld-텍스처와-건물-조회-db-만들기)을 실행하세요. [설치 및 실행 방법](../README.md)

## 건축물대장 받기

건축HUB에 로그인해 **대용량 제공 서비스 → 건축물대장 → 표제부 (2026년 09월)**를 선택합니다. 압축을 풀어 `mart_djy_03.txt`를 `data/building_register/2026-09/raw/mart_djy_03.txt`에 저장합니다. 해당 버전의 `schema.json`은 저장소에 있습니다. SQLite 인덱스는 TXT 내부의 바이트 위치를 참조하므로 원본 인코딩, 줄바꿈, 행 순서를 유지하세요. [건축HUB 대용량 제공 서비스](https://www.hub.go.kr/portal/opn/lps/idx-lgcpt-pvsn-srvc-list.do?pageIndex=14)

## VWorld 텍스처와 건물 조회 DB 만들기

Python 3.12, Blender와 Node.js를 준비하고 `python setup_python.py`로 환경을 설치합니다. 구축 명령은 설치된 가상환경의 Python으로 실행합니다. Linux에서는 `source .venv/bin/activate`, Windows PowerShell에서는 `.\.venv\Scripts\Activate.ps1`을 사용하거나 `python` 자리에 `.\.venv\Scripts\python.exe`를 씁니다.

브이월드 LoD4 목록에 게시된 국내 타일에서 텍스처를 수집하고 건축물대장과 연결합니다. 수집 전 자료 제공 범위와 이용 조건을 확인하세요. 3D 원천 자료 관련 문의는 브이월드 운영기관으로 하면 됩니다. [브이월드 서비스 안내](https://www.spacen.or.kr/business/vworld)

아래 명령을 순서대로 실행합니다.

| 순서 | 명령 | 생성되는 파일 |
| --- | --- | --- |
| 1 | `python src/building_matching/title_index.py` | `data/building_matching/title_register.sqlite3`, `title_index_summary.json` |
| 2 | `python src/vworld_texture_probe/national_lod4.py --index-only` | `data/vworld_national_lod4/`에 LoD4 타일 목록과 카탈로그 JSON |
| 3 | `python src/building_matching/catalog_inventory.py` | `data/building_matching/model_catalog.sqlite3` |
| 4 | `python src/vworld_texture_probe/national_textures.py --transfer-mode temporary` | `data/vworld_national_lod4/textures/`, `download.sqlite3`, `progress.json` |
| 5 | `python src/building_matching/harvest_model_metadata.py --nationwide` | `data/building_matching/model_metadata.sqlite3`와 `metadata_progress.json` |
| 6 | `python src/building_matching/match_national.py` | `data/building_matching/national_matches.sqlite3`와 `national_matching_progress.json` |

4단계는 타일을 임시로 전송하고 텍스처만 보관합니다. 기존 수집 기준으로 전국 LoD4 텍스처와 인덱스는 약 106.5 GiB였고, 수집기는 디스크 여유 공간이 50 GiB 아래로 내려가면 멈춥니다. 목록 수집이나 텍스처 다운로드가 중단되면 해당 명령에 `--resume`을 붙여 실행하세요. 5·6단계는 같은 명령을 다시 실행하면 이전 기록을 이어 사용합니다. 서비스가 요청을 거부하거나 호출을 제한하면 안내를 확인한 뒤 진행하세요.

4단계의 `data/vworld_national_lod4/progress.json`에서 `phase`와 실패한 타일 수를 볼 수 있습니다. 5·6단계의 진행 파일은 `data/building_matching/`에 저장됩니다. 공개 서비스와 원본 데이터가 갱신되면 타일 수, 건물 매칭 결과와 외관이 달라질 수 있습니다.

## 직접 다운로드하는 지도 파일

`data/map/` 폴더를 만들고 아래 파일을 바로 넣습니다. SHP ZIP은 압축을 유지하고, 가로수 자료는 CSV로 저장합니다.

| 자료 | 받아야 할 파일 | 코드에서 쓰는 곳 | 다운로드 |
| --- | --- | --- | --- |
| 국토지리정보원 연속수치지형도 도로경계_면 | `(연속수치지형도)도로경계_면_001.zip`, `(연속수치지형도)도로경계_면_002.zip` 두 개 | 좌표 생성·무작위 생성의 도로 표면. 브이월드 다운로드 목록에서 SHP ZIP 두 개를 받습니다. | [브이월드 도로경계_면](https://www.vworld.kr/dtmk/dtmk_ntads_s002.do?svcCde=MK&dsId=30179) · [데이터 안내](https://data.edmgr.kr/dataView.do?id=vworld_open_30179) |
| 국토지리정보원 연속수치지형도 주차장 | `N3A_C0430000.zip` | 주차장 경계와 경계 내부의 차량 배치. 주차장 API의 위치·구획 수와 함께 사용합니다. | [브이월드 주차장](https://www.vworld.kr/dtmk/dtmk_ntads_s002.do?svcCde=MK&dsId=30229) |
| 산림청 도시숲가로수관리 가로수 현황 | `산림청_도시숲가로수관리 가로수 현황_20250826.csv` | 좌표 생성 장면에서 가로수 위치, 수종, 흉고직경을 읽습니다. | [공공데이터포털 가로수 현황](https://www.data.go.kr/data/15120900/fileData.do) |
| 해양수산부 국립해양조사원 해안선 | `해양수산부 국립해양조사원_해안선_20251231.zip` | 좌표 생성 장면에서 바다와 육지의 경계를 보완합니다. | [공공데이터포털 해안선](https://www.data.go.kr/data/15083948/fileData.do) |

브이월드에서 로그인 또는 다운로드 도구 설치를 요구하면 해당 데이터 상세 화면의 안내를 따르세요. 도로 자료의 화면 구성이 달라졌다면 브이월드 공간정보 다운로드에서 **연속수치지형도 도로경계_면**을 검색하세요.

## API 키 발급과 저장

| API | 발급 방법 | 저장 파일 |
| --- | --- | --- |
| 브이월드 오픈 API | 브이월드 로그인 → **오픈API → 인증키 발급**. 활용 API에서 **데이터 API**와 **WMTS/TMS API**를 선택합니다. 코드 요청의 도메인은 `localhost`이므로 발급 시 로컬 실행에 맞게 등록하세요. 건물 외곽·속성, 행정구역 경계, 항공영상에 사용합니다. [브이월드 인증키 신청 안내](https://www.spacen.or.kr/business/vworld) | `data/map/VWorld_API.txt` |
| 전국신호등표준데이터 | 공공데이터포털 로그인 → 데이터 상세 → **오픈 API → 활용신청**. 좌표 생성과 무작위 생성에서 등록된 차량 신호등 좌표를 조회합니다. [전국신호등표준데이터](https://www.data.go.kr/data/15028198/standard.do) | `data/map/전국신호등표준데이터_api.txt` |
| 전국횡단보도표준데이터 | 공공데이터포털 로그인 → 데이터 상세 → **오픈 API → 활용신청**. 좌표 생성에서 횡단보도 위치·폭·길이와 보행자 신호등 여부를 읽습니다. [전국횡단보도표준데이터](https://www.data.go.kr/data/15028201/standard.do) | `data/map/전국횡단보도표준데이터_api.txt` |
| 전국주차장정보표준데이터 | 공공데이터포털 로그인 → 데이터 상세 → **오픈 API → 활용신청**. 좌표 생성과 무작위 생성에서 주차장 위치와 구획 수를 조회합니다. [전국주차장정보표준데이터](https://www.data.go.kr/data/15012896/standard.do) | `data/map/전국주차장정보표준데이터_api.txt` |
| 행정안전부 공통POI(가로등) | 재난안전데이터 공유플랫폼 로그인 → **데이터 이용신청** → 승인 후 인증키 확인. 신청 화면에서 IP를 요구하면 실제 실행 서버의 공인 IP를 입력합니다. 좌표 생성에서 가로등 위치를 조회합니다. [재난안전데이터 공유플랫폼 가로등](https://www.safetydata.go.kr/disaster-data/view?dataSn=75) · [공공데이터포털 안내](https://www.data.go.kr/data/15150668/openapi.do) | `data/map/행정안전부_공통POI_가로등_api.txt` |

각 파일에 발급받은 키만 UTF-8 텍스트 한 줄로 저장하세요. 공공데이터포털에서 키를 두 가지 형태로 보여주면 일반 인증키(Decoding)를 쓰면 됩니다. 브이월드 키는 `VWORLD_API_KEY` 환경 변수로도 설정할 수 있으며, 설정돼 있으면 파일보다 우선합니다. 키 파일은 GitHub와 공유용 압축에서 빼고, 인수자가 자기 계정으로 발급받습니다.

로그의 `[API 경고]`에 서비스명이 나오면 해당 파일명, 승인·만료 상태, 호출 한도를 확인하세요. 키가 정상이어도 제공기관에 등록 자료가 없는 지역에서는 시설 조회 결과가 0건일 수 있습니다.

## 실행할 때 자동으로 가져오는 자료

| 자료 | 사용처 | 출처 |
| --- | --- | --- |
| Copernicus DEM GLO-30 | 대상 위치의 지형 높이 | [AWS Copernicus DEM](https://registry.opendata.aws/copernicus-dem/) |
| ESA WorldCover 2021 v200 | 무작위 후보에서 지도상 수역이 40% 미만인지 검사하고 시가지 후보를 선별합니다. 좌표 생성에서는 해안선 판정에 활용합니다. | [AWS ESA WorldCover](https://registry.opendata.aws/esa-worldcover-vito/) |
| geoBoundaries 대한민국 국경 ADM0 | 전국 무작위 촬영 위치를 대한민국 범위 안에서 뽑습니다. | [geoBoundaries API 안내](https://www.geoboundaries.org/api) |

인터넷이 연결된 실행에서 해당 범위의 자료를 요청하고 로컬에 캐시합니다. 오프라인 옵션은 본인이 온라인으로 먼저 조회해 캐시한 범위에서 사용합니다.

## 별도 보관 자료

전국 세분류 토지피복지도는 별도 분석용입니다. 현재 무작위 후보의 수역 검사에는 자동으로 조회하는 ESA WorldCover를 사용합니다. 차도·보도경계면, 하천·철도 자료는 별도 검토에서 사용했습니다.

- **RescueNet** 원본 영상·라벨과 `data/rescuenet/`의 엑셀은 피해 분포를 다시 산정할 때 사용합니다. 현재 생성기는 저장소의 `src/region_scene/rescuenet_damage_distributions.json`을 읽습니다. [RescueNet 공식 저장소와 다운로드 안내](https://github.com/BinaLab/RescueNet-A-High-Resolution-Post-Disaster-UAV-Dataset-for-Semantic-Segmentation)
- **엘시티 초기 예시**의 LoD1 타일, 위치 대조 JSON 및 시설 참조 GeoJSON은 별도 실험용입니다. 새로 구축한 환경에서는 전국 LoD4 목록과 실행 중 조회한 지도·시설 자료를 사용합니다.
- **ChangeMamba 실험**에서 쓸 새 학습·검증·테스트 영상은 이 프로젝트에서 생성합니다. Blender에서 장면을 만드는 절차는 생성한 영상의 학습이나 모델 가중치 준비와 독립적으로 실행됩니다.

## 설치 확인

직접 받은 원본과 생성한 DB를 검사하려면 `python src/run.py check --generation-only`를 실행합니다. 그다음 좌표 한 곳을 생성하세요. 결과는 `outputs/`의 날짜별 폴더에 재해 전·후 이미지, 마스크, JSON, Blender 모델로 저장됩니다.

```bash
python generate_coordinate.py --lat 35.160460 --lon 129.170100 --size 230 --damage-percent 80
```

