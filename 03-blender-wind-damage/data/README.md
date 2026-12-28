# 강풍 피해 시뮬레이션 자료 준비

모든 경로는 `setup_python.py`가 있는 프로젝트 최상위 폴더 기준입니다. 먼저 [인수인계 자료](#인수인계-자료)를 복원하고, [지도 파일](#직접-다운로드하는-지도-파일)을 `data/map/`에 넣은 뒤 [API 키](#api-키-발급과-저장)를 설정하세요. 자료는 각 제공처가 허용하는 범위에서 인계합니다. [실행 방법](../README.md)

## 인수인계 자료

연구실에서 인계받은 원본의 상대 경로를 유지하세요. 전국 LoD4 텍스처·인덱스만 약 106.5 GiB입니다. 아래 파일은 현재 코드가 읽는 경로입니다.

| 저장 경로 | 획득 방법과 용도 |
| --- | --- |
| `data/vworld_national_lod4/` | 기존 수집본의 `textures/`, `download.sqlite3`, `progress.json`을 함께 복원합니다. SQLite에 타일과 텍스처 파일의 연결 정보가 들어 있습니다. |
| `data/building_matching/` | 기존 작업에서 만든 `title_register.sqlite3`, `title_index_summary.json`, `model_catalog.sqlite3`, `model_metadata.sqlite3`, `national_matches.sqlite3`를 복원합니다. 타일 범위 조회, 대장 매칭, 대체 텍스처 검색에 사용합니다. 확보한 `national_gis_cache/`도 같은 위치에 복원하면 기존 조회 자료를 재사용합니다. |
| `data/building_register/2026-09/raw/mart_djy_03.txt` | 인계받은 원본 TXT를 복원하거나 아래 건축HUB에서 **2026년 9월 표제부 ZIP**을 내려받아 압축을 풉니다. 함께 쓰는 `data/building_register/2026-09/schema.json`은 코드 사본에 포함됩니다. |
| `data/building_height_comparison/model_footprints.json` | 기존 엘시티 원본 모델의 윤곽과 타일 URL을 기록한 파일입니다. 인계 자료에서 복원합니다. |
| `data/elcity_texture/` | 기존 `converted_entries.json`과 `tiles/`를 함께 복원합니다. 엘시티 부근의 원본 타일을 재사용합니다. |

브이월드 키는 항공 배경과 건물·행정구역 자료를 실행 중 조회하는 데 사용합니다. 전국 LoD4 텍스처와 연결 DB는 기존 수집·가공본을 복원해야 재현할 수 있습니다. 보관본이 없으면 브이월드에 3D 원천 자료의 제공 범위와 신청 방법을 문의하세요. [브이월드 서비스 및 담당 기관 안내](https://www.spacen.or.kr/business/vworld)

건축물대장 원본이 필요하면 건축HUB에 로그인해 **대용량 제공 서비스 → 건축물대장 → 표제부 (2026년 09월)**를 선택합니다. 압축을 풀어 `mart_djy_03.txt`를 위 `raw/` 경로에 둡니다. SQLite 인덱스가 이 TXT의 바이트 위치를 참조하므로 파일의 인코딩, 줄바꿈, 행 순서를 그대로 유지하세요. 인덱스까지 다시 만들 때는 같은 자료의 `audit.json`도 복원한 뒤 `python src/building_matching/title_index.py`를 실행합니다. [건축HUB 대용량 제공 서비스](https://www.hub.go.kr/portal/opn/lps/idx-lgcpt-pvsn-srvc-list.do?pageIndex=14)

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

인터넷이 연결된 첫 실행에서 해당 범위의 자료를 요청합니다. 이전에 생성한 지역을 오프라인으로 재현하려면 기존 `data/region_cache/`와 지역 GIS 캐시도 인계받으세요.

## 별도 보관 자료

원본 `data/map/토지피폭도/`에 있는 전국 세분류 토지피복지도 약 29.91 GiB는 별도 보관본입니다. 현재 무작위 후보의 수역 검사는 ESA WorldCover를 사용하므로 실행용 자료를 전송할 때 이 폴더를 제외할 수 있습니다. 차도·보도경계면, 하천·철도 자료도 기존 검토용 보관본입니다.

- **RescueNet** 원본 영상·라벨과 `data/rescuenet/`의 엑셀은 피해 분포를 다시 산정할 때 사용합니다. 현재 생성기는 저장소의 `src/region_scene/rescuenet_damage_distributions.json`을 읽습니다. [RescueNet 공식 저장소와 다운로드 안내](https://github.com/BinaLab/RescueNet-A-High-Resolution-Post-Disaster-UAV-Dataset-for-Semantic-Segmentation)
- **엘시티 참조 GeoJSON** `elcity_1km.geojson`과 `elcity_points.geojson`은 확보한 경우 `src/street_scene/data/`에 둡니다. 엘시티 예시와 일부 시설 조회 실패 시 참조에 사용합니다.
- **ChangeMamba 실험 재현**에 필요한 기존 학습·검증·테스트 데이터와 가중치는 인계 자료에서 `data/datasets/`, `data/changemamba_weights/`에 복원합니다.

## 설치 확인

자료를 복원하고 환경을 설치한 뒤 아래 명령으로 먼저 좌표 한 곳을 생성하세요. 성공하면 `outputs/`의 날짜별 폴더에 재해 전·후 이미지, 마스크, JSON, Blender 모델이 저장됩니다.

```bash
python generate_coordinate.py --lat 35.160460 --lon 129.170100 --size 230 --damage-percent 80
```

기존 ChangeMamba 자료까지 인계받았다면 `python src/run.py check`로 DB, 텍스처 표본, 도로 ZIP, 학습·테스트 파일과 Blender Draco 로드를 검사할 수 있습니다.
