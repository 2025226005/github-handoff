# 강풍 피해 시뮬레이션 입력 자료

권한이 있는 원본 인수인계 폴더에서 필요한 자료를 아래 상대 경로로 복원하세요. 전체 `data/`는 약 154.14 GiB입니다. 다른 디스크로 옮기면 하드링크 텍스처가 일반 복사되므로 기존 문서 기준으로 약 160 GiB 이상의 여유 공간을 확보하세요.

| 경로 | 용도 |
| --- | --- |
| `data/vworld_national_lod4/` | 전국 텍스처·인덱스, 약 106.51 GiB |
| `data/map/` | 지도·도로경계·시설물 자료, 약 33.43 GiB |
| `data/building_matching/` | 건축물 대장·형상·매칭 조회 DB와 인덱스 |
| `data/building_register/2026-09/` | 실행기가 읽는 `schema.json`은 이 저장소에 포함. 건축물대장 원본은 인덱스를 다시 생성할 때 필요 |
| `data/region_cache/`, `data/elcity_texture/` | 기존 지형·영상·공간자료 캐시 및 엘시티 텍스처 |
| `src/street_scene/data/` | `elcity_1km.geojson`, `elcity_points.geojson` 엘시티 참조 자료 |
| `data/rescuenet/` | 피해율 분포 추출에 사용한 엑셀 자료. 실행에서 읽는 분포 JSON은 `src/region_scene/rescuenet_damage_distributions.json`에 있음 |
| `data/datasets/`, `data/changemamba_weights/` | 기존 학습 재현 및 전체 인수인계 검사 입력 |

## API 설정

VWorld는 PowerShell의 `$env:VWORLD_API_KEY`에 본인 키를 설정하거나 저장소 기준 `data/map/VWorld_API.txt` 한 줄에 입력합니다. 공공데이터 API를 사용하는 항목은 발급받은 키를 `data/map/`의 해당 파일에 입력합니다.

- `전국신호등표준데이터_api.txt`
- `전국주차장정보표준데이터_api.txt`
- `전국횡단보도표준데이터_api.txt`
- `행정안전부_공통POI_가로등_api.txt`

소스 폴더를 공유할 때는 위 API 키 파일을 제외하고 수신자가 자신의 키를 설정합니다. 원본 자료와 바이너리의 배포 범위는 해당 자료의 사용 조건을 따릅니다.
