# BOM — 병목 파지 로봇팔

> 03 Design ⑥ · 7일차 3.1 · 장면 v0

## 부품 목록

| 부품 | 사양 | 수량 | 시뮬레이션 요소 | 근거 문서 |
| --- | --- | ---: | --- | --- |
| 로봇팔 본체 | myCobot 280 M5Stack, 6축, 공칭 가반하중 250 g, 작업 반경 280 mm. 관절 구동부 포함 | 1대 | `g_base` 이하 팔 관절·링크와 액추에이터 | [구동·전기 설계서](drive.md#모터-사양) |
| 본체 동봉 DC 어댑터 | 구매 모델과 동봉 어댑터 라벨을 대조해 출력 전압·전류 확정 | 1개 | — | [구동·전기 설계서](drive.md#전원과-연결) |
| 두 손가락 그리퍼 | myCobot 280 Adaptive Gripper (`myCobot_gripperAg_white`), 110 g, 파지 범위 20~45 mm | 1개 | `gripper_base`와 `gripper_controller` | [기구 설계서](mechanism.md) · [구동·전기 설계서](drive.md#모터-사양) |
| 시험 병 | 병당 100 g, 높이 150 mm, 몸통 지름 50 mm, 병목 지름 24 mm. 투입 병 1개와 기존 병 3개 | 4개 | `bottle_target`, `bottle_placed_1`~`bottle_placed_3` | [장면 구성표](scene.md#구성) |
| 포장 상자 | 2×2 칸, 한 칸 내부 65 × 65 × 40 mm. 외벽·칸막이·바닥 두께 5 mm | 1개 | `packing_box`의 `box_wall_*`, `cell_floor_*`, `target_cell_floor` | [장면 구성표](scene.md#구성) |
| 투입 받침 | 70 × 70 × 20 mm 받침. 투입 구역 표시는 80 × 80 mm | 1개 | `support`, `pickup_zone` | [장면 구성표](scene.md#구성) · [장면 XML](../scenes/v0.xml) |
| B라인 적재면 | 200 × 200 × 20 mm로 단순화한 정지 벨트 표면 | 1개 | `conveyor_belt` | [장면 구성표](scene.md#구성) |
| 작업대와 로봇 장착판 | 상판 580 × 600 mm, 다리 4개, 로봇 장착판 1개 | 1세트 | `workbench_top`, `bench_leg_*`, `robot_mount_plate` | [장면 구성표](scene.md#구성) |
| 고정 RGB 카메라 | 투입부·배치부 각 1대, 작업면 위 0.75 m, 세로 화각 41°, FHD | 2대 | `pickup_view`, `packing_view` | [작업 영상](sensors.md#설치와-작업-영상) |
| 독립형 스탠드 | 각 스탠드에 바닥 고정판, 기둥, 브래킷 포함 | 2세트 | `pickup_stand`, `packing_stand` | [설치 전경](scene-v0-overview.png) |
| 손목 RGB 카메라 | 고정부 브래킷 포함, 전방 25° 기울임, 세로 화각 50°, FHD | 1대 | `gripper_base`의 `wrist_view` | [장착 근접도](scene-v0-wrist-mount.png) · [손목 영상](scene-v0-wrist-view.png) |

카메라별 본체와 렌즈는 한 대로 센다. 스탠드 고정판은 작업장 바닥에 체결한다. 목표 칸의 독립 바닥판과 하중 센서는 제외한다. 장착물의 실제 질량과 충돌 형상은 아직 모델링하지 않았다.

## 완제품 사용 시 확인 항목

| 항목 | 확인 내용 |
| --- | --- |
| 들어 올릴 수 있는 무게 | 그리퍼 110 g과 시험 병 100 g에 장착 부품, 손목 카메라, 손목이 지지하는 케이블의 질량을 더한다. 조립 상태의 질량과 무게중심을 제조사의 가반하중 적용 조건과 대조한다. [구동·전기 설계서](drive.md#남은-위험) |
| 센서 설치와 보정 | FHD 모드의 실제 화각과 최소 초점 거리, 장착 각도와 좌표 보정값을 확인한다. 손목 장착물과 케이블의 간섭, 촬영 시각 동기화와 해제 높이 오차를 확인한다. [센서 설계서](sensors.md#기능별-감지) |
