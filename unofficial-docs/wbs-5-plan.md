# WBS 5번 — S0 초기화·대기 설계와 시험 기록

[상세 WBS](../docs/wbs.md) · [동작 설계 v0.3](../docs/behavior.md) · [실행 경계](../docs/software.md)

## 합의한 설계

기존 런처는 v0 장면을 한 번 로드하고 Episode Manager가 회차 ID만 바꿔 작업을 요청한다.
목표는 같은 ROS 2 Jazzy 런처의 MuJoCo 장면에서 매 회차 배치와 대기 상태를 복원하고, 새 영상에서 두 병목 목표를 확보한 뒤 S1로 전이하는 것이다.
이번 구현은 5-1~5-3까지다. 기존 임시 작업과 집계는 회귀 확인용으로 유지한다.

| 단계 | 책임과 완료 기준 |
|---|---|
| 5-1 | 실행 전 시드와 회차 ID로 독립적인 PCG64 난수열을 만들고 예정 배치를 모두 저장한다. 같은 시드로 단일 회차를 재현할 수 있어야 한다. |
| 5-2 | 환경 모듈이 물리 진행을 멈추고 v0 기반 키프레임으로 리셋한다. 고정 벨트 위에서 mocap 박스와 기존 병 세 개, 목표 칸을 같은 변위만큼 옮긴다. |
| 5-3 | 직전 회차 관측을 폐기하고 팔 6축 대기 자세, 그리퍼 0.15 rad 열림, 정지 상태와 유효한 유지 명령을 첫 스텝 전에 확인한다. 준비 실패는 S11과 원인을 기록하고 배치를 중지한다. |
| 5-4 | 고정 pickup_view와 packing_view의 표식을 제외한 새 RGB 및 관절 표본을 수집한다. 기존 보정과 estimate_pick, estimate_place를 재사용한다. |
| 5-5 | 환경 준비 후 자동 시작 시각 t_start를 한 번 기록한다. 초기 인식 시간도 포함한다. 두 목표가 같은 회차에서 유효해야 S1로 간다. |
| 5-6 | 런처에서 10회 연속 실행과 오래된 영상, 인식 제한시간 초과, 취소 및 실패 우선 전이를 확인한다. |

병 중심은 월드 X·Y 각각 기준 ±10 mm, 박스 중심은 각각 ±27.5 mm 안에서 균등 추출한다.
Z와 회전, 빈 칸의 상대 위치는 유지한다. 내부 단위는 m, rad, s다.
이 범위는 지지면 치수로 정한 후보 영역이다. [꼭짓점 시험](../docs/scene-model-notes.md)에서 기존 경로 16개 중 3개만 통과했다.
경로 실패를 이유로 다시 추출하지 않는다. 개발용 시드 42와 본시험 전에 확정할 좌표 10쌍은 구분한다.

환경만 예정 좌표를 사용하고 ExecuteTask Goal에는 회차 ID만 전달한다.
물리 1 ms, 제어기 250 Hz, 임시 FSM 20 ms를 유지한다. 육안 확인용 회차 간 간격은 벽시계 기준이며 사이클타임에서 제외한다.
실제 정지 확인과 실패 저장 후 재개는 WBS 15, 워치독과 금지 접촉 중단은 16에서 완성한다. 실물 구동은 제외한다.

후속 인식은 회차와 리셋 세대, 촬영 시각, 보정, 검출 유일성, 추정 수평 오차 2 mm 이내를 확인한다.
무효 입력은 대기를 유지하며 재관측하고 제한시간이 지나면 S11로 간다.
초기 인식 3초와 영상 지연 0.5초는 예비값이다. 실제 복귀 관측 전에는 임시 집계와 실측 시각을 혼합하지 않는다.

## 검증 계획

- 5-1에서 동일 시드·다른 시드·부분 재현·경계와 저장 좌표 재사용을 검사한다.
- 5-2에서 기준 장면과 변경 장면의 벨트, 박스, 병 4개, 빈 칸을 비교하고 A → B → A 복원을 검사한다.
- 5-3에서 명령과 속도 오염, 회차 간 관측 잔존, 준비 실패, 회차 사이 대기와 실제 런처 10회 동작을 검사한다.
- WBS 1~4의 단위·전이·ROS 2 통합시험을 다시 실행한다.

## 구현 결과

2026-12-29 KST · 5-1~5-3 완료 · 5-4~5-6 대기

### 5-1 배치 생성과 재생

[배치 생성기](../src/multi_ppp_application/multi_ppp_application/layout_generator.py)의 `prepare_scene()`이 실행 전에 전체 배치를 확정한다.
`generate_layout()`은 `SeedSequence([seed, episode_id])`에서 PCG64를 생성하고 투입 X·Y, 박스 X·Y 순서로 추출한다.
박스 중심과 빈 칸 중심의 차이는 v0 월드 좌표로 (+35, −35) mm다. 빈 칸을 별도로 추출하지 않는다.
Jazzy 시스템 Python에서는 MuJoCo Python 패키지 없이 MJCF의 지지면과 외벽 치수를 읽는다. [기존 장면 검사](../scripts/check_v0_scene.py)의 `pickup_and_placement_xy_bounds()` 결과와 좌표 변환 후 대조했다.

실행 로그의 `event=layouts_saved path=...`가 배치표 위치다. 같은 폴더에 다음 파일이 생성된다.

| 파일 | 내용 |
|---|---|
| `layouts.csv` | 회차 ID, 시드, 월드 XY 네 값(m). 재생 시 원본 좌표를 사용하고 새 시드는 비운다. |
| `run_config.json` | 생성 방식과 버전, 시드 또는 재생 경로, 첫 ID와 개수, NumPy·MuJoCo 버전, Git HEAD(조회 가능 시), 원본 및 실행 MJCF 해시 |
| `v0.xml` | 해당 배치의 실행용 장면. `_mycobot`은 설치 자산에 대한 링크다. |

시드가 같아도 시뮬레이터·제어 시점·영상 처리의 변화로 동적 결과는 달라질 수 있다. 과거의 배치 자체를 고정할 때는 CSV를 보관한다.
좌표가 범위를 벗어나거나 요청한 ID가 누락·중복된 파일은 실행 전에 거절한다.

### 5-2 실행 장면 리셋

[런처](../src/multi_ppp_bringup/launch/multi_ppp_launch.py)가 원본 [v0.xml](../scenes/v0.xml)을 보존한 채 복사본에서 벨트를 독립 고정 바디로 분리한다.
박스는 회차 중 물리 접촉에 밀리지 않는 mocap 바디로 구성한다. `standby`를 복제해 회차별 `episode_N` 키프레임에 병 4개의 qpos 및 박스의 mpos·mquat를 설정한다.
[환경 어댑터](../src/multi_ppp_application/multi_ppp_application/simulation_environment.py)의 `prepare()`가 컨트롤러 활성화를 확인하고 일시정지, 리셋, 검증, 한 스텝 진행, 재개 순으로 비동기 요청한다.
회차마다 시뮬레이터 프로세스를 재시작하지 않는다.

### 5-3 대기 확인과 실패 처리

[StandbyMonitor](../src/multi_ppp_bringup/src/standby_monitor.cpp)의 `on_reset()`이 실제 물리 상태를 읽는다.
직전 관측을 버리고 리셋 세대가 정확히 하나 증가했는지, 전체 관절·병 자세와 박스 자세가 해당 키프레임과 같은지, 초기 속도가 0인지 확인한다.
팔과 그리퍼의 목표가 관절 한계 안에 있는지, 열림 목표가 0.15 rad인지 확인한다.
`pre_step()`에서 첫 명령이 대기 목표와 다르면 이전 명령을 대기값으로 덮어쓰고 준비 실패를 반환한다.

[회차 노드](../src/multi_ppp_application/multi_ppp_application/episode_manager_node.py)는 준비를 마쳐야 작업을 요청한다. 초기화 실패나 준비 제한시간(기본 10초) 초과 시 `S0 → S11`과 원인을 기록하고 일시정지를 요청한다. 다음 회차와 임시 성공 저장은 차단한다.
정지 확인과 재개는 후속 작업이다. 여기서 초기화하는 관측은 대기 상태와 리셋 세대이며 RGB 수집은 5-4에서 연결한다.
`ros2 run multi_ppp_application episode_runner`를 배치 파일 없이 단독 실행하면 기존 Action 통신 시험만 수행한다.

## 실행 방법

로봇 모델을 생성한 [개발 컨테이너](../README.md#ros2-launcher-실행)의 저장소 루트에서 실행한다.

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths src
source install/setup.bash
export ROS_LOG_DIR="$PWD/logs/ros"
mkdir -p "$ROS_LOG_DIR"
ros2 launch multi_ppp_bringup multi_ppp_launch.py seed:=42 episode_count:=10 episode_interval_s:=3.0
```

투입 병이 받침 안에서 이동하고, 박스와 기존 병 세 개는 함께 움직인다. 로봇팔은 대기 자세를 유지한다.
회차가 끝난 후 다음 회차 초기화 전까지 `episode_interval_s`만큼 기다린다. 기본값은 0이며 마지막 회차 뒤에는 추가 대기가 없다.
`interval_complete`의 `waited_s`가 단조 시계로 측정한 실제 대기시간이다. 실행기 종료 후 뷰어와 작업 서버가 유지된다. 다음 명령을 실행하기 전에 Ctrl+C로 런처를 종료한다.

```bash
# 7회차만 재현
ros2 launch multi_ppp_bringup multi_ppp_launch.py seed:=42 start_episode_id:=7 episode_count:=1

# 저장한 개발용 10쌍을 헤드리스로 재생
ros2 launch multi_ppp_bringup multi_ppp_launch.py headless:=true \
  layouts_file:="$PWD/unofficial-docs/wbs-5-seed-42.csv" episode_count:=10

# WSLg D3D12에서 창을 닫을 때 오류가 나면 해당 실행만 소프트웨어 렌더링 사용
GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 \
  ros2 launch multi_ppp_bringup multi_ppp_launch.py seed:=42 \
  start_episode_id:=7 episode_count:=3 episode_interval_s:=3.0
```

## 검증 결과

| 시험 | 결과 |
|---|---|
| [5-1 단위·조건](../tests/test_layout_generator.py) | 같은 시드의 7회차 단독 재현과 CSV 재생 일치. 시드 43은 다른 배치 생성. 범위 초과·누락·중복·비유한 값 거절 |
| 5-2 Python MuJoCo 4.1.0 | 10개 키프레임 후 1회차 복원. 이전 제어 명령·속도·시각을 오염시킨 상태에서도 초기 좌표와 명령 복원. 각 1초 대기 후 관절 위치 오차 0.001 rad 이내, 속도 0.01 rad/s 미만 |
| [5-2·5-3 ROS 2 Jazzy 통합](../tests/test_episode_runner.py) | MuJoCo 3.12.0에서 [시드 42 배치 10쌍](wbs-5-seed-42.csv)과 리셋 세대 1~10 일치. 7~9회차 별도 CSV 재생 A → B → A 확인. 불일치 주입 시 S11 기록, 작업 요청 차단 |
| 5-3 명령 복원 | 별도 헤드리스 시험에서 첫 관절 1.52 rad, 그리퍼 0.14 rad 명령 후 7회차 재실행. 두 번째 리셋에서 1.50378043 rad, 0.15 rad 대기 명령 확인 |
| 뷰어 | 같은 MuJoCo 창에서 시드 42의 7~9회차 완료. 3초 설정에서 회차 간 3.012초와 3.008초 측정. WSLg D3D12에서 완료 후 SIGINT 종료 중 GLX 오류가 한 번 발생했다. llvmpipe 재시험에서는 제어 노드가 정상 종료했다. 종료 시 ROS 통계 발행 스레드의 오류 로그가 남을 수 있다. |
| 회귀시험 | Python 118건 통과, ROS 전용 9건은 Jazzy에서 별도 실행해 모두 통과. WBS 1~4 임시 집계 포함. 실제 파지·안착 실적은 산출하지 않았다. |

```bash
# 일반 Python 환경
MUJOCO_GL=egl .venv/bin/python -m pytest tests -q
# Jazzy 컨테이너에서 빌드와 source install/setup.bash 후
python3 -m pytest -q tests/test_episode_runner.py
```
