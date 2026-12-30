# WBS 5번 — S0 초기화·대기 설계와 시험 기록

[상세 WBS](../docs/wbs.md) · [동작 설계 v0.3](../docs/behavior.md) · [실행 경계](../docs/software.md)

## 합의한 설계

기존 런처는 v0 장면을 한 번 로드하고 Episode Manager가 회차 ID만 바꿔 작업을 요청한다.
목표는 같은 ROS 2 Jazzy 런처의 MuJoCo 장면에서 매 회차 배치와 대기 상태를 복원하고, 새 영상에서 두 병목 목표를 확보한 뒤 S1로 전이하는 것이다.
[5-1~5-3 핵심 파일 호출 관계](wbs-5-1-to-5-3-call-flow.md)에 이어 5-4~5-6에서 인식과 전이를 연결한다. 기존 임시 작업과 집계는 회귀 확인용으로 유지한다.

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

S0 인식은 회차와 리셋 세대, 촬영 시각, 보정, 검출 유일성, 추정 수평 오차 2 mm 이내를 확인한다.
무효 입력은 대기를 유지하며 재관측하고 제한시간이 지나면 S11로 간다.
초기 인식 제한은 3초다. 영상 지연은 처음 제안한 0.5초에서 정지 상태의 S0에 한해 예비값 1초로 조정했다가, 두 영상 처리가 1.1~1.5초까지 늦어져 배치가 중지된 사례를 확인하고 2초로 늘렸다. 실제 복귀 관측 전에는 임시 집계와 실측 시각을 혼합하지 않는다.

## 검증 계획

- 5-1에서 동일 시드·다른 시드·부분 재현·경계와 저장 좌표 재사용을 검사한다.
- 5-2에서 기준 장면과 변경 장면의 벨트, 박스, 병 4개, 빈 칸을 비교하고 A → B → A 복원을 검사한다.
- 5-3에서 명령과 속도 오염, 회차 간 관측 잔존, 준비 실패, 회차 사이 대기와 실제 런처 10회 동작을 검사한다.
- WBS 1~4의 단위·전이·ROS 2 통합시험을 다시 실행한다.

## 구현 결과

2026-12-29 KST · 5-1~5-3 완료

2026-12-30 KST · 5-4~5-6 완료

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

[회차 노드](../src/multi_ppp_application/multi_ppp_application/episode_manager_node.py)는 준비를 마쳐야 작업을 요청한다. 첫 렌더러 로딩에는 벽시계 30초를 별도로 허용한다. 이후 초기화 실패나 회차 준비 제한시간(기본 10초) 초과 시 `S0 → S11`과 원인을 기록하고 일시정지를 요청한다. 다음 회차와 임시 성공 저장은 차단한다.
정지 확인과 재개는 후속 작업이다. 여기서 초기화하는 관측은 대기 상태와 리셋 세대다.
`ros2 run multi_ppp_application episode_runner`를 배치 파일 없이 단독 실행하면 기존 Action 통신 시험만 수행한다.

### 5-4 동기 RGB와 관절 관측

`/simulation/capture_scene`은 [물리 플러그인](../src/multi_ppp_bringup/src/standby_monitor.cpp)이 한 스텝에 복사한 시각과 세대, 위치·속도, 박스의 mocap 자세를 반환한다. 카메라 토픽에는 리셋 세대가 없어 [가상 카메라](../src/multi_ppp_application/multi_ppp_application/perception.py)가 한 표본에서 두 고정 영상을 만든다. Python MuJoCo는 렌더링과 순기구학만 수행한다. 박스에 적용한 mocap 위치·회전도 촬영용 복사본에 반영한다.

- `pickup_view`와 `packing_view`는 각각 1280×720 RGB이며 검증용 site와 geom 그룹 5를 제외한다. 촬영용 그림자 맵은 1024로 설정했다.
- [검출기](../src/vision_targets.py)는 투입부에 함께 보이는 기존 병을 베이스 Y 부호로 구별한다. 박스에서는 충분히 긴 경계 중 예상 위치에 가장 가까운 선을 찾고 외벽 두께 5 mm와 일치하는지 확인한다. 회차별 예정 좌표와 물체 참값을 목표 추정에 쓰지 않는다.
- 관절 위치·속도는 촬영 당시와 응답 시점 모두 대기 명령 대비 0.001 rad, 0.01 rad/s 이내여야 한다. 그리퍼 열림 목표는 0.15 rad다.

### 5-5 자동 시작과 S0 전이

[회차 관리자](../src/multi_ppp_application/multi_ppp_application/episode_manager.py)는 준비를 확인한 직후의 시뮬레이션 시각을 회차별로 한 번만 기록한다. [작업 관리자](../src/multi_ppp_application/multi_ppp_application/task_manager.py)는 새 회차의 같은 세대에서 `t_start < captured_s ≤ now_s`이고 두 목표의 추정 수평 오차가 각각 2 mm 이내일 때만 S1로 간다. 좌표는 베이스 기준 m 단위의 병목 중심이다. 인식 중에는 대기 명령을 갱신한다.

```mermaid
sequenceDiagram
    participant E as Episode Manager
    participant M as MuJoCo
    participant T as Task Manager
    participant V as StandbyObserver
    M-->>E: 준비 확인과 첫 스텝 종료 시각
    E->>E: t_start 기록
    E->>T: ExecuteTask 회차 ID
    loop 유효 관측 또는 제한시간까지
        T->>V: ObserveStandby
        V->>M: 대기 명령 갱신과 CaptureScene
        M-->>V: 동일 시각의 상태와 리셋 세대
        V->>V: RGB 두 장과 관절 검사
        V-->>T: 준비 여부와 추정 결과
    end
    alt 오류 또는 인식 제한시간 도달
        T-->>E: S11 및 원인
        E->>M: 일시정지 요청
    else 두 목표 모두 유효
        T-->>E: S0에서 S1로 전이
    end
```

`event=auto_start`부터 `event=targets_ready`까지가 초기 인식에 걸린 시간이다. 인식 결과가 무효이면 `event=reobserve`를 남긴다. 시간 초과는 유효한 결과와 동시에 도착해도 우선한다. 취소 요청은 정상 전이를 차단한다. S9의 실제 복귀 시각을 얻기 전까지 S10의 4.5초는 임시 집계용이다.

### 5-6 통합시험 설정

기본값은 `recognition_timeout_s:=3.0 max_frame_age_s:=2.0 sim_speed_factor:=1.0`이다. WSL에서 두 영상을 처리하는 데 0.54초 이상 걸려 같은 배치가 반복 중지되기도 했다. 이 값은 S0 개발용이며 접근 중 손목 영상에 적용하지 않는다. 느린 환경에서는 `sim_speed_factor:=0.5`로 실행하면 물리·제어 주기와 시뮬레이션 시간 제한을 보존하면서 벽시계 기준의 처리 여유를 확보할 수 있다. 기존 ROS 카메라 토픽은 `publish_camera_topics:=true`로 함께 켤 수 있다.

## 실행 방법

로봇 모델을 생성한 [개발 컨테이너](../README.md#ros2-launcher-실행)의 저장소 루트에서 실행한다.

```bash
uv sync --locked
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

### 시드 42의 S0 실측

2026-12-29 KST에 기본 속도 헤드리스 런처에서 [개발용 배치표](wbs-5-seed-42.csv)를 사용했다. 10회 모두 회차별로 한 번씩 시작 시각을 기록하고 S1에 진입했다. 초기 인식 시간은 `now_s − t_start_s`, 영상 나이는 `now_s − captured_s`다. 시험 측에서만 배치표의 투입 병과 빈 칸에 해당하는 병목 중심을 계산해 추정 위치와의 거리를 구했다. 단위는 시간 s, 오차 mm다.

| 회차 | 초기 인식 시간 | 영상 나이 | 파지 위치 오차 | 배치 위치 오차 |
|---:|---:|---:|---:|---:|
| 1 | 0.404 | 0.380 | 0.050 | 0.025 |
| 2 | 0.442 | 0.420 | 0.276 | 0.050 |
| 3 | 0.484 | 0.460 | 0.193 | 0.181 |
| 4 | 0.401 | 0.380 | 0.171 | 0.057 |
| 5 | 0.361 | 0.339 | 0.201 | 0.116 |
| 6 | 0.522 | 0.499 | 0.116 | 0.091 |
| 7 | 0.361 | 0.340 | 0.160 | 0.174 |
| 8 | 0.362 | 0.340 | 0.154 | 0.185 |
| 9 | 0.361 | 0.340 | 0.156 | 0.114 |
| 10 | 0.521 | 0.499 | 0.163 | 0.042 |

이 실행에서 검출기가 산출한 최대 추정 오차는 파지 1.766 mm, 배치 1.105 mm였다. 표의 오차는 배치표와 직접 대조한 값이다. 실제 파지와 안착, 복귀까지의 사이클타임은 아직 측정하지 않았다.

WSL 부하가 높을 때 기본 속도에서 유효한 관측이 1.638초 늦게 도착해 S11로 중지한 사례도 있다. 아래 정상 경로 자동시험은 반속으로 실행한다. 시드와 시간 제한은 유지한다.

### 단계별 검증

| 시험 | 결과 |
|---|---|
| [5-1 단위·조건](../tests/test_layout_generator.py) | 같은 시드의 7회차 단독 재현과 CSV 재생 일치. 시드 43은 다른 배치 생성. 범위 초과·누락·중복·비유한 값 거절 |
| 5-2 Python MuJoCo 4.1.0 | 10개 키프레임 후 1회차 복원. 이전 제어 명령·속도·시각을 오염시킨 상태에서도 초기 좌표와 명령 복원. 각 1초 대기 후 관절 위치 오차 0.001 rad 이내, 속도 0.01 rad/s 미만 |
| [5-2·5-3 ROS 2 Jazzy 통합](../tests/test_episode_runner.py) | MuJoCo 3.12.0에서 [시드 42 배치 10쌍](wbs-5-seed-42.csv)과 리셋 세대 1~10 일치. 7~9회차 별도 CSV 재생 A → B → A 확인. 불일치 주입 시 S11 기록, 작업 요청 차단 |
| 5-3 명령 복원 | 별도 헤드리스 시험에서 첫 관절 1.52 rad, 그리퍼 0.14 rad 명령 후 7회차 재실행. 두 번째 리셋에서 1.50378043 rad, 0.15 rad 대기 명령 확인 |
| 뷰어 | 같은 MuJoCo 창에서 시드 42의 7~9회차 완료. 3초 설정에서 회차 간 3.012초와 3.008초 측정. WSLg D3D12에서 완료 후 SIGINT 종료 중 GLX 오류가 한 번 발생했다. llvmpipe 재시험에서는 제어 노드가 정상 종료했다. 종료 시 ROS 통계 발행 스레드의 오류 로그가 남을 수 있다. |
| [5-4 RGB 동기화](../tests/test_vision_targets.py) | 이전 회차의 목표, 촬영과 다른 시각의 관절 표본, 대기 속도를 초과하는 관측을 차단했다. |
| [5-5 상태 전이](../tests/test_task_manager.py) | 무효 관측 뒤 재관측, 두 목표 오차 한도, 제한시간 경계, 취소 우선, 리셋 세대 변경을 검증했다. |
| [5-6 ROS 2 통합](../tests/test_episode_runner.py) | 같은 서버에서 10회씩 두 배치를 실행했다. 경계 배치 A → B → A의 좌표를 확인했다. 영상 유효시간 1 ms, 인식 제한 1.2초에서는 S11로 중단하고 다음 회차와 임시 성공 기록을 차단했다. |
| 카메라와 서비스 지연 | 12초의 최초 카메라 로딩 뒤에도 회차 준비에 10초를 부여한다. 관측 서비스가 응답하지 않아도 시뮬레이션 시계로 인식 제한을 검사한다. |
| 회귀시험 | 2026-12-30 KST에 일반 Python 시험 135건 통과. 해당 환경에서 건너뛴 ROS 전용 12건은 Jazzy 컨테이너에서 별도로 모두 통과했다. |

```bash
# 일반 Python 환경
MUJOCO_GL=egl .venv/bin/python -m pytest tests -q
# Jazzy 컨테이너에서 빌드와 source install/setup.bash 후
python3 -m pytest -q tests/test_episode_runner.py
```
