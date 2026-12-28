# WBS 1번 — 모듈 초기화 및 회차 실행 골격 구현 계획

[WBS 1번](../docs/wbs.md#상세-wbs)의 완료 기준은 `multi_ppp_launch.py` 한 번으로 로봇팔과 고정된 MuJoCo v0 장면을 표시하고, Episode Manager가 임시 회차 10회의 시작·상태 전이·종료를 기록한 뒤 실행을 마치는 것이다. 아래 4개 단계는 모두 WBS 1번에 속한다.

**단계 1·2·2.5·3 완료**. 단일 런처가 MuJoCo ros2_control, 작업 서버와 회차 실행기를 함께 시작한다. GUI viewer에는 standby 자세의 로봇팔과 고정 v0 장면이 표시되고, 회차 실행기가 임시 10회를 마친 뒤에도 viewer와 작업 서버는 유지된다.

## 단계 1. 런처에서 임시 회차 1회 실행

- [x] [단계 1 구현](https://github.com/dongseoki/multi-product-pick-and-place/commit/56e4855)에서 `episode_runner.main()`은 공통 로깅을 설정하고 `EpisodeManager.run()`을 한 번 호출했다. [setup.py](../src/multi_ppp_application/setup.py)의 기존 실행 파일 등록을 사용했다.
- [x] [런처](../src/multi_ppp_bringup/launch/multi_ppp_launch.py)에서 설치된 `episode_runner`를 별도 프로세스로 시작한다. 실행 의존성은 [package.xml](../src/multi_ppp_bringup/package.xml)에 선언한다.
- [x] 2026-12-28에 프로젝트 Docker 이미지 `multi-ppp:jazzy`에서 `ros2 run`과 `ros2 launch`를 검증했다. 각각 `episode=1 start`와 `episode=1 end`를 순서대로 한 번씩 출력하고 정상 종료했다. 당시 통합 테스트 2건도 통과했다.

## 단계 2. 임시 상태 전이와 10회 실행

- [x] [Task Manager](../src/multi_ppp_application/multi_ppp_application/task_manager.py)는 호출마다 S0에서 시작한다. [동작 설계](../docs/behavior.md#전이표)의 정상 전이 조건을 임시 성공으로 처리하고 회차 ID와 이전·다음 상태를 기록한다. S10에 진입하면 반환한다.
- [x] 단계 2 당시에는 `run_all(episode_count=10)`에서 작업 관리자를 직접 호출했다. 단계 2.5에서 이 호출을 Action으로 전환했다.
- [x] 2026-12-28에 [단일 회차 전이](../tests/test_task_manager.py)와 [회차별 호출 순서](../tests/test_episode_manager.py)를 검증했다. Docker 이미지 `multi-ppp:jazzy`에서 [ROS 2 통합 테스트](../tests/test_episode_runner.py) 2건이 통과했다. `ros2 run`과 `ros2 launch` 각각에서 시작 10건, 전이 100건, 종료 10건의 순서가 일치했고 11회차 없이 정상 종료했다. [런처 실행 로그 120건](wbs-1-stage-2-episodes.txt)

[목표 아키텍처](../docs/software.md#아키텍처)에 따라 Task Manager는 한 회차의 상태 전이를 담당한다. 실제 환경 초기화와 로봇 제어는 아직 연결하지 않았다. S10 결과 저장, S12 다음 배치 결정, S13 본시험 판정은 각각 WBS 2~4번에서 구현한다.

## 단계 2.5. ROS 2 노드 분리와 Action 통신

**2026-12-28 완료** · [실행 경계](../docs/software.md#단계-25-실행-경계) · [ADR 0003](../adr/0003-ros2-node-boundaries.md)

- [x] [ExecuteTask.action](../src/multi_ppp_interfaces/action/ExecuteTask.action)을 별도 패키지로 빌드했다. 회차 ID로 작업을 요청하고 이전·현재 상태와 종료 결과를 수신한다.
- [x] 두 Manager를 순수 Python으로 유지했다. [회차 노드](../src/multi_ppp_application/multi_ppp_application/episode_manager_node.py)는 작업을 하나씩 요청하고 [작업 노드](../src/multi_ppp_application/multi_ppp_application/task_manager_node.py)는 타이머마다 FSM을 최대 한 단계 진행한다.
- [x] Docker `multi-ppp:jazzy`에서 [회차 정책](../tests/test_episode_manager.py)과 [작업 FSM](../tests/test_task_manager.py) 단위시험 4건, [ROS 2 통합시험](../tests/test_episode_runner.py) 5건이 통과했다. 10회의 시작 10건·전이 100건·종료 10건을 순서대로 확인하고 같은 서버로 두 번째 10회도 검증했다.
- [x] 작업 중 추가 요청 거절, 취소와 재사용, 서버 미기동, 실행 중 서버 종료, 클라이언트 제한시간 초과 후 취소 확정을 확인했다. 회차 실행기 종료 후 서버가 대기하며 런처 종료 시 서버도 종료한다.

### 재검증 방법

저장소 루트에서 ROS 2 Jazzy의 시스템 Python으로 실행한다.

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths src
source install/setup.bash
python3 -m pytest -q tests/test_task_manager.py tests/test_episode_manager.py tests/test_episode_runner.py
PPP_LOG_FILE=logs/episodes.log ros2 launch multi_ppp_bringup multi_ppp_launch.py
```

첫 10회가 끝나면 별도 터미널에서 같은 설치 환경을 불러오고 `ros2 run multi_ppp_application episode_runner`로 다시 요청할 수 있다. 첫 터미널에서 Ctrl+C로 서버를 종료한다. 런처 없이 개별 실행할 때는 `ros2 run multi_ppp_application task_runner`를 먼저 시작한다.

회차 노드의 기본값은 `episode_count=10`, `timeout_s=10.0`이며 서버 준비·Goal 응답·작업 결과·취소 확인에 각각 제한시간을 적용한다. 작업 노드의 임시 전이 주기는 `step_period_s=0.02`초다. 이 값은 통신 시험용이며 실제 동작 제한시간과 물리 정지 확인은 후속 구현 범위다.

## 단계 3. MuJoCo v0 장면을 같은 런처에 연결

- [x] `mujoco_ros2_control` 0.1.5 Jazzy 데모 구성을 참고해 bringup에 `scenes/v0.xml`, `robot_state_publisher`, ros2_control과 7축 위치 컨트롤러 설정을 연결했다. `standby` 키프레임을 초기 상태로 적용한다. CMake가 v0 XML과 생성된 `_mycobot/robot.xml` 및 메시를 패키지 share 경로에 설치한다.
- [x] headless 통합시험에서 v0 MJCF 로드, 컨트롤러 활성화, `/joint_states`의 7개 관절과 회차 로그를 확인했다. `tests/test_task_manager.py`, `tests/test_episode_manager.py`, `tests/test_episode_runner.py` 10건 통과.
- [x] GUI 기본 실행 `ros2 launch multi_ppp_bringup multi_ppp_launch.py`에서 `bottle-neck-pick-and-place-v0` viewer를 확인했다. 같은 실행에서 기본 10회가 완료된 뒤에도 MuJoCo와 작업 노드가 유지됐다.

[MuJoCo 연동 설정](../src/multi_ppp_bringup/config/controllers.yaml) · [런처](../src/multi_ppp_bringup/launch/multi_ppp_launch.py)

[v0 장면 준비 절차](../README.md#quick-start) · [MuJoCo 연동 구조](../docs/software.md#모듈과-책임-설명)

## WBS 1번 완료 체크

- [x] 런처 한 번으로 MuJoCo 뷰어에 로봇팔과 고정 v0 장면이 표시된다.
- [x] 같은 실행에서 회차 ID 1~10의 시작·상태 전이·종료 로그가 순서대로 기록된다.
- [x] 10회차 종료 후 `episode_runner`가 정상 종료한다. 단계 3에서는 뷰어가 계속 유지되는지도 확인한다.
