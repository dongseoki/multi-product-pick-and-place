# WBS 1번 — 모듈 초기화 및 회차 실행 골격 구현 계획

[WBS 1번](../docs/wbs.md#상세-wbs)의 완료 기준은 `multi_ppp_launch.py` 한 번으로 로봇팔과 고정된 MuJoCo v0 장면을 표시하고, Episode Manager가 임시 회차 10회의 시작·상태 전이·종료를 기록한 뒤 실행을 마치는 것이다. 아래 3개 단계는 모두 WBS 1번에 속한다.

**단계 1·2 완료 · 다음 작업은 단계 3**. 런처 한 번으로 임시 회차 10회를 실행하고 종료한다. 다음에는 같은 런처에서 MuJoCo v0 장면과 회차 로그를 함께 확인한다.

## 단계 1. 런처에서 임시 회차 1회 실행

- [x] [단계 1 구현](https://github.com/dongseoki/multi-product-pick-and-place/commit/56e4855)에서 `episode_runner.main()`은 공통 로깅을 설정하고 `EpisodeManager.run()`을 한 번 호출했다. [setup.py](../src/multi_ppp_application/setup.py)의 기존 실행 파일 등록을 사용했다.
- [x] [런처](../src/multi_ppp_bringup/launch/multi_ppp_launch.py)에서 설치된 `episode_runner`를 별도 프로세스로 시작한다. 실행 의존성은 [package.xml](../src/multi_ppp_bringup/package.xml)에 선언한다.
- [x] 2026-12-28에 프로젝트 Docker 이미지 `multi-ppp:jazzy`에서 `ros2 run`과 `ros2 launch`를 검증했다. 각각 `episode=1 start`와 `episode=1 end`를 순서대로 한 번씩 출력하고 정상 종료했다. 당시 통합 테스트 2건도 통과했다.

## 단계 2. 임시 상태 전이와 10회 실행

- [x] [Task Manager](../src/multi_ppp_application/multi_ppp_application/task_manager.py)는 호출마다 S0에서 시작한다. [동작 설계](../docs/behavior.md#전이표)의 정상 전이 조건을 임시 성공으로 처리하고 회차 ID와 이전·다음 상태를 기록한다. S10에 진입하면 반환한다.
- [x] [Episode Runner](../src/multi_ppp_application/multi_ppp_application/episode_runner.py)가 Task Manager를 생성해 [Episode Manager](../src/multi_ppp_application/multi_ppp_application/episode_manager.py)에 전달한다. `run_all(episode_count=10)`은 ID 1~10을 부여하고 `run(episode_id)`은 시작 기록 → 작업 1회 호출 → 종료 기록을 담당한다.
- [x] 2026-12-28에 [단일 회차 전이](../tests/test_task_manager.py)와 [회차별 호출 순서](../tests/test_episode_manager.py)를 검증했다. Docker 이미지 `multi-ppp:jazzy`에서 [ROS 2 통합 테스트](../tests/test_episode_runner.py) 2건이 통과했다. `ros2 run`과 `ros2 launch` 각각에서 시작 10건, 전이 100건, 종료 10건의 순서가 일치했고 11회차 없이 정상 종료했다. [런처 실행 로그 120건](wbs-1-stage-2-episodes.txt)

[목표 아키텍처](../docs/software.md#아키텍처)에 따라 Task Manager는 한 회차의 상태 전이를 담당한다. 실제 환경 초기화와 로봇 제어는 아직 연결하지 않았다. S10 결과 저장, S12 다음 배치 결정, S13 본시험 판정은 각각 WBS 2~4번에서 구현한다.

### 단계 2 재검증

저장소 루트에서 ROS 2 Jazzy의 시스템 Python으로 실행한다. 단계 1에서 사용한 두 명령은 현재 각각 임시 회차 10회를 실행한다.

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths src
source install/setup.bash
ros2 run multi_ppp_application episode_runner
PPP_LOG_FILE=logs/episodes.log ros2 launch multi_ppp_bringup multi_ppp_launch.py
python3 -m pytest -q tests/test_task_manager.py tests/test_episode_manager.py tests/test_episode_runner.py
```

## 단계 3. MuJoCo v0 장면을 같은 런처에 연결

- 정상 실행을 확인한 `mujoco_ros2_control` 데모의 실행 구성을 참고해, bringup에서 프로젝트의 `scenes/v0.xml`과 ROS 2 제어 설정을 사용하도록 연결한다. 장면이 참조하는 `_mycobot/robot.xml`과 메시 준비 절차는 README를 따른다.
- 먼저 MuJoCo 실행 경로에서 v0 장면이 뜨는지 확인한다. 이어서 `ros2 launch multi_ppp_bringup multi_ppp_launch.py` 한 번으로 뷰어에 로봇팔과 고정 v0 배치가 보이고, 같은 실행의 터미널에 임시 10회 로그가 남는지 확인한다.
- 회차 실행과 뷰어 종료 시점을 구분한다. `episode_runner`는 10회 후 종료하며, 뷰어는 장면을 확인할 수 있도록 유지하고 사용자가 런처를 종료하는 구성을 제안한다.

[v0 장면 준비 절차](../README.md#quick-start) · [MuJoCo 연동 구조](../docs/software.md#모듈과-책임-설명)

## WBS 1번 완료 체크

- [ ] 런처 한 번으로 MuJoCo 뷰어에 로봇팔과 고정 v0 장면이 표시된다.
- [ ] 같은 실행에서 회차 ID 1~10의 시작·상태 전이·종료 로그가 순서대로 기록된다.
- [x] 10회차 종료 후 `episode_runner`가 정상 종료한다. 단계 3에서는 뷰어가 계속 유지되는지도 확인한다.
