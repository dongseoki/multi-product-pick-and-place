# 다품종 Pick and Place
## git 링크
https://github.com/dongseoki/multi-product-pick-and-place

## Quick Start

### Ubuntu 24.04 호스트에서 직접 실행

[uv](https://docs.astral.sh/uv/)가 설치되어 있고 GUI 창을 열 수 있는 환경에서 아래 명령을 순서대로 실행한다.

```bash
git clone https://github.com/dongseoki/multi-product-pick-and-place.git
cd multi-product-pick-and-place
uv sync --locked
uv run --locked --with trimesh==5.2.2 --with pycollada==0.9.3 \
  python scripts/prepare_v0_robot.py
uv run --locked python scripts/check_v0_scene.py --viewer
```

- [`prepare_v0_robot.py`](scripts/prepare_v0_robot.py)는 같은 버전의 제조사 로봇팔·그리퍼 모델에서 MuJoCo용 `robot.xml`, ROS 2용 `mycobot.urdf`와 공용 메시 파일을 생성한다. 생성 위치는 `scenes/_mycobot/`이며 Git에 포함되지 않는다. 새로 클론했거나 기존 폴더에 `mycobot.urdf`가 없다면 위의 모델 준비 명령을 한 번 실행한 뒤 `colcon build`를 진행한다.
  - [`v0.urdf.xacro`](src/multi_ppp_bringup/config/v0.urdf.xacro)는 생성된 URDF를 불러와 프로젝트의 `base` 좌표계와 `ros2_control` 설정을 연결한다. 프로젝트 전용 링크는 재생성 시 덮어쓰는 URDF 대신 이 Xacro에 추가한다.
  - 원본 urdf 경로: https://github.com/elephantrobotics/mycobot_ros2/blob/25bec49559ba119395f4d335d3da230bdad494d8/mycobot_description/urdf/mycobot_280_m5/mycobot_280_m5_adaptive_gripper.urdf
    - 25bec49라는 커밋기준 고정 URDF 파일 이용한다.
- [`check_v0_scene.py`](scripts/check_v0_scene.py)는 장면을 불러와 병 4개의 배치, 목표 칸이 비어 있는지, 대기 1초 동안 병이 안정적으로 놓여 있는지를 검사한다. 검사를 통과하면 `--viewer` 옵션으로 대기 자세의 MuJoCo 뷰어를 연다. 터미널에서 검사 결과만 보려면 `--viewer`를 빼고 실행한다.

예상 출력과 스크린샷 저장 방법은 [장면 v0 실행과 확인](docs/scene.md#장면-v0-실행과-확인)을 참고한다.

### Python 실행 로그

독립 실행 스크립트는 [공통 설정](scripts/logging_config.py)을 사용한다. 기본 로그 레벨은 `INFO`이고 진단 로그는 표준 오류(stderr), 검사 결과와 수치는 표준 출력(stdout)으로 보낸다.

```bash
# 장면 로드 정보와 물리 스텝을 터미널과 파일에서 확인한다.
PPP_LOG_LEVEL=DEBUG PPP_LOG_FILE=logs/scene.log uv run --locked python scripts/check_v0_scene.py

# 카메라와 검출 모듈의 로그를 pytest에서 실시간으로 확인한다.
uv run --locked python -m pytest -q tests/test_vision_targets.py -o log_cli=true --log-cli-level=DEBUG
```

`PPP_LOG_LEVEL`은 `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL` 중에서 선택한다. `PPP_LOG_FILE`을 지정하면 파일당 10 MiB, 백업 5개까지 저장한다. 여러 프로세스를 동시에 실행할 때는 서로 다른 파일을 지정한다.

저장소 루트에서 새 Python 실행 코드를 작성할 때는 진입점에서 `from scripts.logging_config import setup_logging`으로 가져와 `setup_logging()`을 한 번 호출한다. 모듈은 `logging.getLogger(__name__)`을 사용하며 pytest 등에서 이미 설정한 핸들러를 유지한다.

| 레벨 | 확인할 내용 |
| --- | --- |
| `DEBUG` | 영상 거부 사유, 카메라 보정값, 검출 개수·좌표·오차 |
| `INFO` | 회차 시작·종료, 카메라별 첫 영상, 관측한 상태 전이, 최초 벽 접촉, 해제·안착, 시험 판정 |
| `WARNING` | 바닥 지지 시간 초과, 지지 상실이나 경계 이탈에 따른 안착 실패 |
| `ERROR` | 중단 스텝에서 동시에 관측한 금지 사건 코드와 낙하량, 후보 경로 검사 실패 |

회차를 추적하려면 `EpisodeManager.start_episode()`에서 발급한 ID를 기준으로 `TaskManager.start`, `Camera`, 영상 추정 함수와 `ReleaseMonitor`에 같은 `episode_id`를 전달한다. 로그 앞의 시각은 시스템 시각이며 `sim_time_s`는 시뮬레이션 시각이다. `state_transition`의 `observed_s`는 직전 상태를 처음 관측한 때부터 다음 상태를 관측할 때까지의 시간이다.

### ros2 launcher 실행

런처가 [MuJoCo v0 장면](scenes/v0.xml), 7축 위치 컨트롤러, 작업 서버와 회차 실행기를 함께 시작한다. 장면과 RGB 검출기를 설치하려면 같은 개발 컨테이너의 저장소 루트에서 `uv sync --locked`와 Quick Start의 `prepare_v0_robot.py`를 실행한 뒤 빌드한다. 기본 회차 실행기는 임시 작업 10회를 마치지만 MuJoCo와 작업 서버는 계속 실행되므로 런처를 종료하려면 Ctrl+C를 누른다. GUI 없는 환경에서는 `headless:=true`를 지정한다. `PPP_LOG_FILE`은 프로젝트 회차 로그를, `ROS_LOG_DIR`은 ROS 2 노드 로그를 저장한다. [MuJoCo 런처 검증](unofficial-docs/wbs-1-implementation-stages.md#단계-3-mujoco-v0-장면을-같은-런처에-연결)

```sh
source /opt/ros/jazzy/setup.bash
colcon build --base-paths src
source install/setup.bash
mkdir -p logs/ros
PPP_LOG_LEVEL=INFO PPP_LOG_FILE=logs/episodes.log ROS_LOG_DIR=logs/ros \
  ros2 launch multi_ppp_bringup multi_ppp_launch.py
# GUI 없는 환경에서는 다음 명령을 사용한다.
PPP_LOG_LEVEL=INFO PPP_LOG_FILE=logs/episodes.log ROS_LOG_DIR=logs/ros \
  ros2 launch multi_ppp_bringup multi_ppp_launch.py headless:=true
```

### S0 배치 전환 육안 확인

위 빌드와 환경 설정 후 실행한다. 시드 42로 생성한 10개 배치를 차례로 적용한다. 앞 회차가 끝나고 다음 회차를 시작하기까지 3초를 기다린다. 기본 대기는 0초다.

```sh
ROS_LOG_DIR="$PWD/logs/ros" ros2 launch multi_ppp_bringup multi_ppp_launch.py \
  seed:=42 episode_count:=10 episode_interval_s:=3.0
```

투입 병과 박스 안의 기존 병 3개가 회차별로 바뀌고 벨트와 로봇팔은 제자리에 유지된다. `event=standby_ready`가 각 회차의 준비 확인 기록이다. 7회차만 보려면 `start_episode_id:=7 episode_count:=1`을 사용한다. `event=auto_start`부터 시뮬레이션 시간을 재며, `event=targets_ready`에 두 RGB 병목 목표와 오차가 기록돼야 S1로 진입한다. S1 이후의 이동과 안착 판정은 임시 동작이다.

S0 예비 설정은 `recognition_timeout_s:=3.0 max_frame_age_s:=2.0`이다. 렌더링이 느리면 `sim_speed_factor:=0.5`로 실행할 수 있다. 시뮬레이션 시간으로 판정하며 회차 간 대기는 벽시계 기준이다. S0가 사용하는 동기 촬영과 별도로 기존 5 Hz 카메라 토픽도 필요하면 `publish_camera_topics:=true`를 지정한다. 기본값은 중복 렌더링을 피하기 위해 `false`다. [저장 좌표 재생과 WSLg 뷰어 종료 오류 대응](unofficial-docs/wbs-5-plan.md#실행-방법)

### Docker 개발 환경에서 실행

Ubuntu 24.04 또는 WSL2 Ubuntu 24.04에서 [Docker Quick Start](docs/docker.md)에 따라 이미지를 빌드하고 컨테이너를 실행한다. VS Code의 Dev Containers로 접속해 MuJoCo Viewer와 ROS 2 Jazzy를 실행할 수 있다. WSL2에서는 Docker Desktop 연동을 사용한다.

### 에이전트와 Obsidian 연동

에이전트에서 프로젝트의 외부 참고 자료를 읽으려면 실행 환경에 `OBSIDIAN_VAULT_PATH`를 설정한다. 값은 해당 환경에서 접근할 수 있는 Vault 루트의 절대 경로다. [외부 참고 자료 목록](AGENTS.md#외부-참고-자료)의 문서와 기본 발표 템플릿은 이 경로를 기준으로 찾는다.

Bash를 사용하는 WSL, Linux, macOS에서는 에이전트를 실행할 터미널에서 아래 명령을 실행한다. 경로를 각 컴퓨터의 실제 Vault 경로로 바꾼다.

```bash
# 아래는 WSL에서 Windows의 OneDrive Vault를 사용하는 예시다.
export OBSIDIAN_VAULT_PATH="/mnt/c/Users/user/OneDrive/Documents/Obsidian Vault"

if [[ ${OBSIDIAN_VAULT_PATH:-} = /* && -d "$OBSIDIAN_VAULT_PATH" ]]; then
  printf 'Vault 경로 확인: %s\n' "$OBSIDIAN_VAULT_PATH"
else
  printf '접근 가능한 Vault의 절대 경로를 설정하세요.\n' >&2
fi
```

경로 확인 메시지가 나오면 같은 터미널의 저장소 루트에서 에이전트를 실행한다. 예를 들어 Codex CLI는 `codex`로 시작한다. Bash에서 매번 설정하려면 `export` 줄을 `~/.bashrc`에 추가한다. 앱이나 IDE로 실행하는 경우에는 해당 에이전트 실행 환경에 변수를 설정한 뒤 세션을 새로 시작한다.

대화 내용을 Vault에 저장하는 기능까지 사용하려면 에이전트에 `obsidian-save` 스킬도 설치한다.

### 그림으로 이해하기

이 저장소에서 Codex를 열고 `$explain-with-diagrams` 뒤에 **파일과 함수명** 또는 **궁금한 주제**를 적는다. [그림으로 이해하기 스킬](.agents/skills/explain-with-diagrams/SKILL.md)은 기본적으로 고등학생이 따라갈 수 있게 한국어로 설명한다.

```text
$explain-with-diagrams @src/calibration.py View.project에서 왜 깊이로 나누는지 설명해 줘.
$explain-with-diagrams @src/release_check.py 개방 명령과 실제 해제 시점의 차이를 시간축에 그려 줘.
$explain-with-diagrams 10회 중 9회 안착해도 불합격하는 경우를 합격 사례와 비교해 줘.
```

결과는 [unofficial-docs/](unofficial-docs/)의 Markdown 문서와 [images/](unofficial-docs/images/)의 SVG 그림으로 저장된다. 문서 미리보기에서 그림을 볼 수 있다. 기존 문서를 보완하려면 해당 문서와 원하는 변경점을 지정한다.

```text
$explain-with-diagrams @unofficial-docs/on_plane.md 카메라가 기울어진 경우를 보여 주는 그림을 추가해 줘.
```

### 실행 흐름 시각화

이 저장소에서 Codex를 열고 `$visualize-runtime` 뒤에 **따라갈 실행 경로와 원하는 작업**을 적는다. [실행 흐름 시각화 스킬](.agents/skills/visualize-runtime/SKILL.md)은 기본적으로 `multi_ppp_launch.py`에서 출발해 [소프트웨어 구조](docs/software.md)와 [동작 설계](docs/behavior.md)를 현재 코드의 노드·함수·전이 조건과 대조한다. 인터랙티브 다이어그램 제작에는 Codex 환경의 `archify` 스킬을 사용한다.

아래 예시 중 한 줄을 골라 요청한다.

```text
$visualize-runtime 현재 코드 기준으로 개발자 온보딩 가이드 전체를 만들어 줘.
$visualize-runtime Launch부터 회차 종료까지 분석하고 구성안만 보여 줘. 검토 후 제작할게.
$visualize-runtime @src/multi_ppp_application/multi_ppp_application/task_manager_node.py 작업 취소 요청부터 결과 확정까지 시퀀스로 그려 줘.
$visualize-runtime @docs/behavior.md S10~S13 변경을 반영해서 관련 그림과 설계-구현 대응표를 갱신해 줘.
```

전체 가이드는 [unofficial-docs/visualizations/](unofficial-docs/visualizations/)에 저장한다. [index.html](unofficial-docs/visualizations/index.html)을 내려받은 저장소에서 브라우저로 열면 된다. WSL에서는 저장소 루트에서 아래 명령으로 Windows 탐색기를 열고 `index.html`을 더블클릭한다.

```bash
explorer.exe unofficial-docs/visualizations
```

그림을 공유할 때는 상대 링크가 유지되도록 폴더 전체를 복사한다. 동명의 JSON은 그림 원본이고, `traceability.md`에는 동작별 구현 위치와 설계 차이, 폴더 안의 `README.md`에는 갱신 방법을 기록한다.

### 코드 주석 작성

이 저장소에서 `$explain-code-comments` 뒤에 **Python 파일과 함수·클래스 이름** 또는 주석을 다듬을 범위를 적는다. [코드 주석 작성 스킬](.agents/skills/explain-code-comments/SKILL.md)은 `src/rgb_camera.py`처럼 입력과 반환값의 단위·조건, 동작 이유, 실제 값이 들어간 호출 예시를 확인해 한국어 docstring과 주석을 작성한다.

```text
$explain-code-comments @src/rgb_camera.py robot_joint_ids의 Args, Returns, Raises와 상세 설명 형식으로 보완해 줘.
$explain-code-comments @src/calibration.py View.project에 입력 단위, 반환 좌표 예시, 투영식을 설명하는 docstring을 추가해 줘.
$explain-code-comments @src/release_check.py 상태 전이와 경계 조건을 숫자 예시를 넣어 설명해 줘.
```

완성 예시로 [병 밑면의 네 끝 구하기](unofficial-docs/bottom_bounds.md)와 [사진 속 한 점을 로봇 좌표로 바꾸기](unofficial-docs/on_plane.md)를 볼 수 있다.

## 폴더 구조

- [`docs/`](docs/) — 강의 산출물, 작업 체크리스트, 실험 기록, 발표 자료
- [`unofficial-docs/`](unofficial-docs/README.md) — 개인 작업 문서 모음(WBS 작업 기록, 개념 설명, 시각화 자료)
- [`adr/`](adr/) — 시뮬레이션 우선 개발 등 설계 결정 기록
- [`scenes/`](scenes/) — MuJoCo 장면 정의(MJCF)
- [`scripts/`](scripts/) — 로봇 모델 준비와 장면·파지 검증 스크립트
- [`src/`](src/) — 회차 성공 여부를 판정하는 로직
- [`tests/`](tests/) — 회차 판정 로직을 검증하는 pytest 테스트

## 강의 공식 산출물

1~9일차 강의 PDF에서 지정한 제출 파일과 저장소 경로를 정리했다. 산출물의 작성 상태와 버전은 [산출물 목록](docs/register.md)에서 확인할 수 있다.

| 강의 PDF | 산출물 | PDF에서 요구한 파일명 | 저장소 바로가기 |
| --- | --- | --- | --- |
| 팀프로젝트 1일차 팀 차터와 저장소.pdf | D02 팀 차터 | `docs/charter.md` | [`docs/charter_v2.md`](docs/charter_v2.md) |
| 팀프로젝트 1일차 팀 차터와 저장소.pdf | 1주차 산출물 목록 | `docs/register.md` | [`docs/register.md`](docs/register.md) |
| 팀프로젝트 2일차 문제 정의.pdf | D01 v2 문제 정의서 | `docs/problem.md` | [`docs/problem.md`](docs/problem.md) |
| 팀프로젝트 3일차 요구사항 명세.pdf | D03 요구사항 명세 | `docs/requirements.md` | [`docs/requirements.md`](docs/requirements.md) |
| 팀프로젝트 3일차 요구사항 명세.pdf | 회차 판정 테스트 | `tests/test_judge.py` | [`tests/test_judge.py`](tests/test_judge.py) |
| 팀프로젝트 3일차 요구사항 명세.pdf | 회차 판정 함수 | `src/judge.py` | [`src/judge.py`](src/judge.py) |
| 팀프로젝트 4일차 장면과 시스템 구조.pdf | D06 시스템 구조 | `docs/architecture.md` | [`docs/architecture.md`](docs/architecture.md) |
| 팀프로젝트 4일차 장면과 시스템 구조.pdf | D07 장면 구성표 | `docs/scene.md` | [`docs/scene.md`](docs/scene.md) |
| 팀프로젝트 4일차 장면과 시스템 구조.pdf | D08 안전 개념 | `docs/architecture.md` 내 안전 개념 | [D08 안전 개념](docs/architecture.md#d08-안전-개념) |
| 팀프로젝트 4일차 장면과 시스템 구조.pdf | MuJoCo 장면 v0 및 스크린샷 | `scenes/*.xml`, 스크린샷 파일명 미지정 | [`scenes/v0.xml`](scenes/v0.xml) · [스크린샷](docs/scene-v0.png) · [실행 방법과 확인 결과](docs/scene.md#장면-v0-실행과-확인) |
| 팀프로젝트 5일차 기능 분해와 개념 설계.pdf | 기능 분해서 | `docs/functions.md` |  [`docs/functions.md`](docs/functions.md) |
| 팀프로젝트 5일차 기능 분해와 개념 설계.pdf | 개념 설계서 | `docs/concept.md` | [`docs/concept.md`](docs/concept.md) |
| 팀프로젝트 5일차 기능 분해와 개념 설계.pdf | 개발 환경 명세 | `docs/env.md` | [`docs/env.md`](docs/env.md) |
| 팀프로젝트 5일차 기능 분해와 개념 설계.pdf | 산출물 목록 갱신 | `docs/register.md` | [`docs/register.md`](docs/register.md) |
| 팀프로젝트 6일차 기구설계.pdf | 기구 설계서 | `docs/mechanism.md` | [`docs/mechanism.md`](docs/mechanism.md) |
| 팀프로젝트 6일차 기구설계.pdf | MuJoCo 모델 파일 | `models/*.xml` (로봇 A 예시 `models/arm_A_v1.xml`, `models/arm_A_v2.xml`) | 프로젝트 로봇 모델 `scenes/_mycobot/robot.xml` ([Quick Start](#quick-start)에서 생성) · 실행 장면 [`scenes/v0.xml`](scenes/v0.xml) |
| 팀프로젝트 6일차 기구설계.pdf | 도달 여부 확인 그림 | PNG 형식, 파일명 미지정 | [평면 확인 그림](docs/scene-v0-top-goal-ranges.png) · [측면 확인 그림](docs/scene-v0-side-goal-heights.png) |
| 팀프로젝트 6일차 기구설계.pdf | D07 장면 구성표 갱신 | `docs/scene.md` | [v0 기준 배치](docs/scene.md#v0-기준-배치) |
| 팀프로젝트 6일차 기구설계.pdf | 산출물 목록 갱신 (4쪽 작업 항목) | `docs/register.md` | [6일차 산출물 목록](docs/register.md#6일차-산출물) |
| 팀프로젝트 7일차 구동·센서·BOM.pdf | 구동·전기 설계서 | `docs/drive.md` | [구동·전기 설계서](docs/drive.md) |
| 팀프로젝트 7일차 구동·센서·BOM.pdf | 센서 설계서 | `docs/sensors.md` | [센서 설계서](docs/sensors.md) |
| 팀프로젝트 7일차 구동·센서·BOM.pdf | 부품 목록(BOM) | `docs/bom.md` | [부품 목록](docs/bom.md) |
| 팀프로젝트 7일차 구동·센서·BOM.pdf | 확인 그림 | 파일명 미지정 | [토크 그래프](docs/v0-static-torque.png) · [투입부](docs/scene-v0-pickup-view.png) · [배치부](docs/scene-v0-packing-view.png) |
| 팀프로젝트 7일차 구동·센서·BOM.pdf | 모터·센서를 반영한 MuJoCo 모델 갱신 | `models/` | [장면 v0](scenes/v0.xml)의 내장 액추에이터와 RGB 카메라 3대 사용 |
| 팀프로젝트 7일차 구동·센서·BOM.pdf | D07 장면 구성표 갱신 | `docs/scene.md` | [RGB 카메라 설치](docs/scene.md#rgb-카메라-설치) |
| 팀프로젝트 7일차 구동·센서·BOM.pdf | 산출물 목록 갱신 | `docs/register.md` | [7일차 산출물 목록](docs/register.md#7일차-산출물) |
| 팀프로젝트 8일차 동작 설계와 위험성 평가.pdf | 동작 설계서 | `docs/behavior.md` | [동작 설계서](docs/behavior.md) |
| 팀프로젝트 8일차 동작 설계와 위험성 평가.pdf | 위험성 평가서 (D08 안전 개념 갱신) | `docs/risk.md` | [위험성 평가서](docs/risk.md) |
| 팀프로젝트 9일차 구조 설계와 개발 기준.pdf | 시스템·소프트웨어 구조서 (D06 갱신, 데이터 흐름과 모듈별 함수·입출력·단위·근거 문서) | `docs/software.md` | [시스템·소프트웨어 구조서](docs/software.md) |
| 팀프로젝트 9일차 구조 설계와 개발 기준.pdf | 시험 목록 v2 (D04 갱신, 단위·전이·통합·시스템·조건 시험과 요구사항 연결) | `docs/tests.md` | [시험 목록](docs/tests.md) |
| 팀프로젝트 9일차 구조 설계와 개발 기준.pdf | 상세 WBS와 개발 기준 (D05 갱신, 작업별 담당·일차·산출물과 기준 문서 버전·변경 절차) | `docs/wbs.md` | [상세 WBS와 개발 기준](docs/wbs.md) |
| 팀프로젝트 9일차 구조 설계와 개발 기준.pdf | 산출물 목록 갱신 | `docs/register.md` | [9일차 산출물 목록](docs/register.md#9일차-산출물) |

9일차 제출 문서 4개는 다음 날 제출한다(9일차 PDF 6·23쪽).

## 프로젝트 TODO
- [TODO](unofficial-docs/TODO.md)
- [RGB 카메라 도입 단계별 작업](unofficial-docs/RGB_카메라도입_단계별_작업.md)

## 프로젝트 참고 문서

프로젝트 작업과 발표를 위해 별도로 작성한 자료다.

- [개인 작업 문서 모음](unofficial-docs/README.md) — WBS 작업 기록, 개념 설명, 코드 이해 자료, 시각화 자료 목차
- [3일차 문서작성 체크리스트](docs/3일차%20문서작성%20체크리스트.md)
- [4일차 장면과 시스템 구조 체크리스트](docs/4일차%20장면과%20시스템%20구조%20체크리스트.md)
- [9일차 작업 계획](docs/9일차_작업_계획.md)
- [병목 파지 모델 검토 및 시험 기록](docs/scene-model-notes.md)
- [RViz2에서 myCobot URDF 확인하기](docs/urdf-visualization.md)
- [MuJoCo 미니 프로젝트 발표 자료](old/mujoco-presentation.pptx) · [미리보기용 자료](old/mujoco-presentation-preview.pptx)

## 설계 결정 기록 (ADR)

- [ADR 0002 — RGB 영상으로 병목과 빈 칸을 찾아 제어한다](adr/0002-rgb-camera-control.md) · 현행 설계
- 이전 결정 [ADR 0001 — 센서 없이 집기·이송·배치를 먼저 검증한다](adr/0001-simulation-first-without-sensors.md)

## 개발 환경

저장소 루트에서 [uv](https://docs.astral.sh/uv/)로 실행한다. Python 3.12.16은 `.python-version`에, MuJoCo 4.1.0과 개발 의존성은 `pyproject.toml`과 `uv.lock`에 기록한다.

```bash
uv sync --locked
uv run --locked python -c "import sys, mujoco; print(sys.version.split()[0], mujoco.__version__, mujoco.mj_versionString())"
uv run --locked python -m pytest -q
```

현재 pytest는 회차 판정 로직을 검증한다. 로봇·그리퍼 모델 로드와 병목 파지 검증은 별도 작업이며, [4일차 체크리스트](docs/4일차%20장면과%20시스템%20구조%20체크리스트.md)에서 진행 상태를 확인한다.


MuJoCo를 업그레이드한 뒤에는 [장면 v0 실행 절차](docs/scene.md#장면-v0-실행과-확인)에 따라 `prepare_v0_robot.py`를 다시 실행해 로컬 로봇 모델을 생성한다. 두 버전의 검증 결과는 [업그레이드 계획서](docs/mujoco-4.1.0-upgrade-plan.md#실행-결과)에 기록했다.

### vscode 환경 설정
* dev container로 작업시, .vscode/settings.json 이 경로에 아래 내용으로 수정한다.
```json
{
    "ROS2.distro": "jazzy",
    "python.analysis.extraPaths": [
        "/opt/ros/jazzy/lib/python3.12/site-packages",
        "/workspace/install/multi_ppp_interfaces/lib/python3.12/site-packages"
    ],
    "cmake.sourceDirectory": "${workspaceFolder}/src/multi_ppp_bringup",
    "python.autoComplete.extraPaths": [
        "/opt/ros/jazzy/opt/gz_sim_vendor/lib/python",
        "/opt/ros/jazzy/opt/sdformat_vendor/lib/python",
        "/opt/ros/jazzy/opt/gz_transport_vendor/lib/python",
        "/opt/ros/jazzy/opt/gz_msgs_vendor/lib/python",
        "/opt/ros/jazzy/opt/gz_math_vendor/lib/python",
        "/opt/ros/jazzy/lib/python3.12/site-packages",
        "/workspace/install/multi_ppp_interfaces/lib/python3.12/site-packages"
    ]
}
```

* C++ 파일에서 `mujoco/mujoco.h` 또는 `multi_ppp_interfaces/...`를 찾지 못한다는 `#include errors detected` 오류가 나오면 `.vscode/c_cpp_properties.json`을 아래 내용으로 수정한다. C/C++ 확장의 헤더 경로는 `settings.json`이 아니라 이 파일의 `includePath`를 따른다.
```json
{
  "configurations": [
    {
      "browse": {
        "databaseFilename": "${workspaceFolder}/.vscode/browse.vc.db",
        "limitSymbolsToIncludedHeaders": false
      },
      "includePath": [
        "/opt/ros/jazzy/include/**",
        "/opt/ros/jazzy/opt/mujoco_vendor/include",
        "/workspace/install/multi_ppp_interfaces/include/multi_ppp_interfaces",
        "/usr/include/**"
      ],
      "name": "ros2",
      "intelliSenseMode": "gcc-x64",
      "compilerPath": "/usr/bin/gcc",
      "cStandard": "gnu11",
      "cppStandard": "c++17"
    }
  ],
  "version": 4
}
```

  - `mujoco_vendor` 경로는 MuJoCo 헤더, `install/multi_ppp_interfaces` 경로는 `srv` 정의에서 생성된 헤더를 찾는 데 필요하다. 생성된 헤더는 [빌드](#ros2-launcher-실행) 후에 생기므로 `colcon build --base-paths src`를 먼저 실행한다.
  - 수정 후에도 오류가 남으면 명령 팔레트에서 **C/C++: Reset IntelliSense Database**를 실행한 뒤 **Developer: Reload Window**를 실행한다.
  - ROS 2 확장의 `ROS2.updateCppProperties` 명령은 이 파일을 기본값으로 덮어쓴다. 실행했다면 위 내용을 다시 적용한다.

# 참고. mujoco studio로 실행하는 방법(WSL)
```sh
cd ~/opt/mujoco-4.1.0/bin
env -u WAYLAND_DISPLAY \
  GALLIUM_DRIVER=d3d12 \
  MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA \
  ./mujoco_studio --gfx=opengl \
  --model_file="$HOME/workspace/multi-product-pick-and-place/scenes/v0.xml"
```
