# Docker 개발 환경 검증

| 단계 | 결과 |
| --- | --- |
| 1. 이미지 정의 | ROS 2 Jazzy 기반 Dockerfile과 빌드 컨텍스트 구성 |
| 2. 이미지 빌드 및 권한 | Ubuntu 24.04에서 이미지 빌드 성공. `developer`의 UID/GID 1000:1000, 홈 쓰기, Jazzy와 uv Python 3.12.16 확인 |
| 3. Bind Mount와 볼륨 | 임시 체크아웃에서 양방향 파일 접근과 호스트 소유권 확인. 네 개 볼륨에 쓴 파일이 호스트에 나타나지 않았고 기존 호스트 파일이 보존됨 |
| 4. Ubuntu NVIDIA | `nvidia-smi`에서 RTX 3060 확인. `glxinfo -B`에서 NVIDIA RTX 3060 렌더러, 직접 렌더링과 OpenGL 4.6 확인. 호스트에서 MuJoCo Viewer 창 표시 및 마우스 드래그에 따른 화면 변화 확인 |
| 5. 컨테이너 실행 | Python 3.12.16 및 MuJoCo 4.1.0 확인. 로봇 모델 생성, 장면 v0 검사, Python 테스트 10개, ROS 2 패키지 2개 빌드와 시작 로그 확인 |
| 6. VS Code 개발 설정 | Jazzy 및 저장소 상대 경로 적용. Dev Containers로 `/workspace` 원격 창을 열고 VS Code 서버가 개발 사용자로 연결된 것을 확인 |
| 7. WSL2 | WSLg 실행 안내 및 명령 문법 확인. 이미지에 Mesa D3D12 드라이버 확인. Windows와 Docker Desktop에서 실행 확인 대기 |
| 8. Quick Start | README에서 Docker 문서 연결. 네이티브 및 WSL2 Bash 예제 문법과 문서 변경 검사 통과 |
| 9. 호스트 회귀 및 재시작 | 별도 Ubuntu 체크아웃에서 로봇 모델 생성, 장면 v0 검사, Viewer 창, Python 테스트 10개, ROS 2 패키지 2개 빌드와 런처 시작 로그 확인. 컨테이너 재시작 후 가상환경, ROS 2 설치 결과, 생성 모델과 NVIDIA OpenGL 확인 |

ROS 2가 설정된 셸에서 Python 테스트를 실행할 때는 `env -u PYTHONPATH uv run --locked python -m pytest -q tests`를 사용했다.

원격 브랜치의 `0be9426`을 새로 복제해 Quick Start의 빌드, 볼륨 초기화, Ubuntu 실행 명령을 다시 검증했다. RTX 3060 렌더러, MuJoCo Viewer 창, ROS 2 런처와 테스트 10개를 확인했다. 재시작 후에도 GPU 접근과 볼륨 데이터가 유지됐다.

## MoveIt 2 설치와 종료 시험

2027-01-01에 WSL2와 Docker Desktop에서 `multi-ppp:jazzy`를 빌드했다. [설치 확인 명령](docker.md#moveit-2-설치-확인)으로 MoveIt 2 2.12.4, Setup Assistant, OMPL, RViz 2 14.1.25를 확인했다. MuJoCo 4.1.0을 불러왔고 `glxinfo -B`에서 NVIDIA D3D12 가속을 확인했다.

프로젝트 패키지 3개를 빌드하고 `tests/test_episode_runner.py`와 `tests/test_robot_description.py`의 검사 13개를 통과했다.

`move_group`에 v0 Xacro를 펼친 URDF와 계획 그룹이 없는 임시 SRDF를 전달했다. 궤적 실행을 끄고 `ompl_interface/OMPLPlanner`를 로드했다. `/query_planner_interface`에서 `OMPL` 응답을 확인했다. 3D 센서와 실행 제어기를 설정하지 않아 관련 오류가 기록됐다. 계획이나 이동은 요청하지 않았다.

기본 실행에서는 SIGINT로 종료할 때 두 번 모두 `rclcpp::CallbackGroup` 소멸 중 종료 코드 139가 발생했다. 오류 주소는 실행 중 `libmoveit_move_group_default_capabilities.so`가 매핑된 범위에 있었다. 다음처럼 해당 라이브러리를 `move_group` 프로세스에만 미리 로드하면 같은 조회와 종료 시험이 연속 3회 종료 코드 0으로 끝났다.

```bash
# params_file은 시험에 사용할 ROS 2 파라미터 YAML 파일 경로다.
prefix="$(ros2 pkg prefix moveit_ros_move_group)"
LD_PRELOAD="$prefix/lib/libmoveit_move_group_default_capabilities.so" \
  "$prefix/lib/moveit_ros_move_group/move_group" --ros-args --params-file "$params_file"
```

이 방법은 임시 시험에만 적용했다. Docker 이미지와 셸의 전역 환경 변수는 변경하지 않았다. 로봇별 설정이 준비되면 기본 실행으로 먼저 재검증한다.

**로봇별 설정으로 재검증** — 같은 날 실제 SRDF와 계획 설정을 넣은 기본 실행에서도 종료 오류가 재현됐다. [계획 서버 런처](../src/multi_ppp_moveit_config/launch/move_group.launch.py)에서 `move_group`에만 위 방법을 적용해 정상 종료를 확인했다. [설정 시험](../tests/test_moveit_config.py)이 기동과 정상 종료를 매번 검사한다.
