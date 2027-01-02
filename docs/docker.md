# Docker Quick Start

Ubuntu 24.04에서 Docker로 ROS 2 Jazzy, MoveIt 2, RViz 2와 MuJoCo 4.1.0 개발 환경을 실행한다. GPU 가속은 NVIDIA의 MuJoCo Viewer OpenGL 렌더링을 대상으로 한다. WSL2에서는 Ubuntu 24.04와 Docker Desktop을 사용한다.

## 이미지 빌드와 볼륨 준비

일반 사용자로 Docker 명령을 실행할 수 있는 환경을 준비한다. 네이티브 Ubuntu에서는 Docker Engine, NVIDIA 디스플레이 드라이버, Docker에 구성한 NVIDIA Container Toolkit, X11 또는 XWayland 세션, `xauth`가 필요하다. WSL2에서는 [WSL2 사전 준비](docker-wsl.md)를 먼저 확인한다. [Docker Engine 설치](https://docs.docker.com/engine/install/ubuntu/) · [NVIDIA Container Toolkit 설치](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)

처음 사용하는 경우 저장소를 복제한다. 이미 복제했다면 저장소 루트에서 빌드 명령부터 실행한다.

```bash
git clone https://github.com/dongseoki/multi-product-pick-and-place.git
cd multi-product-pick-and-place

docker build -f docker/Dockerfile \
  --build-arg USER_UID="$(id -u)" --build-arg USER_GID="$(id -g)" \
  -t multi-ppp:jazzy .
```

같은 Bash 터미널에서 볼륨 마운트 옵션을 설정하고 볼륨을 초기화한다. 초기화에 사용하는 root 컨테이너는 네 개의 Docker 볼륨만 연결한다. 저장소는 다음 단계에서 일반 사용자 컨테이너의 `/workspace`에 연결한다.

```bash
mkdir -p .venv build install log

ppp_volumes=()
for ppp_dir in .venv build install log; do
  ppp_volumes+=(--mount "type=volume,src=multi-ppp-${ppp_dir#.},dst=/workspace/$ppp_dir,volume-nocopy")
done

docker run --rm --user 0:0 "${ppp_volumes[@]}" --entrypoint chown \
  multi-ppp:jazzy "$(id -u):$(id -g)" /workspace/{.venv,build,install,log}
```

소스 수정과 `scenes/_mycobot/` 모델 생성은 호스트에도 반영된다. `.venv`, `build`, `install`, `log`의 컨테이너 데이터는 Docker 볼륨에 보관된다. 명령에 나온 이름은 저장소 복제본 하나에 해당한다. 여러 복제본을 동시에 사용한다면 컨테이너 이름과 볼륨 이름 접두사를 복제본마다 다르게 지정한다.

## Ubuntu 24.04에서 컨테이너 실행

WSL2는 [WSL2 컨테이너 실행](docker-wsl.md)을 따른다. 네이티브 Ubuntu에서는 로그인한 데스크톱의 Bash에서 아래 명령을 실행한다. `DISPLAY`와 로그인 세션의 Xauthority 파일을 사용한다. 명령은 해당 디스플레이의 쿠키만 임시 파일에 복사한다.

```bash
ppp_xauth="$(mktemp /tmp/multi-ppp-xauth.XXXXXX)"
xauth nlist "$DISPLAY" | sed 's/^..../ffff/' | xauth -f "$ppp_xauth" nmerge -
test -s "$ppp_xauth" && docker run -d --name multi-ppp-dev \
  --mount "type=bind,src=$PWD,dst=/workspace" "${ppp_volumes[@]}" \
  --gpus all --env NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,display \
  --env DISPLAY --env XAUTHORITY=/tmp/container.xauth \
  --mount type=bind,src=/tmp/.X11-unix,dst=/tmp/.X11-unix,readonly \
  --mount "type=bind,src=$ppp_xauth,dst=/tmp/container.xauth,readonly" \
  multi-ppp:jazzy sleep infinity
```

`docker ps --filter name=multi-ppp-dev`로 실행 상태를 확인한다. 쿠키 파일이 비어 있다면 현재 GUI 세션의 Bash에서 `DISPLAY`와 `XAUTHORITY`를 확인한 뒤 다시 시도한다. `nvidia-smi`는 GPU 접근을 확인하고, `glxinfo -B`의 OpenGL 렌더러 이름은 그래픽 가속을 확인한다. RTX 계열 등 NVIDIA GPU 이름이 표시되어야 한다. [NVIDIA 그래픽 기능 옵션](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)

## VS Code 접속 및 실행

1. VS Code에 **Dev Containers** 확장을 설치하고 명령 팔레트에서 **Dev Containers: Attach to Running Container...**를 실행한다.
2. `multi-ppp-dev`를 선택한 뒤 컨테이너 창에서 **File → Open Folder**로 `/workspace`를 연다. [VS Code 공식 안내](https://code.visualstudio.com/docs/devcontainers/attach-container)
3. 컨테이너 터미널에서 아래 명령을 실행한다. VS Code에서 Python 확장을 컨테이너에 설치하고 인터프리터를 `/workspace/.venv/bin/python`으로 선택할 수 있다.

```bash
uv sync --locked
uv run --locked --with trimesh==5.2.2 --with pycollada==0.9.3 \
  python scripts/prepare_v0_robot.py
uv run --locked python scripts/check_v0_scene.py --viewer
```

터미널에서만 검사하려면 `--viewer`를 빼고 실행한다. ROS 환경을 불러온 터미널에서는 시스템 ROS 패키지가 uv의 pytest에 로드되지 않도록 `env -u PYTHONPATH uv run --locked python -m pytest -q tests`로 Python 테스트를 실행한다.

ROS 2를 실행할 때는 시스템 Python 환경을 사용한다.

```bash
source /opt/ros/jazzy/setup.bash
colcon build --base-paths src
source install/setup.bash
ros2 launch multi_ppp_bringup multi_ppp_launch.py
```

## MoveIt 2 설치 확인

기존 컨테이너를 재시작하면 이전 이미지가 그대로 사용된다. Dockerfile 변경 후에는 이미지를 다시 빌드하고 위의 실행 절차에 따라 새 컨테이너를 만든다. 기존 컨테이너를 보관하려면 중지한 뒤 `docker rename multi-ppp-dev multi-ppp-dev-backup`으로 이름을 바꾼다. 같은 작업 볼륨을 사용하는 두 컨테이너에서 동시에 빌드하지 않는다.

컨테이너의 Bash에서 다음 명령으로 계획 서버, 설정 도구, 시각화 도구, OMPL 플래너, 팔 궤적 제어기와 ROS 2 메시지를 확인한다. MuJoCo를 실행할 필요는 없다.

```bash
source /opt/ros/jazzy/setup.bash
ros2 pkg executables moveit_ros_move_group
ros2 pkg executables moveit_setup_assistant
ros2 pkg executables rviz2
ros2 pkg prefix moveit_planners_ompl
ros2 pkg prefix joint_trajectory_controller
ros2 interface show moveit_msgs/action/MoveGroup
```

실행 파일 목록에 각각 `move_group`, `moveit_setup_assistant`, `rviz2`가 나오고 OMPL과 팔 궤적 제어기의 설치 경로 및 액션 정의가 출력되면 설치를 확인할 수 있다. 로봇별 계획 그룹과 관절 한도는 별도의 MoveIt 설정에서 지정한다. 기존 `multi_ppp_launch.py`는 MoveIt 계획 서버를 시작하지 않는다.

## 종료와 재접속

```bash
docker stop multi-ppp-dev
docker start multi-ppp-dev
docker exec -it multi-ppp-dev bash
```

시작 후 VS Code에서도 다시 접속할 수 있다. 이미지, 마운트 경로, 디스플레이 주소 또는 인증 쿠키가 바뀌면 컨테이너를 멈추고 `docker rm multi-ppp-dev`로 지운 뒤 준비와 실행 절차를 반복한다. 기존 볼륨과 소스는 유지된다. 네이티브 Ubuntu에서 이전 Xauthority 임시 파일은 그 컨테이너를 삭제한 뒤 제거할 수 있다.

[검증 기록](docker-validation.md)에서 환경별 실행 결과를 확인할 수 있다.
