# RViz2에서 myCobot URDF 확인하기

RViz2에서 myCobot 280 M5Stack과 Adaptive Gripper의 조립 상태, 관절 움직임, 링크 좌표계(TF), 시각·충돌 형상을 확인한다. 예제는 [MuJoCo 장면 v0 준비 스크립트](../scripts/prepare_v0_robot.py)와 같은 [제조사 고정 버전의 URDF](https://github.com/elephantrobotics/mycobot_ros2/blob/25bec49559ba119395f4d335d3da230bdad494d8/mycobot_description/urdf/mycobot_280_m5/mycobot_280_m5_adaptive_gripper.urdf)를 사용한다. RViz2의 슬라이더는 화면 속 모델의 자세를 바꾼다.

## 1. ROS 2 환경 준비

Ubuntu 26.04 LTS(Resolute Raccoon)와 ROS 2 Lyrical Luth를 사용한다. ROS 2가 처음이라면 공식 Ubuntu 설치 안내에 따라 ROS 2 APT 저장소를 등록하고 Lyrical을 설치한다. WSL에서 실행할 때는 Linux GUI 앱을 열 수 있는 WSLg 환경을 사용한다. [ROS 2 Lyrical Ubuntu 설치 안내](https://docs.ros.org/en/lyrical/Get-Started/Installation/Ubuntu-Install-Debs.html) · [WSL GUI 앱 실행 안내](https://learn.microsoft.com/windows/wsl/tutorials/gui-apps)

```bash
sudo apt update
sudo apt install git python3-colcon-common-extensions python3-packaging \
  python3-setuptools ros-lyrical-urdf-launch
source /opt/ros/lyrical/setup.bash
```

`ros-lyrical-urdf-launch`는 RViz2, `robot_state_publisher`, `joint_state_publisher_gui`를 의존성으로 설치한다. [Lyrical urdf_launch 패키지](https://index.ros.org/p/urdf_launch/#lyrical)

## 2. 제조사 모델 받기

아래 명령은 처음 한 번 실행한다. 사용자 홈의 별도 워크스페이스에 제조사 모델을 내려받고 `mycobot_description` 패키지만 빌드한다. 이 패키지에 팔과 그리퍼의 DAE 파일이 함께 설치되어 URDF의 `package://mycobot_description/...` 경로를 해석할 수 있다.

```bash
mkdir -p ~/mycobot_urdf_ws/src
cd ~/mycobot_urdf_ws/src
git init mycobot_ros2
git -C mycobot_ros2 fetch --depth=1 https://github.com/elephantrobotics/mycobot_ros2.git \
  25bec49559ba119395f4d335d3da230bdad494d8
git -C mycobot_ros2 checkout --detach FETCH_HEAD

cd ~/mycobot_urdf_ws
colcon build --base-paths src/mycobot_ros2/mycobot_description \
  --packages-select mycobot_description
```

## 3. RViz2 실행 및 확인

새 터미널에서도 ROS 2와 모델 워크스페이스를 순서대로 불러온 후 실행한다. [urdf_launch 실행 파일](https://github.com/ros/urdf_launch/blob/0.1.2/launch/display.launch.py)

```bash
source /opt/ros/lyrical/setup.bash
source ~/mycobot_urdf_ws/install/setup.bash

rviz_config=$(mktemp --suffix=.rviz)
sed 's/Fixed Frame: base_link/Fixed Frame: g_base/' \
  /opt/ros/lyrical/share/urdf_launch/config/urdf.rviz > "$rviz_config"

QT_QPA_PLATFORM=xcb ros2 launch urdf_launch display.launch.py \
  urdf_package:=mycobot_description \
  urdf_package_path:=urdf/mycobot_280_m5/mycobot_280_m5_adaptive_gripper.urdf \
  rviz_config:="$rviz_config"
```

1. RViz2의 `Global Options → Fixed Frame`을 URDF의 루트 링크인 `g_base`로 설정한다. 팔과 그리퍼가 함께 표시되는지 확인한다.
2. 관절 조작 창에서 팔 관절 슬라이더 6개를 하나씩 움직인다. 회전 방향과 끝 자세를 확인하고, 필요하면 URDF의 `<axis>`와 `<limit>`를 대조한다. `gripper_controller`를 움직이면 `<mimic>`으로 연결된 손가락 관절도 따라 움직인다.
3. 링크 좌표계를 보려면 `Displays → Add → TF`를 선택한다. `RobotModel`의 `Visual Enabled`와 `Collision Enabled`를 번갈아 켜면 URDF에 정의된 두 형상을 확인할 수 있다. 이 모델은 두 항목에서 같은 DAE 파일을 참조한다.

| 증상 | 확인할 항목 |
| --- | --- |
| `mycobot_description` 패키지를 찾지 못함 | 빌드 성공 여부를 확인하고 같은 터미널에서 `source ~/mycobot_urdf_ws/install/setup.bash`를 실행한다. `ros2 pkg prefix --share mycobot_description`으로 패키지 위치를 확인한다. |
| 링크 일부가 보이지 않고 `Could not load resource`가 표시됨 | 오류에 나온 `package://mycobot_description/` 뒤의 경로가 위 명령으로 확인한 패키지 디렉터리에 실제로 있는지 확인한다. |
| `Fixed Frame` 오류가 표시됨 | `Fixed Frame`을 `g_base`로 설정하고 관절 조작 창이 함께 열렸는지 확인한다. |

## 부품 DAE를 Blender에서 확인하기

Blender 5.0부터 기본 Collada 입출력이 제거됐다. Blender 4.5 LTS 공식 배포판에서는 `File → Import → Collada (.dae) (Legacy)`로 DAE를 가져올 수 있으며, 결과는 파일마다 다를 수 있다. [Blender 4.5 LTS 다운로드](https://www.blender.org/releases/4-5/) · [Blender 5.0 릴리스 노트](https://developer.blender.org/docs/release_notes/5.0/pipeline_io/#collada)

공식 Blender 4.5.17 LTS Linux 배포판에서 제조사 원본 두 파일을 시험했다. `joint1.dae`는 메시가 생성됐다. `G_base.dae`는 가져오기가 완료로 표시됐지만, 로그에 `instance_node` 참조를 처리하지 못했다는 메시지가 나오고 메시 오브젝트가 생성되지 않았다.

베이스 형상을 확인하려면 [README의 Quick Start](../README.md#quick-start)에서 `prepare_v0_robot.py`까지 실행한 후, Blender에서 `File → Import → Wavefront (.obj)`를 선택하고 `scenes/_mycobot/mesh_7.obj`를 연다. Blender 4.5.17 LTS에서 이 OBJ를 가져오면 메시가 생성되는 것을 확인했다.
