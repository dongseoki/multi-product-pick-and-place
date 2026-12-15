# MuJoCo 한 회차 실행 흐름 기술 리뷰

## 범위와 결론

목표 아키텍처에서 Episode Manager가 회차를 운영하고 Task Manager가 상태 전이를 결정하는 구조는 ROS 2로 구현할 수 있다. 제어 계층 상세도에서 계획기와 동작 실행기를 나눈 것도 실제 연동 방식에 맞는다. 현재 회차 그림은 모듈 의존관계를 보여 준다. 구현에 착수하려면 **물리 스텝을 진행하고 중단하는 주체**, **접촉·지지 관측의 반환 경로**, **다음 회차로 넘어갈 때 초기화되는 상태**를 먼저 정해야 한다. 현재 개발 범위와 판정은 D03·D06·D08 및 ADR 0001을 기준으로 봤다. ROS 배포판은 저장소의 URDF 가이드에 따라 Lyrical을 기준으로 확인했다. [대상 문서](../docs/software.md#무조코-한-회차-실행-흐름) · [D03](../docs/requirements.md) · [D06·D08](../docs/architecture.md) · [ADR 0001](../adr/0001-simulation-first-without-sensors.md) · [ROS 환경](../docs/urdf-visualization.md)

## 주요 지적

### 1. 회차 정지는 물리 루프에서 보장해야 한다 · 최우선

그림의 `Episode Stop Monitor → Task Manager` 경로는 실패를 전달할 수 있다. MuJoCo가 계속 실행 중이면 ROS 콜백을 처리하고 액션을 취소하는 동안에도 물리 스텝이 진행될 수 있다. D08은 금지 접촉을 검출한 스텝의 상태를 보존하고 다음 스텝을 진행하지 않도록 요구한다. 예를 들어 S5에서 목표 칸 바닥 지지와 기존 병 접촉이 동시에 검출되면, 해당 접촉을 기록하고 S6의 열기 명령과 다음 물리 스텝을 차단해야 한다. [회차 그림](../docs/무조코_한회차_실행흐름_target-software-architecture.png) · [D08 정지 절차](../docs/architecture.md#정지-후-다음-회차) · [동작 전이표](../docs/behavior.md#전이표)

시뮬레이터 쪽에 **스텝 진행 → 같은 스텝의 관측 확보 → 중단 조건 평가 → 다음 스텝 허용** 순서를 책임지는 주체를 둔다. 기성 0.1.4의 일시정지 실행 경로는 `pre_step` 콜백 반환 뒤 바로 `mj_step`을 부른다. 콜백만 추가해서는 스텝을 거부할 수 없으므로, 루프에 차단 지점을 두거나 스텝 서비스 호출권을 한 주체가 독점해야 한다. 일시정지 상태에서 한 스텝씩 실행하는 서비스도 초기 검증에 쓸 수 있다. 다만 1 ms 스텝마다 ROS 서비스 왕복을 하면 처리량이 병목이 될 수 있고, 여러 스텝을 한 번에 요청하면 그 사이의 접촉 검사와 차단은 여전히 시뮬레이터 내부에서 처리해야 한다. 스텝 서비스 자체는 D06의 접촉·지지 데이터를 반환하는 인터페이스가 아니다. 중단 후 동작 실행기는 진행 중인 goal을 정리하고, 다음 회차는 그 목표가 다시 적용되지 않는 상태에서 시작한다. D08의 워치독도 물리 루프 앞에서 검사한다. 장시간 유지되는 액션 goal이나 `data.ctrl` 재사용을 새 명령으로 세지 않도록, 어느 계층이 유효한 제어 갱신을 제공하는지 명시해야 한다. [MJCF 물리 주기](../scenes/v0.xml#L4) · [D08 워치독](../docs/architecture.md#명령-끊김-감시-워치독) · [Lyrical 서비스](https://control.ros.org/lyrical/doc/mujoco_ros2_control/mujoco_ros2_control/docs/hardware_interface.html#simulation-topics-and-services) · [0.1.4 물리 루프](https://github.com/ros-controls/mujoco_ros2_control/blob/3067827c09ca9eeefd33b960a127d46599466752/mujoco_ros2_control/src/mujoco_simulation.cpp#L1621-L1647)

### 2. 상태 전이와 시험 판정에 필요한 관측 경로가 빠져 있다 · 높음

그림은 Perception이 카메라와 하드웨어 플러그인에 의존한다고 표현한다. 이번 미니 프로젝트에서 병·칸의 **목표 좌표는 초기 배치에서 FSM으로** 전달하고, **실제 병 자세·접촉은 MuJoCo 관측 어댑터를 거쳐 FSM과 회차 집계로** 전달해야 한다. 팔의 `/joint_states`와 액션 결과로는 양쪽 손가락의 병목 접촉, 목표 칸 바닥 지지, 실제 해제 시각을 알 수 없다. 그리퍼 액션이 성공해도 실제 지지 상실을 관측한 `t_release`부터 안착 1초를 세어야 한다. 이 흐름은 D06 I-02와 I-05~I-09를 그림에 연결하면 설명할 수 있다. ROS 경계를 넘는 관측·결과에는 `trial_id`와 스텝 번호 또는 시뮬레이션 시각을 포함해 이전 회차의 지연 메시지를 구분한다. [D06 인터페이스](../docs/architecture.md#인터페이스-요약) · [시험 범위](../docs/requirements.md#시험-장면과-범위) · [ADR 0001](../adr/0001-simulation-first-without-sensors.md)

### 3. 초기화와 결과 확정에 실패 경로가 필요하다 · 높음

의사코드의 무작위 100회는 예비시험용으로 표시한다. D03 본시험은 사전 정의한 병·박스 배치 쌍 10개를 한 번씩 실행한다. `is_ready()` 실패 뒤 바로 `continue`하면 해당 배치의 실행 여부가 기록에 남지 않는다. **초기화 오류, 실행 중단, 정상 완료**를 회차별로 기록하고, 대기 복귀가 관측되지 않았다면 시간을 미측정으로 남긴다. 현재 `TrialResult.elapsed_s`는 `float`이고 `judge_episode`는 완성된 10개 결과를 요구한다. 따라서 초기화 오류나 미완료 기록을 받는 회차 집계에서 전체 판정 정책을 명시해야 한다. 관측된 금지 접촉은 중단 사유와 함께 보존한다. [의사코드](../docs/software.md#참고-episodemanager-예상-형태수도-코드) · [D03 본시험](../docs/requirements.md#시험-장면과-범위) · [D08 정지 후 절차](../docs/architecture.md#정지-후-다음-회차) · [판정 코드](../src/judge.py)

Lyrical 문서의 `reset_world`는 초기 상태 또는 키프레임 복구를 제공한다. 로컬 APT 후보인 0.1.4는 자유관절 상태 오버라이드를 지원한다. 그러나 `packing_box`는 현재 MJCF에서 자유관절이 없는 고정 바디다. 박스의 시험 위치를 바꾸려면 회차별 MJCF를 생성해 로드하거나, 고정 배치를 업데이트하는 시뮬레이터 측 기능을 설계해야 한다. 박스 기준으로 기존 병 3개와 목표 칸 좌표도 함께 갱신한다. 초기화 순서는 **스텝 정지 → 이전 goal 정리·관련 제어기 비활성 확인 → 배치와 관측 초기화 → 제어기 활성화 및 새 상태 확인 → 새 회차 시작**으로 명시할 수 있다. 시뮬레이션 시각으로 동작·안착 시간을 재고, 시작 준비와 ROS 응답 대기는 정지 중에도 흐르는 단조 시계로 제한한다. 0.1.4의 `reset_world`는 시뮬레이션 시각을 유지하므로 회차 시간은 시작 시각과의 차이로 계산한다. 회차 ID로 이전 관측을 걸러낸다. [박스와 기존 병 정의](../scenes/v0.xml#L103) · [0.1.4 리셋 서비스 정의](https://github.com/ros-controls/mujoco_ros2_control/blob/3067827c09ca9eeefd33b960a127d46599466752/mujoco_ros2_control_msgs/srv/ResetWorld.srv#L4-L17) · [Lyrical 리셋과 제어기 주의사항](https://control.ros.org/lyrical/doc/mujoco_ros2_control/mujoco_ros2_control/docs/hardware_interface.html#simulation-topics-and-services) · [0.1.4 리셋 구현](https://github.com/ros-controls/mujoco_ros2_control/blob/3067827c09ca9eeefd33b960a127d46599466752/mujoco_ros2_control/src/mujoco_simulation.cpp#L860-L919) · [ROS 시간 설계](https://design.ros2.org/articles/clock_and_time.html)

### 4. 계획·실행 주체와 ROS 연결을 한 가지로 확정해야 한다 · 높음

상세도에는 동작 실행기가 액션을 전송한다고 되어 있지만, 상위 그림과 파일 표에서는 Motion Planner와 Gripper Controller가 직접 실행하는 구조로 읽힌다. 첫 구현은 `Task Manager → 동작 실행기 → 팔·그리퍼 액션 서버`를 한 경로로 정하고, Motion Planner는 궤적을 반환하도록 맞추는 편이 문서의 상세도와 일치한다. MoveIt 2의 실행 기능까지 쓰기로 했다면 액션 전송을 MoveIt에 맡긴 경로를 대신 표시한다. `FollowJointTrajectory`의 성공·거절·실패·취소는 실행 상태로 FSM에 전달하고, 파지·해제 성공은 물리 관측과 함께 판단한다. `execute()`가 ROS 콜백 내에서 결과를 동기 대기하는 구조라면 응답을 처리할 콜백이 막힐 수 있으므로, ROS 계층은 비동기 goal·result·cancel을 처리하도록 설계한다. 런처 준비 조건에는 제어기 활성 상태, 최초 관절 상태, 액션 서버와 환경 서비스의 가용성을 넣는다. 파일 매핑을 ROS 노드 수로 해석할 필요는 없다. [상세도](../docs/software.md#ros2_control-연동-구조도) · [파일 표](../docs/software.md#무조코-한-회차-실행-흐름) · [MoveIt 제어기 연동](https://moveit.picknik.ai/main/doc/examples/controller_configuration/controller_configuration_tutorial.html) · [ROS 콜백 교착 방지](https://github.com/ros2/ros2_documentation/blob/jazzy/source/How-To-Guides/Using-callback-groups.rst#avoiding-deadlocks)

MoveIt 2를 첫 회차부터 사용한다면 URDF/SRDF와 MJCF의 관절명·한계·손끝 프레임, `joint_state_broadcaster → /joint_states → MoveIt 및 robot_state_publisher/TF` 경로, 매 회차 박스·기존 병의 Planning Scene 갱신이 추가로 필요하다. 이송 계획이 잡은 병까지 포함하도록 파지 확인 후 Planning Scene에 병을 붙이고 해제 후 떼어야 한다. 시뮬레이션에서는 물리 접촉으로 병의 지지를 검증한다. 첫 고정 배치에는 사전 정의 관절 궤적이나 검증된 IK 경로를 사용해 ROS 연동과 물리 이송부터 확인할 수 있다. [MoveIt 시작 구성](https://moveit.picknik.ai/humble/doc/how_to_guides/moveit_launch_files/moveit_launch_files_tutorial.html) · [MoveIt Planning Scene](https://moveit.picknik.ai/main/doc/examples/planning_scene_ros_api/planning_scene_ros_api_tutorial.html)

### 5. 제공되는 패키지와 프로젝트가 검증할 범위를 구체화해야 한다 · 높음

기성 하드웨어 인터페이스는 `mujoco_ros2_control/MujocoSystemInterface`다. `mujoco_ros2_control_plugins`는 카메라 등을 추가하는 확장 패키지다. 기성 인터페이스를 사용해도 URDF의 `<ros2_control>`, 제어기 YAML, MJCF 액추에이터 매핑과 프로젝트 고유의 접촉 관측·중단 경로를 구성해야 한다. 그리퍼는 현재 회전 관절 `gripper_controller` 하나와 MJCF 연동 제약을 쓴다. 문서의 `GripperCommand`는 설치할 제어기의 실제 액션 타입과 대조하고, `ParallelGripperCommand`를 택할 경우에도 이름·라디안 범위·명령 방향과 접촉 후의 완료·실패 처리를 먼저 확인한다. 실물 경로는 myCobot 280의 모델·펌웨어별 SDK 읽기·쓰기와 그리퍼 피드백을 확인한 뒤 결정할 별도 의존성이다. [Lyrical 하드웨어 설정](https://control.ros.org/lyrical/doc/mujoco_ros2_control/mujoco_ros2_control/docs/hardware_interface.html) · [확장 플러그인](https://control.ros.org/lyrical/doc/mujoco_ros2_control/mujoco_ros2_control_plugins/doc/plugins.html) · [Lyrical 제어기 목록](https://control.ros.org/lyrical/doc/ros2_controllers/doc/controllers_index.html) · [제조사 ROS 2 저장소](https://github.com/elephantrobotics/mycobot_ros2)

버전 호환성에는 두 가지 확인이 필요하다. 저장소는 Python MuJoCo 4.1.0을 고정하지만, 현재 로컬 APT 후보의 `mujoco_vendor` 0.1.2 소스는 기본적으로 MuJoCo 3.12.0을 가져온다. ROS가 실제로 쓰는 엔진 버전과 v0 MJCF 로드를 통합 환경에서 확인해야 한다. 또한 로컬 Lyrical의 `rclpy`는 Python 3.14용이고 프로젝트 uv 환경은 3.12.16이다. ROS 노드는 Lyrical이 지원하는 인터프리터로 실행하고 3.12 전용 도구는 별도 환경으로 유지하거나, 함께 쓸 인터프리터 구성을 먼저 검증한다. 로컬에서 Lyrical 환경을 불러온 뒤 uv Python으로 `import rclpy`를 시도했을 때 C 확장 로딩에 실패했다. [개발 환경](../docs/env.md) · [프로젝트 버전 고정](../pyproject.toml) · [Lyrical 패키지 문서](https://control.ros.org/lyrical/doc/mujoco_ros2_control/doc/index.html) · [mujoco_vendor 0.1.2 빌드 정의](https://github.com/pal-robotics/mujoco_vendor/blob/0.1.2/CMakeLists.txt)

## 검증과 남은 확인

그림 PNG와 draw.io 원본, 역할 표, 의사코드, D03·D06·D08, MJCF와 판정 코드를 대조했다. `uv run --locked python -m pytest -q`에서 기존 판정 테스트 10개가 통과했다. 이 환경의 ROS 2 Lyrical에는 `mujoco_ros2_control`이 설치되어 있지 않아, ROS 연동 회차와 스텝 차단은 실행하지 않았다. 공식 문서에 나온 서비스 필드는 채택한 패키지 버전에서 확인해야 한다.

첫 검증은 고정 배치 한 회차에서 **실제 해제부터 안착 1초, 후퇴·복귀, 결과 기록**을 재현하는 것이다. 같은 구성에서 **바닥 지지와 금지 접촉이 동시에 관측되면 열기와 다음 스텝이 생략되고, 이어지는 초기화에서 이전 goal이 다시 적용되지 않는지** 확인하면 설계의 핵심 가정을 검증할 수 있다. ROS 2 연동이 과정의 요구이므로, 초기에 Lyrical에서 v0 모델 로드와 팔·그리퍼 명령 각 한 건을 별도로 확인해 배포판·엔진·모델 매핑 문제를 먼저 드러내는 편이 현실적이다.
