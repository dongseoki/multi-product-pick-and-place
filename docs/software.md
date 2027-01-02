# 시스템·소프트웨어 구조

## 아키텍처와 데이터 흐름
### 아키텍처
아래 그림은 초기 목표 구조다. 단계 2.5에서 확정한 프로세스와 통신 경계는 이어지는 Mermaid 구조도에 표시했다.

![무조코_한회차_실행흐름_target-software-architecture](무조코_한회차_실행흐름_target-software-architecture.png)

```mermaid
flowchart LR
    subgraph COMMON[공통 소프트웨어]
        Launcher[ROS 2 Launch<br/>multi_ppp_launch.py]
        Launcher -->|프로세스 실행| Runner[episode_runner]
        Launcher -->|프로세스 실행| TaskRunner[task_runner]
        Runner --> EN[EpisodeManagerNode<br/>Action Client]
        TaskRunner --> TN[TaskManagerNode<br/>Action Server]
        EN -->|Python 호출| Episode[Episode Manager<br/>episode_manager.py]
        TN -->|Python 호출| Task[Task Manager<br/>FSM, task_manager.py]
        EN -->|execute_task 요청 및 취소| TN
        TN -->|Feedback 및 Result| EN
        Stop[Episode Stop Monitor] -. 중단 요청 예정 .-> EN
        TN -.-> Perception[Perception]
        TN -.-> Planner[Motion Planner]
        EN -.-> EnvInterface[Environment Interface]
        Perception --> CameraInterface[Camera Interface]
        Control[ros2_control]
    end

    subgraph SIM[Simulation]
        SimEnv[Simulation Environment Manager]
        VirtualCamera[Virtual Camera]
        SimPlugin[MuJoCo Hardware Plugin]
        MuJoCo[MuJoCo]
        SimEnv --> MuJoCo
        VirtualCamera --> MuJoCo
        SimPlugin --> MuJoCo
    end

    subgraph REAL[Real World]
        RealEnv[Real Environment Manager]
        CameraDriver[Camera Driver]
        RealPlugin[Real Hardware Plugin]
        Physical[Physical Environment]
        RealEnv --> Physical
        CameraDriver --> Physical
        RealPlugin --> Physical
    end

    EnvInterface --> SimEnv
    EnvInterface --> RealEnv
    CameraInterface --> VirtualCamera
    CameraInterface --> CameraDriver
    Control --> SimPlugin
    Control --> RealPlugin
    TN -.-> Control
    Perception --> SimPlugin
    Perception --> RealPlugin
```

노드 사이의 화살표는 Action 메시지 방향을 나타내며 나머지는 실행·호출 또는 의존 방향이다. 점선은 후속 연동 지점이다. Simulation과 Real World 중 하나를 실행 환경으로 선택한다.

### 단계 2.5 실행 경계

- `episode_runner`가 `/episode_manager` 노드를 시작한다. Python 객체 `EpisodeManager`가 회차 번호, 중복 처리 방지, 다음 회차 시작 여부를 결정한다. 노드는 동시에 한 Goal만 요청하고 결과를 기다리는 동안 피드백과 제한시간을 처리한다.
- `task_runner`가 `/task_manager` 노드를 시작한다. Python 객체 `TaskManager`가 한 작업의 S0~S10 전이를 결정한다. 단일 스레드 실행기에서 타이머마다 `step()`을 한 번 호출하며 작업 중 추가 Goal은 거절한다. 타이머 대기 중에도 취소 요청을 처리한다.
- 회차와 작업 관리자는 `BehaviorState` enum을 내부 상태 값으로 공유한다. 각 관리자는 담당 전이만 처리하며, ExecuteTask의 상태 문자열은 ROS 경계에서 enum 값으로 변환한다.
- [ExecuteTask](../src/multi_ppp_interfaces/action/ExecuteTask.action)의 기본 이름은 `/execute_task`다. Goal은 회차 ID만 포함한다. Feedback은 이전·현재 상태, Result는 최종 상태와 메시지를 전달한다. 작업 성공·실패·취소는 Action 종료 상태로 구분한다. S10 도달은 임시 작업 완료이며 최종 안착 판정은 독립 검증기에 맡긴다.
- 회차 노드가 Goal별 피드백을 받아 전이 로그를 한 번만 기록한다. 정상 결과를 받은 뒤 다음 회차를 시작한다. 작업 제한시간 초과 시 취소를 요청하고 최종 취소 상태를 확인한다. 거절·실패·응답 유실 시 배치를 중단하고 자동 재시도하지 않는다. 물리 정지 확인은 추후 별도로 구현한다.

[노드 경계 결정](../adr/0003-ros2-node-boundaries.md) · [실행과 시험](../unofficial-docs/wbs-1-implementation-stages.md#단계-25-ros-2-노드-분리와-action-통신)

### 데이터 흐름
* 위 아키텍처를 기본으로 하고, 아래 파일은 별도 파일로 분리함.
* [`MuJoco한회차_실행흐름.md`](MuJoco한회차_실행흐름.md)

## 모듈과 책임 설명
아래 파일 매핑과 의사 코드는 초안이다. MoveIt 연동을 구현하면서 실행·취소를 맡는 모듈을 확인한 뒤 파일명과 함수 시그니처를 확정한다.

| 컴포넌트명 | 책임 | 파일 매핑 |
| --- | --- | --- |
| 런처 | 두 프로세스 시작 | multi_ppp_launch.py |
| 회차 노드 | Goal 전송, 피드백 기록, 결과 수신과 취소 요청 | episode_runner.py, episode_manager_node.py |
| 작업 노드 | 작업 수락·거절, FSM 호출, 피드백·결과 전송과 취소 처리 | task_runner.py, task_manager_node.py |
| Episode Manager | 회차 운영, 환경 준비와 작업 시작 정책, 회차 집계 | episode_manager.py |
| Episode Stop Monitor | 회차 중단 사유에 해당하는 지 감시, 중단 요청을 Episode Manager에 전달해 정상 명령을 차단한다. | episode_stop_monitor.py |
| Task Manager | FSM을 관리한다. 계획을 요청하고 팔 액션의 목표 전송, 결과 처리, 취소와 그리퍼 위치 명령을 맡는다. 액션 결과와 유효한 I-06 추정·관절 정보를 바탕으로 상태를 전이한다. | task_manager.py |
| Motion Planner | 목표 자세에 대한 팔의 관절 궤적을 계산해 Task Manager에 반환한다. | motion_planner.py |
| Gripper Controller | 그리퍼 위치 명령을 받고, 열림 여부는 관절 관측으로 확인한다. | ros2_control 제어기 설정 |
| Environment Interface | 환경 인터페이스. | environment_interface.py |
| Camera Interface | 카메라 ID, 회차, 시각, RGB를 제공한다. | (생략) |
| Perception | 손목 촬영 시각의 관절 표본과 영상·보정값으로 두 병목 목표와 오차를 추정한다. | 설계 단계 |
| 독립 검증기 | I-05·I-08로 실제 해제, 허용 낙하, 금지 사건과 안착을 판정한다. 제어기에는 정답을 반환하지 않는다. | 2단계 이후 |
| ros2_control | ros2 하위 프레임워크 | (ros2 제공, 구현 X) |
| Simulation Environment Manager | 시뮬레이션 환경 관리자. 초기화, 물체 배치, 환경 준비 확인, 무조코 제어의 기능 제공 | (생략) |
| Virtual Camera | 고정 2대와 손목 1대의 작업 영상에서 정답 표식을 제외한다. | (생략) |
| MuJoCo Hardware Plugin | MuJoCo와 ros2_control 사이에서 관절 상태를 읽고 제어 명령을 적용한다. | 기존 `mujoco_ros2_control/MujocoSystemInterface` 설정 |
| MuJoCo | 무조코. 시뮬레이션툴. | (ros2에서 mujoco_ros2_control에서  MuJoCo 기본 Viewer을 제공. 구현X) | 
| Real Environment Manager | 실제 물리 환경 관리자. 어떤 기능 제공해야할지 미정. | (생략) |
| Camera Driver | Camera Interface의 메서드들을 물리 카메라를 이용하여 구현한 구현체. | (생략) |
| Real Hardware Plugin | ros2_control 요구사항을 만족하는 Hardware Plugin. mycobot 280기준으로는 제공되는 것이 없어 pymycobot을(https://github.com/elephantrobotics/pymycobot) 이용하여 구현 필요. | (생략) |

### 회차 경계

본시험 10쌍의 위치는 환경 초기화에만 사용한다. 작업 계획에는 추정된 장애물과 목표만 전달한다. 입력이 무효이면 [상태별 보류 기준](behavior.md#관측-유효성)을 적용한다. 독립 검증기는 영상 갱신과 무관하게 매 물리 스텝을 살핀다. 정상 복귀 뒤 관측 창이 남으면 시험 측에서만 결과 확정을 기다린다.

### WBS 5 실행 경계

런처는 [배치 생성기](../src/multi_ppp_application/multi_ppp_application/layout_generator.py)로 예정 좌표와 실행용 v0 키프레임을 생성한다. 물리 상태는 기존 `mujoco_ros2_control` 프로세스 한 곳에서 갱신한다. [회차 노드](../src/multi_ppp_application/multi_ppp_application/episode_manager_node.py)가 현재 ID를 선택하면 [시뮬레이션 환경](../src/multi_ppp_application/multi_ppp_application/simulation_environment.py)이 다음 순서로 준비한다.

1. 관절 상태 발행기와 팔·그리퍼 제어기의 활성화를 확인하고 `SetPause`로 멈춘 뒤 `ResetWorld`로 해당 키프레임을 복원한다.
2. [StandbyMonitor](../src/multi_ppp_bringup/src/standby_monitor.cpp)가 리셋 순간의 실제 상태를 복사한다. 환경이 [CheckStandby](../src/multi_ppp_interfaces/srv/CheckStandby.srv)로 리셋 세대와 좌표, 자세, 속도, 명령을 검증한다.
3. 팔 6축 대기 궤적과 그리퍼 0.15 rad 위치 명령을 각각 한 번 발행하고 `StepSimulation`으로 한 스텝 진행한다. 첫 명령을 확인한 스텝의 종료 시각을 `t_start`로 사용한다. 물리 진행을 재개하고 회차 ID만 작업 노드에 전달한다.
4. 작업 노드가 [ObserveStandby](../src/multi_ppp_interfaces/srv/ObserveStandby.srv)를 요청한다. 회차 노드의 [관측 처리](../src/multi_ppp_application/multi_ppp_application/standby_observer.py)는 팔 명령을 다시 보내지 않고 [CaptureScene](../src/multi_ppp_interfaces/srv/CaptureScene.srv)으로 실제 장면의 동일 스텝 상태를 읽는다.
5. [가상 카메라](../src/multi_ppp_application/multi_ppp_application/perception.py)는 별도 스레드에서 실행용 MJCF에 그 상태를 복원해 두 영상을 렌더링한다. 물리 적분은 하지 않는다. 검출기에는 표식을 숨긴 영상과 보정 정보만 제공한다. 작업 노드는 관절 준비 여부, 회차·세대·시각과 두 병목 목표 및 추정 오차를 받는다.
6. Task Manager는 무효 관측이면 대기하고 두 목표가 유효할 때만 S1로 전이한다. 준비 오류·인식 실패는 S11 원인을 남기고 일시정지를 요청한 뒤 추가 회차를 차단한다. 물리 정지 확인과 재개는 WBS 15에서 구현한다.

기본 런처는 `require_observation=true`와 시뮬레이션 시계를 사용한다. 별도 Action 통신 시험에서만 배치 파일 없이 두 실행기를 직접 띄워 임시 전이를 사용한다. S1 이후의 이동과 집계용 관측은 임시 구현이다. [실행 방법과 검증 결과](../unofficial-docs/wbs-5-plan.md)

### 참고 자료
[`ros2_연동_구조도.md`](ros2_연동_구조도.md)

### MuJoCo 팔 궤적 실행 연결 (6-5-3-C)

[시뮬레이터 런처](../src/multi_ppp_bringup/launch/multi_ppp_launch.py)의 `simulation_only:=true`는 자동 회차와 작업 노드를 생략한다. [MoveIt 런처](../src/multi_ppp_moveit_config/launch/move_group.launch.py)는 기본적으로 계획만 허용한다. 별도로 `allow_trajectory_execution:=true`를 지정하면 시뮬레이션 시각을 쓰고 아래 경로를 연다.

| 보낸 곳 | 받는 곳 | 내용 |
|---|---|---|
| S0 초기화 | `/arm_trajectory_controller/joint_trajectory` | 4 ms 뒤 대기 각도를 목표로 하는 팔 6축 한 점 |
| S0 초기화 | `/gripper_position_controller/commands` | 그리퍼 열림 0.15 rad |
| [ArmExecution.send](../src/multi_ppp_application/multi_ppp_application/arm_execution.py) | MoveIt의 `/execute_trajectory` | 미리 검증한 팔 6축 궤적 한 건 |
| MoveIt | `/arm_trajectory_controller/follow_joint_trajectory` | 시간에 따른 목표 각도와 실행 결과 |
| 관절 상태 발행기 | `/joint_states` | 팔과 그리퍼가 실제로 유지한 각도와 속도 |

[단독 시험](../tests/test_arm_execution.py)에서만 이 경로로 대기 궤적을 보낸다. 실행 요청은 비동기이며 ROS 액션 상태와 MoveIt 결과 코드가 모두 성공해야 한다. 실제 시간 5초가 지나면 실패를 알리고 수락된 요청의 취소를 시도한다. 취소 요청은 물리적 정지를 보증하지 않는다. 작업 노드 연결은 6-5-4에서 진행한다.
