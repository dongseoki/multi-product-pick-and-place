# 시스템·소프트웨어 구조

## 아키텍처와 데이터 흐름
### 아키텍처
![무조코_한회차_실행흐름_target-software-architecture](무조코_한회차_실행흐름_target-software-architecture.png)

```mermaid
flowchart LR
    subgraph COMMON[공통 소프트웨어]
        Launcher[ROS 2 Launch<br/>multi_ppp_launch.py] --> Runner[Episode Runner<br/>episode_runner.py]
        Runner --> Episode[Episode Manager<br/>episode_manager.py]
        Episode --> Task[Task Manager<br/>FSM, task_manager.py]
        Stop[Episode Stop Monitor] --> Task
        Task --> Perception[Perception]
        Task --> Planner[Motion Planner]
        Episode --> EnvInterface[Environment Interface]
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
    Task --> Control
    Perception --> SimPlugin
    Perception --> RealPlugin
```

화살표는 호출 또는 인터페이스 의존 방향을 나타낸다. Simulation과 Real World 중 하나를 실행 환경으로 선택한다.

### 데이터 흐름
* 위 아키텍처를 기본으로 하고, 아래 파일은 별도 파일로 분리함.
* [`MuJoco한회차_실행흐름.md`](MuJoco한회차_실행흐름.md)

## 모듈과 책임 설명
아래 파일 매핑과 의사 코드는 초안이다. MoveIt 연동을 구현하면서 실행·취소를 맡는 모듈을 확인한 뒤 파일명과 함수 시그니처를 확정한다.

| 컴포넌트명 | 책임 | 파일 매핑 |
| --- | --- | --- |
| 런처 | 전체 프로그램 실행 | multi_pick_and_place_launcher.py |
| Episode Manager | 회차 운영, environment 제어, Task Manager시작, 회차중지 감시 툴 시작, 회차 집계 | episode_manager.py |
| Episode Stop Monitor | 회차 중단 사유에 해당하는 지 감시, 중단 요청을 Episode Manager에 전달해 정상 명령을 차단한다. | episode_stop_monitor.py |
| Task Manager | FSM을 관리한다. 계획을 요청하고 팔·그리퍼 액션의 목표 전송, 결과 처리, 취소를 맡는다. 액션 결과와 유효한 I-06 추정·관절 정보를 바탕으로 상태를 전이한다. | task_manager.py |
| Motion Planner | 목표 자세에 대한 팔의 관절 궤적을 계산해 Task Manager에 반환한다. | motion_planner.py |
| Gripper Controller | Task Manager의 그리퍼 목표를 받아 관절을 제어하고 액션 결과를 반환한다. | ros2_control 제어기 설정 |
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

여기서 정의하는 것은 연동 계약이다. Episode Manager·런처·Application 패키지 설정 구현은 별도 작업으로 유지한다.

### 참고 자료
[`ros2_연동_구조도.md`](ros2_연동_구조도.md)
