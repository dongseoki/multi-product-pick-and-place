# 시스템·소프트웨어 구조

## 아키텍처와 데이터 흐름

### 목표 소프트웨어 아키텍처

**범례** · `A → B`는 A가 B를 호출하거나 B의 인터페이스에 의존한다는 뜻이다. `Simulation`과 `Real World`는 실행 환경에 따라 선택하는 구현 경로다.

```mermaid
flowchart TD
    subgraph COMMON[Common]
        A[Episode Manager]
        B[Task Manager]
        C[Perception]
        D[Motion Planner]
        E[ros2_control]
        F[Environment Interface]
        G[Camera Interface]

        A --> B
        A --> F
        B --> C
        B --> D
        C --> G
        D --> E
    end

    subgraph SIM[Simulation]
        H[Sim Environment Manager]
        I[Virtual Camera]
        J[MuJoCo Hardware Plugin]
        K[MuJoCo]
        H --> K
        I --> K
        J --> K
    end

    subgraph REAL[Real World]
        L[Real Environment Manager]
        M[Camera Driver]
        N[Real Hardware Plugin]
        O[Physical Environment]
        L --> O
        M --> O
        N --> O
    end

    F --> H
    F --> L
    G --> I
    G --> M
    E --> J
    E --> N

    style COMMON fill:#e2f0d9,stroke:#548235,color:#18391a
    style SIM fill:#dae8fc,stroke:#4472c4,color:#17345b
    style REAL fill:#ffe6cc,stroke:#d79b00,color:#663300
```

### `ros2_control` 연동 구조도

목표 구조의 제어 계층을 확대한 그림이다. 팔과 집게의 액션 목표는 **동작 실행기**가 전송한다. 계획기는 관절 궤적과 파지 목표를 계산해 동작 실행기에 전달한다.

```mermaid
flowchart TD
    subgraph APP[Application Layer]
        A[Episode Manager]
        B[Task Manager - FSM / BT]
        X[동작 실행기]
        A --> B
    end

    subgraph PLAN[Planning Layer]
        C[Motion Planner - MoveIt 2]
        D[Grasp Planner]
    end

    subgraph RC[ros2_control - 공통 제어 계층]
        E[Controller Manager]
        F[Joint Trajectory Controller]
        G[Gripper Controller]
        H[Resource Manager]
        E -->|제어 갱신| F
        E -->|제어 갱신| G
        E -->|하드웨어 읽기·쓰기 요청| H
        F <-->|"State / Command Interfaces"| H
        G <-->|"State / Command Interfaces"| H
    end

    subgraph SIM[Simulation]
        J[MuJoCo Hardware Plugin]
        K[MuJoCo API]
        L[MuJoCo Physics Engine]
        J <--> K
        K <--> L
    end

    subgraph REAL[Real World]
        M[Real Hardware Plugin]
        N[Robot SDK / Driver]
        O[Physical Robot]
        M <--> N
        N <--> O
    end

    B --> C
    B --> D
    B -->|실행할 동작| X
    C -->|계획된 관절 궤적| X
    D -->|계획된 파지 목표| X
    X -->|FollowJointTrajectory| F
    X -->|GripperCommand| G
    H -->|시뮬레이션 플러그인 로드·관리| J
    H -->|실물 플러그인 로드·관리| M

    style RC fill:#e2f0d9,stroke:#548235,color:#18391a
    style SIM fill:#dae8fc,stroke:#4472c4,color:#17345b
    style REAL fill:#ffe6cc,stroke:#d79b00,color:#663300
```

`Controller Manager`는 주기마다 `Resource Manager`를 통해 **하드웨어 상태를 읽고 → 제어기를 갱신하고 → 명령을 쓴다**. `Resource Manager`는 실행 환경의 하드웨어 플러그인을 로드하고 관리한다. `State / Command Interfaces`는 제어기가 하드웨어 상태를 읽고 명령값을 제공할 때 사용하는 계약이다. [ros2_control 공식 구조](https://control.ros.org/jazzy/doc/getting_started/getting_started.html#architecture)



### MuJoCo 한 회차 실행 흐름
![무조코_한회차_실행흐름_target-software-architecture](무조코_한회차_실행흐름_target-software-architecture.png)


| 컴포넌트명 | 책임 | 파일 매핑 |
| --- | --- | --- |
| 런처 | 전체 프로그램 실행 | multi_pick_and_place_launcher.py |
| Episode Manager | 회차 운영, environment 제어, Task Manager시작, 회차중지 감시 툴 시작, 회차 집계 | episode_manager.py |
| Episode Stop Monitor | 회차 중단 사유에 해당하는 지 감시, 감시결과에 따라 Task Manager에게 실패 신호 전달 | episode_manager.py |
| Task Manager | 작업 관리자. FSM. 판단 역할.  1.각상태를 관리한다. 2. perception 모듈로 부터 얻은 정보를 통해 상태를 스스로 전이한다. 3. 현재 상태에서 해야할 작업을 하위 컴포넌트에 지시를 내린다. | task_manager.py |
| Motion Planner | 로봇팔 움직임 계획자. moveit 같은 라이브러리 등을 활용하여 상위 요청사항을 수행하기위한 계획을 세우고, ros2_control을 통해 하드웨어 제어. | motion_planner.py |
| Gripper Controller | 그리퍼 제어자. 상위 집게 관련 요청 사항을 ros2_control 또는 기타 제어 방법을 통해 그리퍼를 제어. | motion_planner.py |
| Environment Interface | 환경 인터페이스. | environment_interface.py |
| Camera Interface | 카메라 인터페이스. | (생략) |
| ros2_control | ros2 하위 프레임워크 | (ros2 제공, 구현 X) |
| Simulation Environment Manager | 시뮬레이션 환경 관리자. 초기화, 물체 배치, 환경 준비 확인, 무조코 제어의 기능 제공 | (생략) |
| Virtual Camera | 가상 카메라. Camera Interface 구현체. | (생략) |
| MuJoCo Hardware Plugin | 무조코 하드웨어 플러그인 | (ros2에서 mujoco_ros2_control_plugins 을 제공. 구현X) |
| MuJoCo | 무조코. 시뮬레이션툴. | (ros2에서 mujoco_ros2_control에서  MuJoCo 기본 Viewer을 제공. 구현X) | 
| Real Environment Manager | 실제 물리 환경 관리자. 어떤 기능 제공해야할지 미정. | (생략) |
| Camera Driver | Camera Interface의 메서드들을 물리 카메라를 이용하여 구현한 구현체. | (생략) |
| Real Hardware Plugin | ros2_control 요구사항을 만족하는 Hardware Plugin. mycobot 280기준으로는 제공되는 것이 없어 pymycobot을(https://github.com/elephantrobotics/pymycobot) 이용하여 구현 필요. | (생략) |

### 참고 EpisodeManager 예상 형태(수도 코드)
```python
class EpisodeManager:

    def __init__(self, environment, task_manager):
        self.environment = environment
        self.task_manager = task_manager

    def run(self):

        for episode in range(100):

            # 1. 환경 초기화
            self.environment.reset()

            # 2. 물체 배치
            self.environment.randomize_object_pose()

            # 3. 환경 준비 확인
            if not self.environment.is_ready():
                continue

            # 4. Pick & Place 실행
            result = self.task_manager.execute()

            # 5. 회차 결과 기록
            self.record_result(episode, result)
```


