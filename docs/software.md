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
        B -->|팔·그리퍼 액션| E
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

Task Manager는 Motion Planner에서 팔의 관절 궤적을 받아 팔·그리퍼 제어기의 ROS 2 액션을 직접 호출한다. 목표 수락·거절, 실행 결과와 취소 응답은 비동기로 받아 FSM에서 처리한다. v0의 열기·닫기는 Task Manager가 미리 정한 목표를 사용한다. 병 자세나 형상에 따라 파지 자세나 개구량을 계산할 필요가 생기면 그리퍼 계획의 역할을 정한다.

```mermaid
flowchart TD
    subgraph APP[Application Layer]
        A[Episode Manager]
        B[Task Manager - FSM / BT]
        A --> B
    end

    subgraph PLAN[Planning Layer]
        C[Motion Planner - MoveIt 2]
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

    B <-->|계획 요청·관절 궤적| C
    B <-->|FollowJointTrajectory 목표·취소·결과| F
    B <-->|그리퍼 액션 목표·취소·결과| G
    H -->|시뮬레이션 플러그인 로드·관리| J
    H -->|실물 플러그인 로드·관리| M

    style RC fill:#e2f0d9,stroke:#548235,color:#18391a
    style SIM fill:#dae8fc,stroke:#4472c4,color:#17345b
    style REAL fill:#ffe6cc,stroke:#d79b00,color:#663300
```

`Controller Manager`는 주기마다 `Resource Manager`를 통해 **하드웨어 상태를 읽고 → 제어기를 갱신하고 → 명령을 쓴다**. `Resource Manager`는 실행 환경의 하드웨어 플러그인을 로드하고 관리한다. `State / Command Interfaces`는 제어기가 하드웨어 상태를 읽고 명령값을 제공할 때 사용하는 계약이다. [ros2_control 공식 구조](https://control.ros.org/jazzy/doc/getting_started/getting_started.html#architecture)



### MuJoCo 한 회차 실행 흐름
![무조코_한회차_실행흐름_target-software-architecture](무조코_한회차_실행흐름_target-software-architecture.png)

```mermaid
sequenceDiagram
    participant E as Episode Manager
    participant S as Sim Environment Manager
    participant T as Task Manager
    participant P as Motion Planner
    participant R as ros2_control

    E->>S: 환경 초기화·물체 배치·준비 확인
    E->>T: 회차 시작
    loop 각 동작 단계
        opt 팔 이동 계획 필요
            T->>P: 궤적 계획 요청
            P-->>T: 관절 궤적 반환
        end
        T->>R: 팔 또는 그리퍼 액션 목표
        break 중단 사유 감지
            T->>R: 진행 중인 액션 취소 요청
            Note over S,R: ROS 콜백과 취소 처리 중 물리 스텝 진행 가능
            R-->>T: 액션 종료 확인
            T-->>E: 중단 결과
            E->>S: 물리 진행 정지·확인
            E->>E: 중단 기록 저장
        end
        R-->>T: 액션 결과
    end
    T-->>E: 정상 회차 결과
    E->>E: 정상 회차 기록 저장
```

중단 처리는 정상 상태 전이보다 우선하며 액션 실행 도중에도 시작할 수 있다. Task Manager는 동작 완료에 필요한 실제 관측과 액션 결과를 함께 확인한다. 환경 초기화와 관측의 세부 인터페이스는 시스템 구조를 따른다. [회차 인터페이스](architecture.md#인터페이스-요약) · [D08 정지 절차](architecture.md#정지-후-다음-회차)

아래 파일 매핑과 의사 코드는 초안이다. MoveIt 연동을 구현하면서 실행·취소를 맡는 모듈을 확인한 뒤 파일명과 함수 시그니처를 확정한다.

| 컴포넌트명 | 책임 | 파일 매핑 |
| --- | --- | --- |
| 런처 | 전체 프로그램 실행 | multi_pick_and_place_launcher.py |
| Episode Manager | 회차 운영, environment 제어, Task Manager시작, 회차중지 감시 툴 시작, 회차 집계 | episode_manager.py |
| Episode Stop Monitor | 회차 중단 사유에 해당하는 지 감시, 감시결과에 따라 Task Manager에게 실패 신호 전달 | episode_stop_monitor.py |
| Task Manager | FSM을 관리한다. 계획을 요청하고 팔·그리퍼 액션의 목표 전송, 결과 처리, 취소를 맡는다. 액션 결과와 관측을 바탕으로 상태를 전이한다. | task_manager.py |
| Motion Planner | 목표 자세에 대한 팔의 관절 궤적을 계산해 Task Manager에 반환한다. | motion_planner.py |
| Gripper Controller | Task Manager의 그리퍼 목표를 받아 관절을 제어하고 액션 결과를 반환한다. | ros2_control 제어기 설정 |
| Environment Interface | 환경 인터페이스. | environment_interface.py |
| Camera Interface | 카메라 인터페이스. | (생략) |
| ros2_control | ros2 하위 프레임워크 | (ros2 제공, 구현 X) |
| Simulation Environment Manager | 시뮬레이션 환경 관리자. 초기화, 물체 배치, 환경 준비 확인, 무조코 제어의 기능 제공 | (생략) |
| Virtual Camera | 가상 카메라. Camera Interface 구현체. | (생략) |
| MuJoCo Hardware Plugin | MuJoCo와 ros2_control 사이에서 관절 상태를 읽고 제어 명령을 적용한다. | 기존 `mujoco_ros2_control/MujocoSystemInterface` 설정 |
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


