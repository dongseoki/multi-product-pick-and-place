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