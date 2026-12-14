# 시스템·소프트웨어 구조

## 데이터 흐름

### 최종 아키텍처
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

### ros2 control 세부 구현 참고용 아키텍처
```mermaid
flowchart TD
    subgraph APP[Application Layer]
        A[Episode Manager]
        B[Task Manager - FSM / BT]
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
        I[State / Command Interfaces]
        E --> F
        E --> G
        E --> H
        F <--> I
        G <--> I
        H --> I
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
    C -->|FollowJointTrajectory| F
    D -->|GripperCommand| G
    I <-->|Sim| J
    I <-->|Real| M

    style RC fill:#e2f0d9,stroke:#548235,color:#18391a
    style SIM fill:#dae8fc,stroke:#4472c4,color:#17345b
    style REAL fill:#ffe6cc,stroke:#d79b00,color:#663300
```


## 모듈과 파일