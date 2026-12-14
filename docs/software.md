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

### 현재 MuJoCo 한 회차 실행 흐름

목표 아키텍처의 `Common`과 `Simulation`을 따라 한 회차의 설계 흐름을 펼친다. 실선은 회차 준비와 제어 데이터를, 점선은 시험 기록과 중단 신호를 나타낸다. `ros2_control`과 하드웨어 플러그인은 이 설계의 명령 연결 경로다. [D03 시험 범위](requirements.md#시험-장면과-범위) · [D06 인터페이스](architecture.md#인터페이스-요약)

```mermaid
flowchart TD
    subgraph COMMON[Common]
        EP[Episode Manager]
        ENV[Environment Interface]
        TASK["Task Manager (FSM)"]
        PER[Perception]
        PLAN["Motion Planner · 동작 실행기"]
        CTRL[ros2_control]
    end

    subgraph SIM[Simulation]
        SIMENV["Sim Environment Manager<br/>배치 적용 · 물리 스텝 관리"]
        HW[MuJoCo Hardware Plugin]
        MJ[MuJoCo]
        SAFE[회차 중단 감시]
        REC[회차 관측 집계·기록]
    end

    JUDGE[본시험 판정]

    EP -->|회차 ID·예정 배치·대기 자세| ENV
    ENV -->|시뮬레이션 초기화 요청| SIMENV
    SIMENV -->|초기 배치 적용·진행 가능한 물리 스텝 실행| MJ
    SIMENV -->|초기화 결과·병과 목표 칸 기준점| ENV
    ENV -->|초기화 결과와 작업 기준점| EP
    EP -->|회차 시작·작업 기준점·대기 자세| TASK

    TASK -->|손끝 목표와 그리퍼 요청| PLAN
    PLAN -->|관절 궤적과 그리퍼 목표| CTRL
    CTRL -->|팔·그리퍼 명령| HW
    HW -->|액추에이터 명령| MJ
    MJ -->|관절 상태| HW
    HW -->|제어기 상태 피드백| CTRL
    MJ -->|같은 스텝의 시각·자세·관절값·접촉| SIMENV
    SIMENV -->|제어 관측에 쓰는 물리 표본| PER
    PER -->|손끝 자세·파지·바닥 지지·열림| TASK

    SIMENV -. 같은 스텝의 접촉·지지·하강 근거 .-> SAFE
    TASK -. 현재 단계와 전이 시각 .-> SAFE
    SAFE -. 정상 전이 허용 또는 중단 .-> TASK
    SAFE -. 금지 사건 또는 단계 제한시간 초과 .-> SIMENV
    SAFE -. 감지 시각·사유·관측 근거 .-> REC
    SIMENV -. 시험용 물리 표본·워치독 중단 기록 .-> REC
    TASK -. 실제 해제·대기 복귀 이벤트 .-> REC
    REC -. 해제 후 1초 관측 완료 .-> TASK
    TASK -. 회차 완료 .-> EP
    SIMENV -. 회차 중단과 사유 .-> EP
    EP -. 종료 확정과 결과 저장 요청 .-> REC
    REC -. 예정된 본시험 회차의 결과와 진단 기록 .-> JUDGE
```

- **회차 준비** · `Episode Manager`가 예정 배치를 선택하고 `Environment Interface`를 통해 초기화를 요청한다. `Sim Environment Manager`가 실제 배치를 적용한 뒤 반환한 작업 기준점을 `Episode Manager`가 `Task Manager`에 전달한다.
- **관측과 제어** · `Task Manager`는 `Perception`이 제공하는 제어 관측으로 다음 동작을 결정한다. 현재 `Perception`은 같은 스텝의 MuJoCo 표본에서 손끝 자세와 접촉·지지 상태를 구성한다. 병과 목표 칸의 시작 좌표는 회차 초기화에서 제공하고, 카메라 영상은 관찰에 사용한다. 시험과 중단 감시도 같은 물리 표본을 받는다.
- **배치와 안착** · S5에서 목표 칸 바닥 지지가 확인되면 S6으로 넘어가 그리퍼 열기를 요청한다. 실제 해제 시각 `t_release`부터 회차 집계가 1초간 안착을 관측한다. 대기 복귀와 관측 완료가 모두 확인되면 회차 결과를 확정한다.
- **중단과 기록** · 현재 스텝에서 바닥 지지와 금지 접촉이 함께 검출되면 회차 중단 감시가 `Task Manager`의 정상 전이와 `Sim Environment Manager`의 다음 물리 스텝을 막는다. `Sim Environment Manager`는 첫 유효 명령을 확인하고, 이후 각 스텝 전에 워치독을 확인한다. 중단 시 사유와 물리 근거를 기록한다. 박스 벽 접촉만 발생하면 진단을 기록하고 계속한다.

회차 집계는 완료 회차의 `TrialResult`와 진단 기록을 남긴다. 본시험 집계는 중단 기록을 포함해 예정된 회차의 수행 결과를 확인하고, 기존 판정 함수에 완성된 회차 결과를 전달한다. 중단된 회차의 미측정 시간을 임의로 채우지 않는다. [동작 전이표](behavior.md#전이표) · [회차 결과 기준](architecture.md#회차-결과를-만드는-기준) · [D08 중단 규칙](architecture.md#정지-후-다음-회차)

## 모듈과 파일

파일명은 설계상 매핑 후보이며, 기존 파일과 외부 구성요소는 표에 표시했다.

| 컴포넌트명 | 책임 | 파일 매핑 |
| --- | --- | --- |
| 회차 운영 (Episode Manager) | 예정 배치를 선택해 초기화를 요청한다. 초기화 결과를 Task Manager에 전달하고, 회차 종료와 다음 회차 진행을 조율한다. | `run.py` |
| 상태 기계 (Task Manager) | 초기 기준점과 제어 관측으로 단계 전이와 동작 목표를 결정한다. 실제 해제 등의 상태 이벤트를 전달한다. | `fsm.py` |
| 이동·그리퍼 제어 | 손끝 목표를 관절 목표로 변환하고 열기·닫기 요청을 액추에이터 명령으로 바꾼다. | `motion.py` |
| 시뮬레이션 환경 관리자 (Sim Environment Manager) | MuJoCo에 초기 배치를 적용한다. 중단 신호와 워치독을 확인하고 물리 스텝 및 공통 물리 표본을 관리한다. | `mujoco_backend.py` |
| 제어 관측 (Perception) | 공통 물리 표본에서 Task Manager에 필요한 자세·파지·바닥 지지·열림 관측을 구성한다. | `observations.py` |
| 회차 중단 감시 | 현재 단계와 관측에 따라 금지 접촉·낙하·단계 제한시간 초과를 검출하고 중단 사유와 근거를 전달한다. | `safety.py` |
| 회차 관측 집계·기록 | 물리 표본과 상태 이벤트를 연결해 안착·접촉·사이클타임을 기록한다. 중단 시 사유와 관측 근거를 보존한다. | `trial_recorder.py` |
| 본시험 판정 | 완료된 회차 결과에 전체 합격 기준과 별도 시간 기준을 적용한다. | [`src/judge.py`](../src/judge.py) · 기존 |
| MuJoCo | 물리 모델과 접촉을 계산한다. | 외부 엔진 · 장면 [`scenes/v0.xml`](../scenes/v0.xml) |
| `ros2_control` | 목표 연동 구조에서 제어 주기와 하드웨어 인터페이스를 제공한다. | 외부 프레임워크 |
| 환경 인터페이스 (Environment Interface) | 회차 초기화 요청과 초기화 결과를 Episode Manager와 환경별 관리자 사이에서 전달한다. | 시뮬레이션 경로는 `mujoco_backend.py` 후보 · 실물 경로는 확장 시 결정 |
| 카메라 인터페이스 (Camera Interface) | 목표 구조에서 시뮬레이션 영상이나 실물 영상을 Perception에 전달한다. | 확장 시 결정 |
| 이동·파지 계획기 | 목표 연동 구조에서 팔의 궤적과 집게 목표를 계산한다. | MoveIt 2 및 파지 계획 코드 · 연동 시 결정 |
| 동작 실행기 | 계획된 팔 궤적과 집게 목표를 해당 ROS 2 액션으로 보낸다. | 연동 시 결정 |
| 시뮬레이션·실물 하드웨어 플러그인 | 환경별 관절 상태와 명령을 `ros2_control` 하드웨어 인터페이스에 연결한다. | 연동 시 결정 |
| 실물 환경 (Physical Environment) | 목표 구조의 로봇과 작업 환경이다. | 외부 환경 |
