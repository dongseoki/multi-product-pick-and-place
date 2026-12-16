### MuJoCo 한 회차 실행 흐름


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