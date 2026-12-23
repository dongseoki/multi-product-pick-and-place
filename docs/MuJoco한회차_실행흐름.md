### MuJoCo 한 회차 실행 흐름


```mermaid
sequenceDiagram
    participant E as Episode Manager
    participant S as Sim Environment Manager
    participant V as RGB 인식과 순기구학
    participant J as 독립 검증기
    participant T as Task Manager
    participant P as Motion Planner
    participant R as ros2_control

    E->>S: 예정된 병과 박스·칸막이 배치 적용
    E->>T: 회차 ID와 대기 자세 전달
    T->>J: 자동 시작 시각 기록
    Note over S,J: 검증기는 영상 주기와 무관하게 매 물리 스텝을 감시
    loop 각 동작 단계
        S->>V: RGB와 촬영 시각의 로봇 관절 표본
        V-->>T: 추정 목표와 오차, 유효성, 손끝 자세
        S->>J: 시험 전용 자세와 접촉
        T->>J: 상태 전이와 S7 개방 명령 시각
        opt 금지 사건 검출
            J->>E: 현재 회차 중단 요청
            E->>T: 정상 명령 차단 및 취소 지시
        end
        break 중단 사유 감지
            T->>R: 진행 중인 액션 취소 요청
            Note over S,R: ROS 콜백과 취소 처리 중 물리 스텝 진행 가능
            R-->>T: 액션 종료 확인
            T-->>E: 중단 결과
            E->>S: 물리 진행 정지·확인
            E->>E: 중단 기록 저장
        end
        alt 필요한 추정과 전이 조건 충족
            opt 팔 이동 필요
                T->>P: 추정 목표로 계획 요청
                P-->>T: 관절 궤적
            end
            T->>R: 팔 또는 그리퍼 액션 목표
            R-->>T: 액션 결과
        else 입력 무효
            T->>R: 현재 자세 유지, 제한시간 초과 시 중단
        end
    end
    T-->>E: 복귀 시각 전달
    J-->>E: 관측 종료 후 안착 결과와 진단
    E->>E: 정상 회차 기록 저장
```

중단 처리는 정상 상태 전이보다 우선하며 액션 실행 도중에도 시작할 수 있다. Task Manager는 동작 완료에 필요한 유효한 영상 추정·관절 관측과 액션 결과를 함께 확인한다. 환경 초기화와 관측의 세부 인터페이스는 시스템 구조를 따른다. [회차 인터페이스](architecture.md#인터페이스-요약) · [D08 정지 절차](architecture.md#정지-후-다음-회차)
