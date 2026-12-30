# WBS 5-1~5-3 핵심 파일 간 호출 관계

[구현 기록](wbs-5-plan.md) · [기준 커밋 1b13679](https://github.com/dongseoki/multi-product-pick-and-place/commit/1b13679)

```mermaid
flowchart TD
    A["multi_ppp_launch.py<br/>런처"]

    subgraph S1["5-1 배치 생성"]
        B["layout_generator.py"]
        C["실행용 v0.xml<br/>회차별 키프레임"]
        D["layouts.csv"]
        B -->|생성| C
        B -->|저장| D
    end

    subgraph S2["5-2 환경 초기화"]
        E["episode_manager_node.py<br/>전체 실행 조정"]
        F["episode_manager.py<br/>회차 ID 관리"]
        G["simulation_environment.py<br/>환경 조작"]
        E -->|회차 시작| F
        E -->|준비 요청| G
    end

    subgraph S3["5-3 대기 상태 확인"]
        H["CheckStandby.srv"]
        I["standby_monitor.cpp"]
        J["MuJoCo"]
        H -->|검증 요청| I
        I -->|실제 상태 검사| J
    end

    K["Task Manager<br/>기존 작업 실행"]

    A -->|호출| B
    A -->|노드 실행| E
    C -->|장면 로드| J
    D -->|예정 좌표 읽기| G
    G -->|ResetWorld| J
    G -->|서비스 호출| H
    I -->|검증 결과 반환| G
    G -->|준비 완료| E
    E -->|ExecuteTask| K
```

런처는 실행 전에 배치 전체를 생성한다. 회차 노드는 매 회차에 해당 키프레임을 복원하고, 검증이 끝나면 작업 서버에 회차 ID만 보낸다.
