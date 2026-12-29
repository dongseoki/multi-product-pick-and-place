# 설계-구현 대응표

| 회차/단계 | 담당 노드 | 구현 파일 | 함수/클래스 | 완료 조건 | 상태 |
|---|---|---|---|---|---|
| S0–S10 순차 진행 | task_manager | `src/multi_ppp_application/multi_ppp_application/task_manager.py` | `TaskManager.step`, `NEXT_STATE` | S10 도달 | 부분 구현. 조건 판정 없이 순차 전이 |
| Goal 요청·회차 반복 | episode_manager | `episode_manager_node.py`, `episode_manager.py` | `_send_task_goal`, `_on_result`, `finish_episode` | Action 성공 및 유효 임시 관측 | 부분 구현. `TEMPORARY_OBSERVATION` 사용 |
| Action 거절 | task_manager | `task_manager_node.py` | `on_goal` | busy 아님, episode_id != 0 | 구현 |
| timeout/취소 | episode_manager | `episode_manager_node.py` | `_check_timeout`, `cancel_task`, `_on_result` | 취소 최종 상태 확인 | 구현. 미확정/실패 시 배치 중단 |
| S11 중단 감시 | 미확인 | — | — | 안전 조건 감지 및 정지 기록 | 미구현으로 확인 |
| S12 다음 회차 결정 | episode_manager | `episode_manager.py` | `decide_next_state` | 회차 기록 확인 후 S0 또는 S13 선택 | 구현 |
| S13 본시험 판정 | episode_manager | `episode_manager.py`, `judge.py` | `finalize_batch` | 전체 판정과 회차별 진단 저장 | [임시 관측으로 검증](wbs-4-s13.html) |
| Perception·Motion Planner | 후속 설계 | — | — | 관측 및 궤적 생성 | 설계에만 존재 |
