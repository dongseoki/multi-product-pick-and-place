# WBS 3번 작업 계획과 결과 — S12 다음 회차 결정

[상세 WBS](../docs/wbs.md#상세-wbs) · 이동석 · 예상 1시간 · 완료 2026-12-29 15:09 KST

[동작 설계의 전이표](../docs/behavior.md#전이표)와 [F-18](../docs/functions.md#흐름)에 따라 S10에서 결과와 진단을 저장한 뒤 다음 예정 배치를 결정한다. 안착에 실패해도 저장된 회차는 한 번 처리한 것으로 센다.

## 구현

- [EpisodeManager](../src/multi_ppp_application/multi_ppp_application/episode_manager.py)의 `decide_next_state()`는 저장된 회차 ID 집합이 1부터 현재 ID까지의 집합과 일치하는지 확인한다. 시작 전, 실행 중, 배치 중단 상태이거나 기록이 누락·추가된 경우 판단을 거부한다.
- 현재 ID가 `episode_count`와 같으면 S13, 다음 예정 배치가 남아 있으면 S0을 반환한다. 이때 기록과 ID는 유지한다. 다음 ID 발급은 `start_episode()`가 담당한다.
- [회차 노드](../src/multi_ppp_application/multi_ppp_application/episode_manager_node.py)의 `_on_result()`는 저장 성공 후 S10 → S12를 기록한다. `_advance_after_episode()`는 완료한 회차 ID로 분기를 기록하고 다음 Goal을 보내거나 S13 진입 후 실행기를 종료한다. 판단 오류가 발생하면 `_fail()`로 배치를 중단한다.

예정 배치는 순차 ID로 구분한다. S13 본시험 판정은 WBS 4, 실제 좌표 적용은 WBS 5, 정지 확인과 중단 기록 저장 후 S11 → S12 전이는 WBS 15에서 구현한다.

S0~S13 상태는 공통 `BehaviorState` enum으로 관리한다. `TaskManager`와 `EpisodeManager`는 같은 상태 타입을 사용하고, ExecuteTask와 전이 로그에는 enum의 문자열 값을 유지한다.

## 시험 결과

[회차 관리자 시험](../tests/test_episode_manager.py) 17건이 통과했다. 한 회차만 예정된 경우, 안착 실패, 반복 조회, 기록 불일치, 중단 상태를 확인했다. 별도로 ROS 2 노드에서 저장된 1회차 기록을 삭제한 뒤 S12 판단을 요청하자 다음 Goal 없이 종료 코드 1로 중단했다.

Docker의 ROS 2 Jazzy에서 패키지 3개를 빌드하고 [런처 통합시험](../tests/test_episode_runner.py) 6건을 통과했다. 화면 없이 임시 10회를 실행하고 같은 작업 서버로 다시 10회를 실행했다. 각 실행의 전이 순서와 횟수는 다음과 같다.

| 확인 항목 | 10회 실행당 횟수 |
| --- | ---: |
| S10 → S12 | 10 |
| S12 → S0 | 9 |
| S12 → S13 | 1 |
| 11회차 시작 | 0 |

별도로 `episode_count=2`에서 2회차 직후 S13 진입을 확인했다. 서버 유실과 취소 시에는 S12에 진입하지 않았다. 위 결과는 임시 관측을 사용한 전이 시험이며 본시험 집계에서 제외한다.
