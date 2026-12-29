# WBS 2번 작업 계획과 결과 — S10 회차 결과 확정

[상세 WBS](../docs/wbs.md#상세-wbs) · 이동석 · 예상 2시간 · 완료 2026-12-28 20:36 KST

임시 관측이 끝난 회차마다 판정용 결과와 진단을 한 번씩 저장한다. S10에 도달한 회차도 안착에 실패할 수 있으므로 `seated`는 관측값을 그대로 쓴다.

## 구현 범위

- [EpisodeManager](../src/multi_ppp_application/multi_ppp_application/episode_manager.py)의 `finish_episode()`에서 현재 활성 회차 ID와 S10 여부를 확인한다. 시험 측에서 임시 관측값과 시작·복귀 시각을 제공한다.
- [TrialResult](../src/multi_ppp_application/multi_ppp_application/trial_result.py)에 인쇄면 접촉, 금지 낙하, 안착, 기존 병 접촉 여부를 담고, `elapsed_s`는 시뮬레이션 시각 `t_standby - t_start`로 계산한다.
- 회차 ID를 키로 삼아 한 배치 동안 메모리에 결과와 진단을 한 쌍으로 보관한다. 진단에는 회차 ID, 종료 사유, 박스 벽 접촉 여부, 최초 실패 시각과 근거를 남긴다. 두 기록을 저장한 뒤에만 회차를 종료한다.

다음 회차 선택은 3번, 10회 합격 판정은 4번, 실제 관측 연동은 14번, 중단 진단 저장은 15번에서 다룬다.

## 완료 기준

[회차 관리자 단위시험](../tests/test_episode_manager.py)에서 다음 사례를 확인한다.

| 입력 | 기대 결과 |
| --- | --- |
| 시작 2.0초, 대기 복귀 6.5초, 안착 성공 | 결과 1건과 진단 1건을 같은 ID로 저장하고 `elapsed_s`는 4.5초로 기록한다. |
| S10 도달, 안착 실패, 박스 벽 접촉 있음 | 결과에 `seated=False`를 보존하고 벽 접촉은 진단에만 기록한다. |
| 같은 회차를 두 번 완료 요청 | 첫 기록을 유지하고 두 번째 요청은 거절한다. |
| 잘못된 ID, S10 이외 상태, 중단 후 도착한 결과, 복귀 시각 누락 | 정상 완료 기록을 추가하지 않는다. |
| 임시 회차 1~10을 연속 완료 | 서로 다른 ID 10개에 결과와 진단이 각각 한 건씩 남는다. |

[S10 전이 조건](../docs/behavior.md#전이표) · [결과와 진단 형식](../docs/architecture.md#i-09-trialresult-및-진단-로그)

## 구현 및 시험 결과

[회차 노드](../src/multi_ppp_application/multi_ppp_application/episode_manager_node.py)는 액션 성공 시 임시 관측값을 전달한다. 시작 2.0초와 복귀 6.5초는 고정 시험 입력이다. 회차 실행기가 종료되기 전까지 `manager.records[episode_id]`의 `trial_result`와 `diagnostic_log`에서 두 기록을 확인할 수 있다.

- 회차 관리자 단위시험 10건이 통과했다. 회차마다 복귀 시각을 다르게 지정해 ID 1~10에 각 회차의 시간과 진단이 한 쌍씩 남는지 확인했다. 중복 요청에 다른 관측값을 넣어도 최초 기록이 유지됐다.
- 판정, 해제·안착, 로깅, 작업 관리자 시험을 포함해 Python 시험 총 52건이 통과했다.
- Docker의 ROS 2 Jazzy 환경에서 패키지를 빌드하고 [런처 통합시험](../tests/test_episode_runner.py)을 실행했다. 화면 없이 임시 10회를 마친 뒤 같은 작업 서버에서 다시 10회를 실행해 두 배치의 시작·전이·종료 로그 순서를 확인했다.
