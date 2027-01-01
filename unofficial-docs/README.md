# 개인 작업 문서 모음

WBS 작업 기록, 개념 설명, 시각화 자료를 모은 폴더다. 확정된 공식 산출물은 [`docs/`](../docs/)에 있다.

**바로 이동**: [WBS 작업 기록](#wbs-작업-기록) · [개념 설명](#개념-설명) · [작업 방식과 코드 이해](#작업-방식과-코드-이해) · [카메라 도입 계획](#카메라-도입-계획) · [시각화 자료](#시각화-자료)

## WBS 작업 기록

전체 작업 목록은 [상세 WBS](../docs/wbs.md)에서 확인한다.

| WBS | 문서 | 관련 자료 |
|---|---|---|
| 1 | [모듈 초기화 및 회차 실행 골격](wbs-1-implementation-stages.md) | [단계 2 회차 실행 로그](wbs-1-stage-2-episodes.txt) · [단계 3 설명 HTML 원본](wbs-1-stage-3.src.html) |
| 2 | [S10 회차 결과 확정](wbs-2-plan.md) | |
| 3 | [S12 다음 회차 결정](wbs-3-plan.md) | |
| 4 | [S13 본시험 판정·기록](wbs-4-plan.md) | [판정 시각화](visualizations/wbs-4-s13.html) |
| 5 | [S0 초기화·대기 설계와 시험 기록](wbs-5-plan.md) | [5-1~5-3 파일 호출 관계](wbs-5-1-to-5-3-call-flow.md) · [시드 42 배치표](wbs-5-seed-42.csv) |
| 6 | [S1 병목 근처 접근 작업 순서와 협업 기록](wbs-6-plan.md) | [AI 협업 루프](AI_협업_루프.md) |

## 개념 설명

| 문서 | 다루는 질문 |
|---|---|
| [수평 오차](horizontal_error.md) | 수평 오차는 무엇이고 어떻게 계산할까? |
| [`unproject_to_z_plane()`](on_plane.md) | 사진 속 한 점을 어떻게 로봇 좌표로 바꿀까? |
| [`projected_bottom_xy_bounds()`](bottom_bounds.md) | 병 밑면의 네 끝을 어떻게 구할까? |

## 작업 방식과 코드 이해

| 문서 | 내용 |
|---|---|
| [인수인계](인수인계.md) | 현재 진행 상태, 다음 작업, 실행 환경과 주의점 |
| [AI 협업 루프](AI_협업_루프.md) | AI와 함께 설계·구현·검증하는 7단계 작업 방식 |
| [WBS 일정 및 협업 루프 피드백](wbs-일정-및-협업루프-피드백.md) | 남은 WBS 소요시간, 설계 병목, 화요일 발표 전략과 협업 루프 조정안 |
| [소스코드 이해도 체크표](소스코드_이해도_체크표.md) | 파일·클래스·함수를 스스로 설명할 수 있는지 점검 |
| [함수명 검토 보고서](함수명_검토_보고서.md) | 오해하기 쉬운 함수명과 개선 제안 |
| [TODO](TODO.md) | 나중으로 미뤄 둔 작업 |

## 카메라 도입 계획

- [RGB 카메라 도입 단계별 작업](RGB_카메라도입_단계별_작업.md): RGB 영상으로 집기부터 후퇴까지 수행하기 위한 8단계 계획

## 시각화 자료

HTML은 저장소를 내려받아 브라우저로 연다. GitHub에서는 소스 코드로 표시된다. 처음이라면 [개발자 가이드](visualizations/index.html)부터 본다.

| 주제 | 화면 | 원본 데이터 |
|---|---|---|
| 전체 구현 구조 | [HTML](visualizations/architecture.html) | [JSON](visualizations/architecture.json) |
| Launch 실행 흐름 | [HTML](visualizations/launch.html) | [JSON](visualizations/launch.json) |
| ExecuteTask Action 통신 | [HTML](visualizations/action.html) | [JSON](visualizations/action.json) |
| 회차 동작과 상태 전이 | [HTML](visualizations/behavior.html) | [JSON](visualizations/behavior.json) |

- [시각화 자료 안내](visualizations/README.md): 사용법과 갱신 기준
- [설계-구현 대응표](visualizations/traceability.md): 단계별 담당 노드, 구현 파일, 구현 상태

`images/`에는 개념 설명 문서에 쓰인 그림이 있다.
