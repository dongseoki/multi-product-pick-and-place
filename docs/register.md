# 1주차 산출물 목록 — 인쇄면을 보호하는 로봇팔 병목 파지

| ID | 산출물 | 실무 명칭 | 스테이지 | 작성(책임자) | 검토자 | 상태 | 버전 | 관련 요구사항 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D01 | [문제 정의서](problem.md) | Problem Statement | 01 Discovery | 이동석(PM) | 이동석(자체 검토) | 작성 | v2 | — |
| D02 | [팀 차터](charter_v2.md) | Project Charter | 01 Discovery | 이동석(PM) | 이동석(자체 검토) | 작성 | v0.1 | — |
| D03 | [요구사항 명세](requirements.md) | PRD / SRS | 02 Requirements | 이동석(PM) | 이동석(QA·운영) | 작성 | v0.1 | R-01~R-06 |
| D04 | [시험 목록](tests.md) | Traceability Matrix | 02 Requirements | 이동석(QA·운영) | 이동석(PM) | 작성 | v0.1 | R-01~R-06 |
| D05 | [상세 WBS와 개발 기준](wbs.md) | Project Plan / Risk Register | 02 Requirements | 이동석(PM) | 이동석(자체 검토) | 초안 | v0.2 | — |
| D06 | [시스템 구조](architecture.md) | System Architecture / ICD | 03 Design | 이동석(시뮬레이션) | 이동석(개발) | 작성 | v0.1 | R-01~R-06 |
| D07 | [장면 구성표](scene.md) | BOM 대응 | 03 Design | 이동석(시뮬레이션) | 이동석(PM) | 작성 | v0.2 | R-01~R-04, R-06 |
| D08 | [안전 개념](architecture.md#d08-안전-개념) | Safety Concept | 03 Design | 이동석(시뮬레이션) | 이동석(QA·운영) | 작성 | v0.1 | R-01, R-02, R-04, R-06 |
| — | [기능 분해서](functions.md) | Functional Decomposition | 03 Design | 이동석(PM) | 이동석(QA·운영) | 작성 | v0.1 | R-01~R-06 |
| — | [개념 설계서](concept.md) | Concept Design | 03 Design | 이동석(PM) | 팀 전원 | 작성 | v0.1 | R-01~R-04 |
| — | [개발 환경 명세](env.md) | Development Environment Specification | 03 Design | — | — | 작성 | — | — |

이동석이 네 역할을 겸하며, 검토자 칸의 괄호는 해당 문서를 검토할 때 맡는 역할을 나타낸다. 검토자 지정은 검토 완료를 뜻하지 않는다.

상태는 미작성 → 초안 → 작성 → 검토 → 승인 순서로 갱신한다. 초안은 후속 설계에서 근거를 보완할 문서에 사용한다. ‘—’는 문서에 명시되지 않았거나 해당하지 않는 항목을 뜻한다. D03에서 요구사항 ID를 부여하면 관련 산출물에 해당 ID를 기록하고, D04에서 대응하는 테스트 ID를 연결한다.

## 3~4일차 산출물

| 강의 차시 | 산출물 | 저장소 경로 | 상태 |
| --- | --- | --- | --- |
| 3일차 | 회차 판정 함수 | [src/judge.py](../src/judge.py) | 작성. 회차 기록을 바탕으로 성공 여부를 판정한다. |
| 3일차 | 회차 판정 테스트 | [tests/test_judge.py](../tests/test_judge.py) | 작성. 회차 판정 로직을 검증한다. |
| 4일차 | MuJoCo 장면 v0 및 스크린샷 | [scenes/v0.xml](../scenes/v0.xml) · [스크린샷](scene-v0.png) · [실행 방법과 확인 결과](scene.md#장면-v0-실행과-확인) | 작성. 병 4개의 초기 배치, 빈 목표 칸, 대기 1초 동안의 안정성 검사 결과를 기록했다. |

## 5일차 작업 사항

- **기능 분해** · D03의 R-01~R-06을 F-01~F-20에 연결했다. 정상 회차의 전이 조건과 상시 감시, 중단 분기, 본시험 판정 흐름을 정리했다.
- **개념 설계** · 고정형 myCobot 280과 Adaptive Gripper 조합을 선택한 이유를 기록했다. 현재 비교표에는 후보 1개가 등록되어 있다. 박스 정지 위치에 따른 도달 범위와 기존 병 간섭은 본시험 전에 예정 좌표 10쌍의 접근·삽입·후퇴 경로에서 확인한다.
- **개발 환경 명세** · WSL2, uv, Python 3.12.16, MuJoCo, NumPy, pytest 및 MJCF를 개발 기준으로 기록했다. 현재 MuJoCo 개발 버전은 4.1.0이다.
- **산출물 목록 갱신** · 5일차 문서 세 건을 등록했다. D06~D08의 현재 상태는 위 표에 표시했다.

## 6일차 산출물

| 산출물 | 저장소 경로 | 상태 |
| --- | --- | --- |
| 기구 설계서 | [mechanism.md](mechanism.md) | 작성. 기준 모델, 목표 자세, 치수, 도달 근거를 기록했다. |
| MuJoCo 모델 | [scenes/v0.xml](../scenes/v0.xml) · [로봇 모델 준비 스크립트](../scripts/prepare_v0_robot.py) | v0 채택. 스크립트로 `scenes/_mycobot/robot.xml`과 메시 파일을 생성한다. |
| 도달 확인 그림 | [평면 PNG](scene-v0-top-goal-ranges.png) · [측면 PNG](scene-v0-side-goal-heights.png) | 작성. XY 후보 범위와 기준점, 기준 배치의 수직 이동을 표시했다. |
| D07 장면 구성표 갱신 | [v0 기준 배치](scene.md#v0-기준-배치) · [기하 검사 결과](mechanism.md#v0-기준-배치-검사) | 작성 v0.2. 기준 좌표와 대기 자세를 장면 구성표에, 기하 검사 결과를 기구 설계서에 기록했다. |

## 7일차 산출물

| 산출물 | 저장소 경로 | 상태 |
| --- | --- | --- |
| 구동·전기 설계서 | [drive.md](drive.md) | 작성. 대표 자세의 정적 토크, J2 검산, 본체·그리퍼 및 전원 구성을 기록했다. |
| 센서 설계서 | [sensors.md](sensors.md) | 작성. v0의 제어·시험 관측, RGB 카메라 사양, 자세별 가림을 기록했다. |
| 부품 목록(BOM) | [bom.md](bom.md) | 작성. 부품 사양·수량과 MuJoCo 모델의 대응을 기록했다. |
| 확인 그림 | [정적 토크 그래프](v0-static-torque.png) · [투입부 카메라](scene-v0-pickup-view.png) · [배치부 카메라](scene-v0-packing-view.png) | [손목과 고정 시점의 자세별 RGB](sensors.md#설치와-작업-영상)를 1920 × 1080 px로 렌더링했다. |
| D07 장면 구성표 | [scene.md](scene.md#rgb-카메라-설치) | 작성 v0.4. 세 카메라의 위치·방향·화각과 확인 그림을 연결했다. |
| MuJoCo 모델 | [scenes/v0.xml](../scenes/v0.xml) | MuJoCo 4.1.0에서 장면 로드와 대기 1초 안정성 검사를 통과했다. 카메라 `pickup_view`, `packing_view`, `wrist_view`를 확인했다. |

## 8일차 산출물

| 산출물 | 저장소 경로 | 상태 |
| --- | --- | --- |
| 동작 설계서 | [behavior.md](behavior.md) | 초안 v0.3. S0의 자동 시작 시각과 RGB 목표 유효성, 상태별 전이·중단 조건을 기록했다. |
| 위험성 평가서 (D08 안전 개념 갱신) | [risk.md](risk.md) | 초안 v0.1. 시뮬레이션 위험과 설계 대책을 기록했다. 발생 가능성과 제한시간은 예비 시험에서 확인한다. |

## 9일차 산출물

| 산출물 | 저장소 경로 | 상태 |
| --- | --- | --- |
| D06 시스템·소프트웨어 구조서 | [software.md](software.md) | 아키텍처와 회차 실행 흐름을 정리했다. 파일 매핑과 의사 코드는 초안이다. |
| D04 시험 목록 | [tests.md](tests.md) | 작성 v0.1. 정상 회차와 워치독 시스템 시험을 정의했다. 단위·전이·통합·조건 시험은 해당 개발 단계에서 구체화한다. |
| D05 상세 WBS와 개발 기준 | [wbs.md](wbs.md) | 초안 v0.2. 동작 설계 v0.3에 맞춰 5·6번의 시작 시각과 인식 조건을 조정했다. [5-1~5-6 구현과 시험 기록](../unofficial-docs/wbs-5-plan.md) 및 [핵심 파일 호출 관계](../unofficial-docs/wbs-5-1-to-5-3-call-flow.md)를 연결했다. |
