# 시스템·소프트웨어 구조 예시 — 로봇 A · 음료 진열 로봇팔

> 03 Design ⑦⑨ · D06 갱신 · 작성 박(개발) · 검토 팀 전원 · 상태 검토 · v1.0
>
> 「팀프로젝트 9일차 구조 설계와 개발 기준」 10쪽의 로봇 A 예시를 바탕으로 정리했다. 모듈과 장면 경로는 강의 예시의 설정이다.

## 데이터 흐름

`box_cam` 영상 → 병 인식 → 상태 기계 → 역기구학 → 관절 명령 → MuJoCo 물리 스텝(`mj_step`) → 관절 각도와 접촉 관측 → 상태 기계

안전 모듈은 제어 주기마다 손끝의 작업 영역을 확인한다. 기록 모듈은 이벤트가 발생할 때 로그를 남긴다.

## 모듈과 파일

| 모듈 | 파일과 함수 | 입력 → 출력 | 근거 문서 |
| --- | --- | --- | --- |
| 인식 | `perception.py` · `find_bottles(rgb)` | RGB 영상 → 병별 색과 위치 `[(색, x, y, z)]`(m) | `sensors.md` |
| 역기구학 | `ik.py` · `solve(target)` | 손끝 목표 위치(m) → 관절 각도(rad) 또는 해를 찾지 못하면 `None` | `mechanism.md` |
| 이동 | `motion.py` · `step_to(q, max_speed)` | 목표 관절 각도(rad), 속도 상한 → 목표 도착 여부 | `drive.md` |
| 집게 | `gripper.py` · `grasp()`, `release()`, `holding()` | 집기·해제 명령을 처리하고, `holding()`으로 접촉 여부를 확인 | `sensors.md` |
| 상태 기계 | `fsm.py` · `Fsm.step(obs)` | 관측 → 동작 명령과 상태 이름 | `behavior.md` |
| 안전 | `safety.py` · `in_workspace(tip)` | 손끝 위치(m) → 작업 영역 내부 여부 | `risk.md` |
| 기록·판정 | `logger.py` · `log(event)`, `judge.py` | 이벤트 기록과 판정 → JSON 줄과 `results.csv` | `requirements.md` |

## 작성 순서와 규칙

- 팀이 파일·함수 이름과 입력·출력을 정한다. QA가 구현 전에 테스트를 작성하고, 10일차에 에이전트가 함수 본문을 구현한다. 개발 담당이 구현 결과를 검토한다.
- 모듈은 표에 정의한 입출력을 통해 데이터를 주고받는다. 기본 단위는 m, rad, s이며 함수의 docstring에 단위를 적는다.
- 공통 장면은 `scene/shelf.xml`을 사용한다.

시험 사례와 개발 일정은 [시험 목록 예시](test_example.md)와 [상세 WBS 예시](wbs_example.md)에 있다.
