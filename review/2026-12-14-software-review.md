# 소프트웨어 구조도 검토

## 범위와 결론

파일과 함수 표를 작성하기 전 단계의 [`software.md`](../docs/software.md)를 검토했다. 첫 그림은 공통 로직과 시뮬레이션·실물 구현의 경계를 논의하기에 좋은 출발점이다. 문서 제목은 **목표 소프트웨어 아키텍처(컴포넌트 구성도)**가 적합하다. 두 번째 그림은 **`ros2_control` 연동 구조도**에 해당한다. 상자마다 책임과 연결을 표현하는 컴포넌트 관점으로 읽을 수 있으며, “화살표가 어떤 관계를 나타내는가”를 명시하면 파일 매핑에 쓰기 쉬워진다. [C4 컴포넌트 다이어그램](https://c4model.com/diagrams/component)

## 주요 지적

### 1. 현재 회차에 필요한 경로가 목표 구조도에서 빠져 있다

`Common`에 있는 `Perception`과 카메라 연결은 장기 확장 방향을 보여 준다. 현 D03은 병·목표 칸 기준점을 회차 초기화에서 공급하며 영상 인식과 실물 검증은 범위 밖이다. 개발 환경에는 ROS 2 연동이 명시되어 있으므로, ROS 2를 통해 지금 구현할 연결과 `MoveIt 2`·하드웨어 플러그인·카메라 등 추가 도입 후보를 각각 표시하면 된다. 두 그림을 유지하고 **현재 MuJoCo 한 회차의 구현 흐름**을 별도로 보이는 것이 적절하다. [현재 그림](../docs/software.md#최종-아키텍처) · [D03 시험 범위](../docs/requirements.md#시험-장면과-범위) · [개발 환경](../docs/env.md)

현재 회차 흐름에는 최소한 다음 연결이 필요하다.

- 회차 초기화 → MuJoCo에 배치 적용, FSM에 병·목표 칸 기준점 전달.
- FSM → 이동·그리퍼 제어 → 관절 명령 → MuJoCo → 같은 스텝의 자세·접촉 → 관측 처리 → FSM에 제어 관측 반환.
- 관측 처리와 FSM의 실제 해제 이벤트 → 회차 집계 → 판정. 금지 사건은 근거를 보존하고 다음 물리 스텝 전에 회차 실행을 중단할 수 있도록 연결한다.

예를 들어 S5에서 목표 칸 바닥 지지가 확인되면 열기를 요청하고, S6에서 실제 해제된 시각을 기록해 1초 안착 관측을 시작한다. 바닥 지지와 금지 접촉이 같이 검출되면 중단이 먼저다. 이 사례의 데이터를 그림에서 출발점부터 소비자까지 따라갈 수 있어야 한다. 실물 쪽은 동일한 이름의 제어 관측을 제공하더라도 관측 가능 여부와 근거가 달라질 수 있다. MuJoCo 기준값에 의존하는 시험·중단 경로의 적용 범위를 Simulation으로 표시한다. [D06 인터페이스](../docs/architecture.md#인터페이스-요약) · [D08 안전 개념](../docs/architecture.md#d08-안전-개념) · [전이표](../docs/behavior.md#전이표) · [실물 관측 후보](../docs/sensors.md#기능별-감지)

### 2. 화살표의 의미와 실행 책임을 명시한다

`Perception → Camera Interface`는 카메라 읽기 요청이나 코드 의존성으로 해석할 수 있다. 영상 자체의 흐름을 그릴 때는 `Camera Interface → Perception`이며, 인식 결과는 `Perception → Task Manager`로 돌아온다. 따라서 첫 그림의 화살표가 의존관계라면 범례에 적고, 현재 회차의 데이터 흐름에서는 화살표에 배치·명령·자세·접촉·이벤트 등의 이름을 붙인다. 시뮬레이션과 실물 연결에는 회차 실행 시 어떤 구현을 선택하는지도 표시한다. `Episode Manager`는 배치·회차 시작/종료·기록, `Task Manager`는 현재 동작 단계와 다음 명령을 맡는 구분이 자연스럽다. [현재 그림](../docs/software.md#최종-아키텍처) · [회차 초기화와 상태 기계](../docs/architecture.md#모듈별-역할-언제-어디서-무엇을-하는가)

두 번째 그림에서 `State / Command Interfaces`는 하드웨어 상태를 읽고 명령을 쓰는 계약이다. 별도 실행 주체처럼 보일 수 있으므로 `Controller Manager`의 읽기·제어 갱신·쓰기 주기와 `Resource Manager`가 하드웨어 플러그인을 관리하는 관계를 표시한다. `FollowJointTrajectory`와 `GripperCommand` 화살표에는 목표를 실제로 전송하는 주체를 명시한다. 예를 들어 파지 계획 모듈이 파지 자세나 열림 목표만 계산한다면, 그 결과를 받아 액션을 호출하는 실행 측을 따로 표시한다. MuJoCo 물리 스텝을 진행하는 주체와 팁 자세·병 접촉을 읽는 관측 경로도 명시해야 같은 스텝의 중단 판단을 추적할 수 있다. [두 번째 그림](../docs/software.md#ros2-control-세부-구현-참고용-아키텍처) · [ros2_control 공식 구조](https://control.ros.org/jazzy/doc/getting_started/getting_started.html#architecture)

### 3. 컴포넌트 책임을 먼저 정하고 파일에 매핑한다

그림의 **상자**는 구성요소를 뜻한다. Python **모듈**은 이 프로젝트에서 보통 `.py` 파일 단위이고, **패키지**는 여러 모듈을 계층적으로 묶을 때 쓰는 단위다. **ROS 2 노드**는 실행 중 ROS 그래프에서 통신하는 단위다. 예를 들어 실행 노드가 `fsm.py`의 FSM과 `judge.py`의 판정 함수를 호출하는 구성이 가능하다. 하드웨어 플러그인은 `ros2_control`에 로드되는 구성요소, `MuJoCo`는 외부 엔진, `Physical Environment`는 외부 환경이다. 9일차 PDF 8쪽의 파일 단위 매핑은 직접 구현할 작은 책임을 표로 내리는 기준으로 적용할 수 있다. [Python 모듈과 패키지](https://docs.python.org/3/tutorial/modules.html) · [ROS 2 노드](https://raw.githubusercontent.com/ros2/ros2_documentation/jazzy/source/Concepts/Basic/About-Nodes.rst) · [강의 구조서 예시](../docs/software_example.md)

| 현재 구현에서 구분할 책임 | 파일 매핑 예시 |
| --- | --- |
| 회차 운영과 물리 루프 조율 | `run.py` |
| 상태 전이와 동작 명령 결정 | `fsm.py` |
| 이동·그리퍼 명령 계산 | `motion.py` |
| MuJoCo 배치 적용, 명령 반영, 물리 스텝과 표본 읽기 | `mujoco_backend.py` |
| 같은 스텝의 제어·시험 관측 구성 | `observations.py` |
| 중단 조건 평가와 회차 관측 집계 | `safety.py`, `trial_recorder.py` |
| 본시험 합격 여부 판정 | 기존 `src/judge.py` |

위 이름은 매핑 예시다. 예를 들어 `Environment Interface`를 위해 빈 파일을 먼저 만들기보다, 초기 배치와 물리 스텝의 주체 및 입력·출력을 먼저 정하면 인터페이스를 어느 파일이 소유할지 결정할 수 있다. 평가 기준의 핵심은 파일 수보다 FSM을 합성 관측으로, 판정을 회차 기록으로 각각 시험할 수 있는지다. [기존 판정 함수](../src/judge.py) · [9일차 작업 계획](../docs/9일차_작업_계획.md)

## 검증과 남은 확인

`software.md`의 두 그림, 9일차 PDF 8~10쪽, D03 범위, D06 인터페이스, D08 중단 규칙을 대조했다. 실제 ROS 연결이나 MuJoCo 회차는 실행하지 않았다. 파일 표를 채우기 전에 S5→S6의 정상 전이와 같은 스텝에 금지 접촉이 함께 생기는 분기를 그림에서 추적하면, 현재 구현 흐름에 필요한 연결을 확인할 수 있다.
