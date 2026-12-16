# 시스템·소프트웨어 구조

## 아키텍처와 데이터 흐름
### 아키텍처
![무조코_한회차_실행흐름_target-software-architecture](무조코_한회차_실행흐름_target-software-architecture.png)

### 데이터 흐름
* 위 아키텍처를 기본으로 하고, 아래 파일은 별도 파일로 분리함.
* [`MuJoco한회차_실행흐름.md`](MuJoco한회차_실행흐름.md)

## 모듈과 책임 설명
아래 파일 매핑과 의사 코드는 초안이다. MoveIt 연동을 구현하면서 실행·취소를 맡는 모듈을 확인한 뒤 파일명과 함수 시그니처를 확정한다.

| 컴포넌트명 | 책임 | 파일 매핑 |
| --- | --- | --- |
| 런처 | 전체 프로그램 실행 | multi_pick_and_place_launcher.py |
| Episode Manager | 회차 운영, environment 제어, Task Manager시작, 회차중지 감시 툴 시작, 회차 집계 | episode_manager.py |
| Episode Stop Monitor | 회차 중단 사유에 해당하는 지 감시, 감시결과에 따라 Task Manager에게 실패 신호 전달 | episode_stop_monitor.py |
| Task Manager | FSM을 관리한다. 계획을 요청하고 팔·그리퍼 액션의 목표 전송, 결과 처리, 취소를 맡는다. 액션 결과와 관측을 바탕으로 상태를 전이한다. | task_manager.py |
| Motion Planner | 목표 자세에 대한 팔의 관절 궤적을 계산해 Task Manager에 반환한다. | motion_planner.py |
| Gripper Controller | Task Manager의 그리퍼 목표를 받아 관절을 제어하고 액션 결과를 반환한다. | ros2_control 제어기 설정 |
| Environment Interface | 환경 인터페이스. | environment_interface.py |
| Camera Interface | 카메라 인터페이스. | (생략) |
| ros2_control | ros2 하위 프레임워크 | (ros2 제공, 구현 X) |
| Simulation Environment Manager | 시뮬레이션 환경 관리자. 초기화, 물체 배치, 환경 준비 확인, 무조코 제어의 기능 제공 | (생략) |
| Virtual Camera | 가상 카메라. Camera Interface 구현체. | (생략) |
| MuJoCo Hardware Plugin | MuJoCo와 ros2_control 사이에서 관절 상태를 읽고 제어 명령을 적용한다. | 기존 `mujoco_ros2_control/MujocoSystemInterface` 설정 |
| MuJoCo | 무조코. 시뮬레이션툴. | (ros2에서 mujoco_ros2_control에서  MuJoCo 기본 Viewer을 제공. 구현X) | 
| Real Environment Manager | 실제 물리 환경 관리자. 어떤 기능 제공해야할지 미정. | (생략) |
| Camera Driver | Camera Interface의 메서드들을 물리 카메라를 이용하여 구현한 구현체. | (생략) |
| Real Hardware Plugin | ros2_control 요구사항을 만족하는 Hardware Plugin. mycobot 280기준으로는 제공되는 것이 없어 pymycobot을(https://github.com/elephantrobotics/pymycobot) 이용하여 구현 필요. | (생략) |

### 참고 EpisodeManager 예상 형태(수도 코드)
```python
class EpisodeManager:

    def __init__(self, environment, task_manager):
        self.environment = environment
        self.task_manager = task_manager

    def run(self):

        for episode in range(100):

            # 1. 환경 초기화
            self.environment.reset()

            # 2. 물체 배치
            self.environment.randomize_object_pose()

            # 3. 환경 준비 확인
            if not self.environment.is_ready():
                continue

            # 4. Pick & Place 실행
            result = self.task_manager.execute()

            # 5. 회차 결과 기록
            self.record_result(episode, result)
```


### 참고 자료
[`ros2_연동_구조도.md`](ros2_연동_구조도.md)