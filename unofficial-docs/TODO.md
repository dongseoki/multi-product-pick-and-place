# 작성일 261202 0940
* 추후로 미뤄둔것.
    * v0.xml의 디테일한 해석 -> 당장은 그림이랑 매핑시켜서 해석 가능하니 일단 이대로 5일차작업 진행.
       * 큰 그림알고 있어 이슈 없을것으로 판단
    * check_v0_scene.py 
       * 동일사유.
    * `check_v0_layout.py --corners`에서 작업 영역 경계 배치 16개 조합의 도달성 실패를 해결한다.
       * 현재 기준 배치 포함 17개 중 4개 경로만 통과한다. 실패 8개는 투입 병이 +X 쪽 경계에 있을 때 접근 시작 자세의 역기구학이 수렴하지 않고, 나머지 5개는 투입 병이 그 외 경계에 있을 때 이송 자세에서 수렴하지 않는다.
       * 이송·접근 자세와 그리퍼 방향, 우회 경로를 검토해 예정된 배치 범위의 모든 후보에서 경로를 찾도록 수정한다.
       * `uv run --locked python scripts/check_v0_layout.py --corners`로 17개 경로의 통과 여부를 재검증하고, 실패가 남으면 원인과 지원 범위를 기록한다.
    * `scripts/check_v0_layout.py`의 `check_observer`, `horizontal_bound`에 대해서 이해하기.
       * check_observer 이후의 모든 코드 재확인필요.
    * `episode_runner.py`, `task_runner.py`를 각 ROS 2 노드 파일의 `main()`으로 통합할지 검토한다.
       * 현재 두 Runner는 각각 노드 하나만 초기화하고 실행한다. Node 파일에 실행 진입점을 두면 파일과 조립 계층을 줄일 수 있다.
       * 실행 파일 이름과 `ros2 run` 명령을 유지할 필요, 노드 초기화·종료 책임, launch 실행과 단위시험 영향 범위를 확인한다.
       * 통합하기로 결정하면 `episode_manager_node.py`, `task_manager_node.py`에 `main()`을 추가하고 `setup.py` 진입점과 launch 구성을 갱신한다. ROS 2 빌드, 전체 테스트, 서버 독립 유지 및 10회 Action 실행을 재검증한다.
# 작성일 261230
* 추후.
  * software.md의 아키텍처 최종본을 만족시키도록 개발했는지 확인 필요.(ex camera interface 없이 virtual camera를 사용하는것이 확인됨.) 
  * 클래스에 선언된 변수(인스턴스 변수, dataclass 필드, C++ 멤버 변수)에도 이해하기 쉬운 한국어 주석을 단다.
    * 이유: 함수에는 설명이 있지만, 변수는 이름과 타입만으로 무엇을 담고 왜 보관하는지 알기 어렵다.
    * 적을 내용: 담는 값의 뜻, 필요한 이유, 단위와 기준 좌표계, `예:` 값. 값이 바뀌는 변수는 언제 바뀌는지도 적는다.
    * 이름만으로 충분히 알 수 있는 변수에는 이름을 되풀이하는 주석을 달지 않는다. dataclass는 기존처럼 docstring의 `Attributes:`에 적는다.
    * 진행 순서: AGENTS.md에 규칙을 먼저 추가하고 `src/calibration.py`에 시범 적용한 뒤 나머지 클래스로 넓힌다. 주석만 바꾸고 실행 코드가 같은지 비교한다.
    * 예시: `src/calibration.py`의 `Calibration.__init__`

      Before

      ```python
      self._model: mj.MjModel = model
      # 촬영 순간의 손목 자세를 다시 계산할 때 쓰는 별도의 상태다.
      self._kinematics: mj.MjData = mj.MjData(model)
      self._qpos_indices: np.ndarray = model.jnt_qposadr[robot_joint_ids(model)]
      mj.mj_kinematics(model, self._kinematics)
      self._mounts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
      ```

      After

      ```python
      # 로봇과 카메라의 구조(부품 크기, 연결 관계)가 담긴 MuJoCo 모델. 읽기만 한다.
      self._model: mj.MjModel = model
      # 관절 각도를 넣어 손목의 위치와 방향을 계산하는 전용 계산판.
      # 실제 시뮬레이션 상태를 건드리지 않으려고 따로 둔다. 손목 영상을 처리할 때마다 값이 바뀐다.
      self._kinematics: mj.MjData = mj.MjData(model)
      # 전체 위치 배열(qpos)에서 로봇 관절 각도가 들어 있는 칸 번호.
      # 병의 위치도 같은 배열에 있어 로봇 관절만 골라 넣을 때 쓴다.
      # 예: v0에서는 `[0, 1, ..., 11]`(12칸)이다.
      self._qpos_indices: np.ndarray = model.jnt_qposadr[robot_joint_ids(model)]
      mj.mj_kinematics(model, self._kinematics)
      # 카메라 이름으로 찾는 (위치(m), 3×3 회전 행렬). 처음에 한 번 채운다.
      # 고정 카메라는 로봇 베이스 기준, 손목 카메라는 움직이는 그리퍼 기준이다.
      # 예: `self._mounts["wrist_view"][0]`은 `[0, 0.016, 0.112]`다.
      self._mounts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
      ```
# 작성일 270101
* 놓인 병이 칸 중앙에서 치우치면 박스 인식을 거부하는 문제
  * 현상: 병 3개를 같은 방향으로 1 mm 옮기면 추정 오차 2.47 mm로 한도 2 mm를 넘고, 2 mm부터는 벽 경계를 찾지 못한다. 병마다 무작위로 옮기면 반경 2 mm에서 31/40, 4 mm에서 11/40, 7 mm에서 3/40만 인식했다. 인식한 경우의 박스 위치 오차는 최대 0.38 mm였다.
  * 추정 원인: `_refine_box_center`가 뚜껑 위치로 박스 중심을 예측하고 그 주변 ±2 mm에서만 벽을 찾는다.
  * v0는 병을 항상 칸 중앙에 놓아서 지금 시험에는 영향이 없다. 실물이나 치우친 배치를 시험하기 전에 고친다.
