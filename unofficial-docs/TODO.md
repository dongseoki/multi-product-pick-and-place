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