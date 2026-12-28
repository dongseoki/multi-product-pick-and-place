import logging

logger = logging.getLogger(__name__)


class EpisodeManager:
    """회차 ID를 부여하고 각 회차의 시작과 종료를 관리한다."""

    def __init__(self, environment, task_manager):
        """회차 실행에 사용할 환경과 작업 관리자를 보관한다."""
        self.environment = environment
        self.task_manager = task_manager

    def run_all(self, episode_count: int) -> None:
        """1번부터 지정한 회차 수만큼 순차 실행한다."""
        for episode_id in range(1, episode_count + 1):
            self.run(episode_id)

    def run(self, episode_id: int = 1) -> None:
        """지정한 회차에 작업 관리자를 한 번 호출한다."""
        logger.info('episode=%s start', episode_id)

        # 1. 환경 초기화 (TODO: WBS 5)
        # self.environment.reset()

        # 2. 물체 배치 (TODO: WBS 5)
        # 본시험에는 episode_id에 미리 배정한 병과 박스 위치를 적용한다.
        # self.environment.randomize_object_pose()  # 임의 배치 실험용

        # 3. 환경 준비 확인 (TODO: WBS 5)
        # if not self.environment.is_ready():
        #     준비가 끝날 때까지 작업 시작을 보류하고 초기화 오류는 S11로 전달한다.

        # 4. Pick & Place 실행 (현재는 S0 → S10 임시 전이)
        self.task_manager.execute(episode_id)

        # 5. 회차 결과 기록 (TODO: WBS 2)
        # 관측 종료 후 회차 결과와 진단을 한 번만 저장한다.
        # self.record_result(episode_id, result)

        logger.info('episode=%s end', episode_id)
