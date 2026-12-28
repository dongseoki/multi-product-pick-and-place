import logging

logger = logging.getLogger(__name__)


class EpisodeManager:

    def __init__(self, environment, task_manager):
        """회차 실행에 사용할 환경과 작업 관리자를 보관한다."""
        self.environment = environment
        self.task_manager = task_manager

    def run(self, episode_id=1):
        """현재는 회차 시작과 종료만 기록한다. 환경 초기화와 작업 실행은 미구현 상태다."""
        logger.info('episode=%s start', episode_id)

        # TODO 애피소드 매니저 로직 구현.
        # for episode in range(100):

        #     # 1. 환경 초기화
        #     self.environment.reset()

        #     # 2. 물체 배치
        #     self.environment.randomize_object_pose()

        #     # 3. 환경 준비 확인
        #     if not self.environment.is_ready():
        #         continue

        #     # 4. Pick & Place 실행
        #     result = self.task_manager.execute()

        #     # 5. 회차 결과 기록
        #     self.record_result(episode, result)

        logger.info('episode=%s end', episode_id)
