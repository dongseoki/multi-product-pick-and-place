import logging

logger = logging.getLogger(__name__)


class EpisodeManager:
    """회차 ID를 부여하고 각 회차의 시작과 종료를 관리한다."""

    def __init__(self, episode_count: int = 10):
        """새 배치의 회차 번호와 진행 상태를 초기화한다."""
        if episode_count < 1:
            raise ValueError('episode_count must be positive')
        self.episode_count = episode_count
        self.episode_id = 0
        self.active = False
        self.stopped = False

    def has_next_episode(self) -> bool:
        """진행 중이거나 중단된 배치에서는 다음 회차를 시작할 수 없다."""
        return not self.active and not self.stopped and self.episode_id < self.episode_count

    def start_episode(self) -> int:
        """한 번에 한 회차만 열고 작업 요청에 사용할 ID를 반환한다."""
        if not self.has_next_episode():
            raise RuntimeError('No episode available')
        self.episode_id += 1
        self.active = True
        logger.info('episode=%s start', self.episode_id)

        # 1. 환경 초기화 (TODO: WBS 5)
        # self.environment.reset()

        # 2. 물체 배치 (TODO: WBS 5)
        # 본시험에는 episode_id에 미리 배정한 병과 박스 위치를 적용한다.
        # self.environment.randomize_object_pose()  # 임의 배치 실험용

        # 3. 환경 준비 확인 (TODO: WBS 5)
        # if not self.environment.is_ready():
        #     준비가 끝날 때까지 작업 시작을 보류하고 초기화 오류는 S11로 전달한다.

        # 4. Pick & Place 실행 요청은 노드가 이 ID로 전송한다.
        return self.episode_id

    def finish_episode(self, episode_id: int, final_state: str) -> bool:
        """현재 회차의 정상 결과만 한 번 처리한다."""
        if not self.active or episode_id != self.episode_id or final_state != 'S10':
            return False
        # 5. 회차 결과 기록 (TODO: WBS 2)
        # 관측 종료 후 회차 결과와 진단을 한 번만 저장한다.
        # self.record_result(episode_id, result)
        self.active = False
        logger.info('episode=%s end', episode_id)
        return True

    def stop(self) -> None:
        """실패나 결과 미확정 시 재시도와 다음 회차 진입을 막는다."""
        self.active = False
        self.stopped = True
