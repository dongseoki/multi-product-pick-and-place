from dataclasses import dataclass
import logging
from math import isfinite

from .behavior_state import BehaviorState
from .trial_result import TrialResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True, kw_only=True)
class EpisodeObservation:
    """시험 측이 관측을 마치고 전달하는 누적 결과와 시뮬레이션 시각(초)."""

    t_start_s: float | None
    t_standby_s: float | None
    print_contact: bool
    dropped: bool
    seated: bool
    neighboring_bottle_contact: bool
    box_wall_contact: bool
    first_failure_time_s: float | None = None
    first_failure_reason: str | None = None
    first_failure_pair: tuple[str, str] | None = None


# TODO
# WBS 14에서 실제 관측 종료 후 수집한 값으로 교체한다.
TEMPORARY_OBSERVATION = EpisodeObservation(
    t_start_s=2.0,
    t_standby_s=6.5,
    print_contact=False,
    dropped=False,
    seated=True,
    neighboring_bottle_contact=False,
    box_wall_contact=False,
)


@dataclass(frozen=True)
class EpisodeDiagnostic:
    """판정 입력과 분리해 보관하는 회차 종료 정보와 최초 실패 근거."""

    trial_id: str
    end_reason: str
    box_wall_contact: bool
    first_failure_time_s: float | None
    first_failure_reason: str | None
    first_failure_pair: tuple[str, str] | None


@dataclass(frozen=True)
class EpisodeRecord:
    """같은 회차의 판정 결과와 진단을 함께 저장한다."""

    trial_result: TrialResult
    diagnostic_log: EpisodeDiagnostic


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
        self.records: dict[int, EpisodeRecord] = {}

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

    def finish_episode(
        self, episode_id: int, final_state: BehaviorState, observation: EpisodeObservation,
    ) -> bool:
        """현재 회차의 S10 관측으로 결과와 진단을 한 번만 확정한다."""
        if not self.active or episode_id != self.episode_id or final_state is not BehaviorState.FINALIZE:
            return False
        start = observation.t_start_s
        standby = observation.t_standby_s
        if start is None or standby is None:
            return False
        if not isfinite(start) or not isfinite(standby) or standby < start:
            return False

        # S10 도달과 안착 성공은 독립적이다. 실패한 안착도 관측한 값대로 남긴다.
        result = TrialResult(
            print_contact=observation.print_contact,
            dropped=observation.dropped,
            seated=observation.seated,
            neighboring_bottle_contact=observation.neighboring_bottle_contact,
            elapsed_s=standby - start,
        )
        diagnostic = EpisodeDiagnostic(
            trial_id=str(episode_id),
            end_reason='COMPLETED',
            box_wall_contact=observation.box_wall_contact,
            first_failure_time_s=observation.first_failure_time_s,
            first_failure_reason=observation.first_failure_reason,
            first_failure_pair=observation.first_failure_pair,
        )
        self.records[episode_id] = EpisodeRecord(result, diagnostic)
        self.active = False
        logger.info('episode=%s end', episode_id)
        return True

    def decide_next_state(self) -> BehaviorState:
        """S12에서 현재 회차까지의 기록을 확인하고 다음 상태를 결정한다."""
        if self.active or self.stopped or self.episode_id == 0:
            raise RuntimeError('Episode is not finalized or batch is stopped')

        # 안착에 실패해도 기록이 저장된 배치는 다시 시도하지 않는다.
        expected_ids = set(range(1, self.episode_id + 1))
        if self.records.keys() != expected_ids:
            raise RuntimeError('Inconsistent episode records')

        return (
            BehaviorState.JUDGE_BATCH
            if self.episode_id == self.episode_count
            else BehaviorState.STANDBY
        )

    def stop(self) -> None:
        """실패나 결과 미확정 시 재시도와 다음 회차 진입을 막는다."""
        self.active = False
        self.stopped = True
