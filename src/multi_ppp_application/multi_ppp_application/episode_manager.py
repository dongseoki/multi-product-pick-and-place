from dataclasses import dataclass
import logging
from math import isfinite

from .behavior_state import BehaviorState
from .judge import judge_cycle_time, judge_trial_batch, MAIN_TRIAL_COUNT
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


@dataclass(frozen=True)
class TrialDiagnosticResult:
    """전체 합격 여부와 별도로 기록하는 회차별 성능과 벽 접촉."""

    trial_id: str
    elapsed_s: float
    cycle_time_met: bool | None
    box_wall_contact: bool


@dataclass(frozen=True)
class BatchResult:
    """S13에서 확정한 결과. 점검 실행은 passed를 None으로 남긴다."""

    trial_count: int
    passed: bool | None
    cycle_time_limit_s: float | None
    diagnostics: tuple[TrialDiagnosticResult, ...]


class EpisodeManager:
    """회차 ID를 부여하고 각 회차의 시작과 종료를 관리한다."""

    def __init__(self, episode_count: int = 10, start_episode_id: int = 1) -> None:
        """새 배치의 회차 번호와 진행 상태를 초기화한다."""
        if episode_count < 1:
            raise ValueError('episode_count must be positive')
        self.episode_count: int = episode_count
        if start_episode_id < 1 or start_episode_id + episode_count > 2**32:
            raise ValueError('episode IDs must be positive uint32')
        self.start_episode_id: int = start_episode_id
        self.last_episode_id: int = start_episode_id + episode_count - 1
        self.episode_id: int = start_episode_id - 1
        self.active: bool = False
        self.stopped: bool = False
        self.start_times: dict[int, float] = {}
        self.initialization_error: str | None = None
        self.records: dict[int, EpisodeRecord] = {}
        self.batch_result: BatchResult | None = None

    def has_next_episode(self) -> bool:
        """진행 중이거나 중단된 배치에서는 다음 회차를 시작할 수 없다."""
        return not self.active and not self.stopped and self.episode_id < self.last_episode_id

    def start_episode(self) -> int:
        """한 번에 한 회차만 열고 작업 요청에 사용할 ID를 반환한다."""
        if not self.has_next_episode():
            raise RuntimeError('No episode available')
        self.episode_id += 1
        self.active = True
        logger.info('episode=%s start', self.episode_id)
        return self.episode_id

    def record_start(self, time_s: float) -> None:
        """환경 준비를 마친 시각을 임시 S10 관측과 분리해 한 번만 기록한다."""
        if not self.active or self.episode_id in self.start_times:
            raise RuntimeError('episode inactive or already started')
        if not isfinite(time_s) or time_s < 0:
            raise ValueError('invalid simulation time')
        self.start_times[self.episode_id] = time_s
        logger.info('event=auto_start trial_id=%s t_start_s=%.6f', self.episode_id, time_s)

    def finish_episode(
        self, episode_id: int, final_state: BehaviorState, observation: EpisodeObservation,
    ) -> bool:
        """현재 회차의 S10 관측으로 결과와 진단을 한 번만 확정한다."""
        if (not self.active or episode_id != self.episode_id or
                final_state is not BehaviorState.FINALIZE):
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
        if self.active or self.stopped or self.episode_id < self.start_episode_id:
            raise RuntimeError('Episode is not finalized or batch is stopped')

        # 안착에 실패해도 기록이 저장된 배치는 다시 시도하지 않는다.
        expected_ids = set(range(self.start_episode_id, self.episode_id + 1))
        if self.records.keys() != expected_ids:
            raise RuntimeError('Inconsistent episode records')

        return (
            BehaviorState.JUDGE_BATCH
            if self.episode_id == self.last_episode_id
            else BehaviorState.STANDBY
        )

    def finalize_batch(self, cycle_time_limit_s: float | None = None) -> BatchResult:
        """S13에서 최초 집계 결과를 보관하고 이후 요청에는 같은 결과를 돌려준다."""
        if self.batch_result is not None:
            return self.batch_result
        if self.decide_next_state() is not BehaviorState.JUDGE_BATCH:
            raise RuntimeError('Batch still has pending episodes')

        records = [self.records[i] for i in sorted(self.records)]
        passed = None
        if len(records) == MAIN_TRIAL_COUNT:
            passed = judge_trial_batch([record.trial_result for record in records])

        diagnostics = tuple(
            TrialDiagnosticResult(
                trial_id=record.diagnostic_log.trial_id,
                elapsed_s=record.trial_result.elapsed_s,
                cycle_time_met=judge_cycle_time(record.trial_result, cycle_time_limit_s),
                box_wall_contact=record.diagnostic_log.box_wall_contact,
            )
            for record in records
        )
        self.batch_result = BatchResult(len(records), passed, cycle_time_limit_s, diagnostics)
        for item in diagnostics:
            logger.info(
                'event=trial_diagnostic trial_id=%s elapsed_s=%s cycle_time_met=%s '
                'box_wall_contact=%s',
                item.trial_id, item.elapsed_s, item.cycle_time_met, item.box_wall_contact,
            )
        logger.info(
            'event=batch_completed mode=%s trials=%d passed=%s',
            'check' if passed is None else 'temporary', len(records), passed,
        )
        return self.batch_result

    def abort_initialization(self, reason: str) -> BehaviorState:
        """S0 실패는 원인을 보존하고 S11에서 배치를 중지한다."""
        self.initialization_error = reason
        self.stop()
        return BehaviorState.STOP

    def stop(self) -> None:
        """실패나 결과 미확정 시 재시도와 다음 회차 진입을 막는다."""
        self.active = False
        self.stopped = True
