"""시험 관측 기록에 D03 합격 기준을 적용한다."""

import logging
from collections.abc import Sequence

from .trial_result import TrialResult

logger: logging.Logger = logging.getLogger(__name__)
# 본시험에서 실행하는 회차 수. D03 요구사항의 R-01~R-04 기준이다.
MAIN_TRIAL_COUNT: int = 10


def judge_trial_batch(trials: Sequence[TrialResult]) -> bool:
    """10회 시험이 D03 요구사항 명세서의 필수·안전 기준을 모두 지켰는지 판정한다.

    Args:
        trials: 회차별 관측 결과 목록.
            예: 인쇄면 접촉·낙하·기존 병 접촉이 없고 안착한 `TrialResult` 10개.

    Returns:
        결과가 정확히 10개이고, 목표 칸 안착이 9회 이상이며, 인쇄면 접촉·금지 낙하·
        기존 병 접촉이 모두 0회이면 `True`, 하나라도 어긋나면 `False`.
        예: 10회 중 9회 안착하고 금지된 일이 없으면 `True`, 8회만 안착하면 `False`다.
    """
    # R-01~R-04: 사전에 정한 10개 좌표의 회차 결과가 모두 필요하다.
    if len(trials) != MAIN_TRIAL_COUNT:
        logger.info("event=judgment trials=%d expected=10 passed=False", len(trials))
        return False

    # R-01 / T-01, R-02 / T-02, R-04 / T-04: 금지 사건 한 번이면 불합격이다.
    prohibited_event = any(
        trial.print_contact or trial.dropped or trial.neighboring_bottle_contact
        for trial in trials
    )
    # R-03 / T-03: 목표 칸 안착은 10회 중 9회 이상이어야 한다.
    seated = sum(trial.seated for trial in trials)
    passed = not prohibited_event and seated >= 9
    logger.info(
        "event=judgment trials=10 seated=%d prohibited=%s passed=%s",
        seated, prohibited_event, passed,
    )
    return passed


def judge_cycle_time(trial: TrialResult, limit_s: float | None = None) -> bool | None:
    """한 회차의 작업 시간이 목표 상한을 지켰는지 판정한다.

    Args:
        trial: 판정할 회차의 관측 결과. 예: 작업 시간 `elapsed_s`가 `4.5`초인 `TrialResult`.
        limit_s: 작업 시간 상한(초). 예: `5.0`. 상한이 아직 정해지지 않았으면 `None`이다.

    Returns:
        상한 이하이면 `True`, 넘으면 `False`, 상한이 정해지지 않았으면 `None`.
        예: 4.5초 걸린 회차에 상한 `5.0`을 적용하면 `True`다.
    """
    # R-05 / T-05: 시간 목표는 별도로 판정하며 상한과 같은 값도 달성이다.
    if limit_s is None:
        return None
    return trial.elapsed_s <= limit_s
