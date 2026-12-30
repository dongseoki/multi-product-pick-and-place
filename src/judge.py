"""독립 시험에서도 ROS 2 패키지와 같은 판정 함수와 결과 타입을 사용한다."""

from src.multi_ppp_application.multi_ppp_application.judge import (
    TrialResult,
    judge_cycle_time,
    judge_trial_batch,
)

__all__: list[str] = ["TrialResult", "judge_cycle_time", "judge_trial_batch"]
