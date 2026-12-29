"""동작 설계에서 사용하는 공통 상태 값."""

from enum import Enum


class BehaviorState(str, Enum):
    """회차 동작과 배치 실행 흐름의 상태."""

    STANDBY = 'S0'
    PRE_APPROACH = 'S1'
    APPROACH = 'S2'
    GRASP = 'S3'
    LIFT = 'S4'
    TRANSFER = 'S5'
    LOWER = 'S6'
    RELEASE = 'S7'
    RETRACT = 'S8'
    RETURN = 'S9'
    FINALIZE = 'S10'
    STOP = 'S11'
    NEXT_EPISODE = 'S12'
    JUDGE_BATCH = 'S13'
