"""동작 설계에서 사용하는 공통 상태 값.

상태도와 전이 조건은 [동작 설계](../../../docs/behavior.md)를 참고한다.
https://github.com/dongseoki/multi-product-pick-and-place/blob/main/docs/behavior.md
"""

from enum import Enum


class BehaviorState(str, Enum):
    """회차 동작과 배치 실행 흐름의 상태."""

    STANDBY = 'S0'  # 회차를 초기화하고 대기 자세에서 병목과 빈 칸을 찾는다.
    PRE_APPROACH = 'S1'  # 파지 위치 45 mm 위로 이동해 손목 영상으로 정렬한다.
    APPROACH = 'S2'  # 그리퍼를 연 채 병목 파지 위치까지 수직으로 내려간다.
    GRASP = 'S3'  # 그리퍼를 닫고 개폐량이 병목을 잡았을 때의 예상 범위에 드는지 확인한다.
    LIFT = 'S4'  # 그리퍼를 조금 들어 올려 병도 함께 올라오는지 영상으로 추정한다.
    TRANSFER = 'S5'  # 파지 상태를 살피며 기존 병을 피해 목표 칸 위로 옮긴다.
    LOWER = 'S6'  # 수직으로 내려가며 병 밑면의 칸 이탈 여부와 바닥 간격을 확인한다.
    RELEASE = 'S7'  # 그리퍼를 열고 후퇴할 만큼 벌어졌는지 확인한다.
    RETRACT = 'S8'  # 열린 그리퍼를 수직으로 올려 병목에서 벗어난다.
    RETURN = 'S9'  # 대기 자세로 복귀하고 사이클타임 계산에 쓸 복귀 시각을 기록한다.
    FINALIZE = 'S10'  # 안착 관측이 끝나면 성공 여부와 관계없이 회차 결과를 저장한다.
    STOP = 'S11'  # 진행 중인 동작을 취소하고 정지를 확인한 뒤 중단 원인을 기록한다.
    NEXT_EPISODE = 'S12'  # 남은 배치에 따라 다음 회차(S0) 또는 본시험 판정(S13)을 선택한다.
    JUDGE_BATCH = 'S13'  # 전체 회차 기록으로 본시험 합격 여부를 판정하고 저장한다.
