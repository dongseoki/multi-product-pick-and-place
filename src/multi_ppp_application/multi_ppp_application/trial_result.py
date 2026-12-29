"""ROS 회차 실행기와 독립 판정 함수가 공유하는 회차 결과."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrialResult:
    """시험 한 회차에서 수집한 관측 결과를 담는다.

    Attributes:
        print_contact: 로봇팔 또는 그리퍼가 대상 병의 몸통에 닿았는지 여부.
        dropped: R-02 금지 낙하 발생 여부. 허용 낙하는 제외한다.
        seated: 직접 지지 시 해제부터, 허용 낙하 시 첫 목표 바닥 지지부터
            1초 동안 병 밑면이 목표 바닥에 지지되고 전체가 칸 안에 머물렀는지 여부.
        neighboring_bottle_contact: 로봇팔, 그리퍼 또는 대상 병이 이미 적재된
            병에 닿았는지 여부.
        elapsed_s: 자동 동작 시작부터 대기 자세 복귀까지의 시뮬레이션 시간(초).
    """

    print_contact: bool
    dropped: bool
    seated: bool
    neighboring_bottle_contact: bool
    elapsed_s: float
