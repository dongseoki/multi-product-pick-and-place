# 구동·전기 설계 — myCobot 280 M5Stack

> 03 Design ④ · 7일차 1.2~1.3 · v0 정적 중력 토크와 실물 구성

## 관절 토크와 속도

MuJoCo 4.1.0의 v0 기준 배치에서 Adaptive Gripper로 100 g 병을 쥔 채 각 자세에 정지한다고 가정했다. 팔·그리퍼 자체의 중력 토크에 병의 하중을 더해, 모델의 이상적 중력 보상 적용 전에 각 관절이 내야 할 토크를 계산했다. [v0 장면](../scenes/v0.xml) · [계산 스크립트](../scripts/plot_v0_static_torque.py)

- **들어 올리기 종료** — 병을 투입 위치에서 수직으로 60 mm 들어 올린 자세다.
- **이송 중 대표** — 이송 구간의 양 끝을 제외한 319개 표본 중 J2 토크의 절댓값이 가장 큰 자세다.
- **바닥 접촉 직전** — 병을 목표 칸에 내리는 마지막 접촉 표본의 바로 앞 자세다. 이 자세에서 병의 무게는 그리퍼가 전부 지탱한다.

단위는 N·m다. 부호는 모델의 관절축 기준 토크 방향을 뜻한다. 오른쪽 열은 각 관절에서 세 토크의 절댓값 중 가장 큰 값이며, 반올림 전에 비교했다.

| 관절 | 들어 올리기 종료 | 이송 중 대표 | 바닥 접촉 직전 | 작업 자세 최대 (절댓값) |
| --- | ---: | ---: | ---: | ---: |
| J1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| J2 어깨 | −0.265757 | −0.265744 | −0.268118 | **0.268118** |
| J3 팔꿈치 | −0.641198 | −0.641175 | −0.634709 | **0.641198** |
| J4 | −0.013874 | −0.013850 | −0.013877 | 0.013877 |
| J5 | +0.042171 | +0.042155 | +0.042173 | 0.042173 |
| J6 | +0.002987 | +0.002986 | +0.002987 | 0.002987 |

세 자세에서 가장 큰 값은 들어 올리기 종료 시 J3의 **0.641198 N·m**다. J2는 바닥 접촉 직전의 **0.268118 N·m**가 최대다. [자세별 막대그래프](v0-static-torque.png)

**속도.** 이번 계산은 관절이 정지한 세 자세를 대상으로 했다. 작업 사이클타임 상한은 예비 시험 후 확정하며, 작업에 필요한 관절 속도는 이동 구간의 관절각 변화와 허용 시간으로 산정한다. [R-05 사이클타임 요구사항](requirements.md#요구사항-표)

### J2 검산 — 들어 올리기 종료 자세

1. 병 질량 `0.100 kg`에 중력가속도 `9.81 m/s²`를 곱하면 병의 무게는 `0.981 N`이다.
2. 이 자세에서 병 무게중심을 지나는 중력 작용선의 J2 축 기준 모멘트암은 약 `0.05124 m`다. 병 때문에 J2가 추가로 버텨야 할 토크의 크기는 `0.981 × 0.05124 ≈ 0.05027 N·m`다.
3. MuJoCo 계산에서 병이 추가한 토크는 `−0.050269 N·m`로, 크기가 손계산과 일치한다. 모델의 축 방향 부호를 적용해 팔·그리퍼의 `−0.215488 N·m`와 합하면 J2 총 토크는 `−0.265757 N·m`다.

손계산으로 병 질량과 하중 위치가 토크 크기에 올바르게 반영됐는지 확인했다. 부호는 스크립트에서 관절축 방향으로 투영한 모멘트와 대조했다. 가감속과 반복 운전의 부하, 실물 관절의 허용 토크와 여유는 별도 확인 항목으로 남긴다.

## 모터 사양

| 대상 | 모터 | 정격 토크 | 감속기 |
| --- | --- | --- | --- |
| J1~J6 | myCobot 280 M5Stack 본체 내장 서보 | 관절별 수치 공개 자료에서 미확인 | 관절별 형식·감속비 미확인 |
| 집게 | myCobot 280 Adaptive Gripper 내장 전동 모터 | 모터 정격 토크 공개 자료에서 미확인 | 기어와 연결봉으로 전달, 감속비 미확인 |

정격 토크는 제조사가 지정한 운전 조건에서 지속적으로 낼 수 있다고 명시한 토크다. M5 제품 사양서에서 J1~J6의 정격 토크 수치를 확인할 수 없었다. M5 지원 문서의 관절 토크 문답에서도 제조사는 서보·모터의 내부 토크 등은 제공하지 않고 로봇 전체 사양을 제공한다고 설명한다. [M5 제품 사양서](https://docs.elephantrobotics.com/docs/mycobot_280_m5_en/1-ProductInformation/2.ProductParameter/2-ProductParameters.html) · [M5 제조사 지원 문답](https://docs.elephantrobotics.com/docs/mycobot_280_m5_en/4-SupportAndService/9.Troubleshooting/9.0-other.html)(Q: Is the joint torque information provided? 질의 항목 확인)

본체는 6축이며 공칭 가반하중은 250 g, 작업 반경은 280 mm다. 그리퍼 모델은 `myCobot_gripperAg_white`이며, 질량은 110 g, 파지 범위는 20~45 mm다. 현재 말단에 실리는 질량은 그리퍼와 v0 시험 병 100 g을 합한 **210 g**이다. [본체 사양서](https://docs.elephantrobotics.com/docs/mycobot_280_m5_en/1-ProductInformation/2.ProductParameter/2-ProductParameters.html) · [Adaptive Gripper 사양서](https://docs.elephantrobotics.com/docs/mycobot_280_m5_en/4-SupportAndService/Accessories/AdaptiveGripper.html) · [기구 설계서](mechanism.md)

## 전원과 연결

| 항목 | 설계 |
| --- | --- |
| 전원 | 벽 전원 → 제조사 동봉 DC 어댑터 → 본체 베이스의 DC 전원 입력. |
| 연결 | 제어 PC → USB Type-C 데이터 케이블 → 본체 베이스 → 말단 Atom 서보 포트 → Adaptive Gripper. 그리퍼는 시리얼로 제어한다. |
| 비상 정지 | 미니 프로젝트는 D08에 따라 금지 상황 발생 시 해당 MuJoCo 회차를 중단한다. 실물 비상 정지 구성은 미확정이다. |

* 전원 입력 전압과 전류크기 : 12V, 5A

[M5 전기 인터페이스](https://docs.elephantrobotics.com/docs/mycobot_280_m5_en/1-ProductInformation/2.ProductParameter/2-ProductParameters.html) · [그리퍼 연결 안내](https://docs.elephantrobotics.com/docs/mycobot_280_m5_en/3-FunctionsAndApplications/6.developmentGuide/python/6_gripper.html) · [D08 안전 개념](architecture.md#d08-안전-개념)



## 남은 위험
