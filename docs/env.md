# 개발 환경 명세 (세 팀 공통)

> 03 Design · 과정에서 정한 환경 · 모든 설계·개발은 이 환경을 기준으로 한다.

| 항목 | 내용 |
| --- | --- |
| 운영 체제 | Windows WSL2(강의실 노트북)|
| 파이썬 환경 | uv, python 3.12.16|
| 시뮬레이터 | Mujoco 3.3.7 (ROS2와 연결하여 사용)|
| 주요 라이브러리 | NumPy 2.5.5 (MuJoCo의 수치 배열 처리) · pytest 9.2.0 (회차 판정 로직 테스트) |
| 모델 파일 | MJCF(MuJoCo XML Format)|
| 코드 작성 | 본인,  AI coding agent|
| 저장소 | github(https://github.com/dongseoki/multi-product-pick-and-place)|

## 왜 설계 초기에 적어 두나

모델 파일 문법, 함수의 입력·출력 형식, 테스트 실행 방법을 이 환경에 맞춘다. AI 코딩 에이전트에 작업을 맡길 때도 이 표를 함께 제공한다.
