# Docker 개발 환경 검증

| 단계 | 결과 |
| --- | --- |
| 1. 이미지 정의 | ROS 2 Jazzy 기반 Dockerfile과 빌드 컨텍스트 구성 |
| 2. 이미지 빌드 및 권한 | Ubuntu 24.04에서 이미지 빌드 성공. `developer`의 UID/GID 1000:1000, 홈 쓰기, Jazzy와 uv Python 3.12.16 확인 |
