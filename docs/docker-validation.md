# Docker 개발 환경 검증

| 단계 | 결과 |
| --- | --- |
| 1. 이미지 정의 | ROS 2 Jazzy 기반 Dockerfile과 빌드 컨텍스트 구성 |
| 2. 이미지 빌드 및 권한 | Ubuntu 24.04에서 이미지 빌드 성공. `developer`의 UID/GID 1000:1000, 홈 쓰기, Jazzy와 uv Python 3.12.16 확인 |
| 3. Bind Mount와 볼륨 | 임시 체크아웃에서 양방향 파일 접근과 호스트 소유권 확인. 네 개 볼륨에 쓴 파일이 호스트에 나타나지 않았고 기존 호스트 파일이 보존됨 |
| 4. Ubuntu NVIDIA | `nvidia-smi`에서 RTX 3060 확인. `glxinfo -B`에서 NVIDIA RTX 3060 렌더러, 직접 렌더링과 OpenGL 4.6 확인 |
