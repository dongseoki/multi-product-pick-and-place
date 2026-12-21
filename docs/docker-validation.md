# Docker 개발 환경 검증

| 단계 | 결과 |
| --- | --- |
| 1. 이미지 정의 | ROS 2 Jazzy 기반 Dockerfile과 빌드 컨텍스트 구성 |
| 2. 이미지 빌드 및 권한 | Ubuntu 24.04에서 이미지 빌드 성공. `developer`의 UID/GID 1000:1000, 홈 쓰기, Jazzy와 uv Python 3.12.16 확인 |
| 3. Bind Mount와 볼륨 | 임시 체크아웃에서 양방향 파일 접근과 호스트 소유권 확인. 네 개 볼륨에 쓴 파일이 호스트에 나타나지 않았고 기존 호스트 파일이 보존됨 |
| 4. Ubuntu NVIDIA | `nvidia-smi`에서 RTX 3060 확인. `glxinfo -B`에서 NVIDIA RTX 3060 렌더러, 직접 렌더링과 OpenGL 4.6 확인. 호스트에서 MuJoCo Viewer 창 표시 및 마우스 드래그에 따른 화면 변화 확인 |
| 5. 컨테이너 실행 | Python 3.12.16 및 MuJoCo 4.1.0 확인. 로봇 모델 생성, 장면 v0 검사, Python 테스트 10개, ROS 2 패키지 2개 빌드와 시작 로그 확인 |
| 6. VS Code 개발 설정 | Jazzy 및 저장소 상대 경로 적용. Dev Containers로 `/workspace` 원격 창을 열고 VS Code 서버가 개발 사용자로 연결된 것을 확인 |
| 7. WSL2 | WSLg 실행 안내 및 명령 문법 확인. 이미지에 Mesa D3D12 드라이버 확인. Windows와 Docker Desktop에서 실행 확인 대기 |
| 8. Quick Start | README에서 Docker 문서 연결. 네이티브 및 WSL2 Bash 예제 문법과 문서 변경 검사 통과 |
| 9. 호스트 회귀 및 재시작 | 별도 Ubuntu 체크아웃에서 로봇 모델 생성, 장면 v0 검사, Viewer 창, Python 테스트 10개, ROS 2 패키지 2개 빌드와 런처 시작 로그 확인. 컨테이너 재시작 후 가상환경, ROS 2 설치 결과, 생성 모델과 NVIDIA OpenGL 확인 |

ROS 2가 설정된 셸에서 Python 테스트를 실행할 때는 `env -u PYTHONPATH uv run --locked python -m pytest -q tests`를 사용했다.

원격 브랜치의 `0be9426`을 새로 복제해 Quick Start의 빌드, 볼륨 초기화, Ubuntu 실행 명령을 다시 검증했다. RTX 3060 렌더러, MuJoCo Viewer 창, ROS 2 런처와 테스트 10개를 확인했다. 재시작 후에도 GPU 접근과 볼륨 데이터가 유지됐다.
