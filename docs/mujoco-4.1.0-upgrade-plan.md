# MuJoCo 4.1.0 업그레이드 계획

별도 브랜치에서 프로젝트의 Python MuJoCo 의존성을 3.3.7에서 4.1.0으로 올린다. 같은 입력과 판정 기준으로 두 버전을 비교하고, 4.1.0에서 재현된 호환성 문제를 수정한다. Python은 현재의 3.12.16을 사용한다.

[pyproject.toml](../pyproject.toml)과 [uv.lock](../uv.lock)은 작업 시작 당시 Python 패키지를 3.3.7로 고정하고 있었다. [README의 Studio 실행 예제](../README.md#참고-mujoco-studio로-실행하는-방법wsl)는 별도로 설치한 4.1.0 바이너리를 실행한다. Python 패키지 4.1.0은 PyPI에 배포되어 있으며, 설치 시 `mujoco-core`와 `mujoco-studio`가 함께 설치된다. [PyPI MuJoCo 4.1.0](https://pypi.org/project/mujoco/4.1.0/)

## 1. 작업 브랜치와 3.3.7 기준 결과 확보

- [x] 현재 브랜치와 작업 트리 상태를 확인하고, 로컬 `main`의 기준 커밋 SHA를 기록한다.
- [x] 현재 작업 트리의 미커밋 변경과 Python 환경을 보존할 수 있도록, 저장소 루트에서 전용 브랜치와 별도 작업 디렉터리를 만든다. 아래 브랜치명과 경로를 사용할 수 있는지 먼저 확인한다.

```bash
git status --short --branch
git rev-parse main
git worktree add -b chore/mujoco-4.1.0 ../multi-product-pick-and-place-mujoco-4.1.0 main
cd ../multi-product-pick-and-place-mujoco-4.1.0
```

- [x] 작업용 디렉터리에서 아래 검증을 현행 잠금 파일로 실행한다. 각 명령의 종료 코드와 출력을 보관하고, Python·MuJoCo 버전과 OS 및 렌더링 환경을 기록한다. 모델 다운로드 실패나 그래픽 환경 문제는 별도로 기록한 뒤 해결 가능한 검증부터 이어간다.

```bash
uv sync --locked
uv run --locked python -c 'import sys, mujoco; print(sys.version.split()[0], mujoco.__version__, mujoco.mj_versionString())'
uv run --locked python -m pytest -q

uv run --locked --with trimesh==5.2.2 --with pycollada==0.9.3 \
  python scripts/check_mycobot_model.py
uv run --locked --with trimesh==5.2.2 --with pycollada==0.9.3 \
  python scripts/prepare_v0_robot.py
uv run --locked python scripts/check_v0_scene.py
uv run --locked python scripts/check_v0_layout.py
uv run --locked --with trimesh==5.2.2 --with pycollada==0.9.3 \
  python scripts/check_neck_grasp.py
```

- [x] 명령별 통과 여부와 아래 수치를 기록한다. 제조사 모델은 [변환 스크립트](../scripts/check_mycobot_model.py)에 고정된 리비전을 양쪽에서 사용한다.

| 검증 | 판정과 비교 항목 |
| --- | --- |
| [회차 판정](../tests/test_judge.py) | 기존 pytest 전체 통과 |
| [URDF 모델](scene-model-notes.md#모델-로드-및-자세-변화-확인) | 팔 관절 6개, 그리퍼 관절 6개, 메시 15개 및 관절 설정에 따른 자세 변화 확인 |
| [장면 v0](../scripts/check_v0_scene.py) | 생성한 로봇을 포함한 장면 로드, 1초 대기 동안 병 최대 이동 1 mm 이하, 병 4개의 바닥 지지와 금지 접촉 검사 통과. 최대 이동량과 목표점 좌표·범위를 비교 |
| [장면 v0 경로](scene-model-notes.md#장면-v0-접근-경로-검사) | 기준 경로 674개 자세에서 관절 범위와 간섭 검사 통과. 파지·배치 관절각과 단계별 검사 결과를 비교 |
| [단일 병 파지](scene-model-notes.md#단일-병-파지들기-시험) | 몸통 등 금지 접촉 없이 병을 들고, 마지막 0.5초 동안 양쪽 손가락의 병목 접촉과 최소 20 mm 높이를 유지하며 받침 접촉 0회. 최대·최저 들기 높이 및 접촉 스텝 수를 비교 |

- [x] 렌더링 경로는 별도로 시험한다. 지원되는 백엔드에서 `scripts/check_v0_scene.py --overview --screenshot <PNG 경로>`를 실행해 작업 트리 밖에 PNG를 저장하고 모델과 마커가 보이는지 확인한다. WSL GUI가 있으면 장면과 단일 병 파지 명령에 각각 `--viewer`를 붙여 창 표시·장면 및 재생·종료를 확인한다. 두 버전에서 동일한 백엔드를 사용한다. README의 독립 Studio 실행을 확인한 경우 결과를 따로 기록한다.

## 2. 의존성 변경과 호환성 확인

- [x] [pyproject.toml](../pyproject.toml)의 `mujoco==3.3.7`을 `mujoco==4.1.0`으로 바꾼다. `uv lock`으로 [uv.lock](../uv.lock)을 갱신하고 `git diff -- pyproject.toml uv.lock`으로 MuJoCo 관련 전이 의존성과 함께 재해석된 패키지를 확인한다. 전체 의존성 일괄 업그레이드는 범위 밖이다.
- [x] `uv sync --locked` 후 버전 확인 명령에서 Python `3.12.16`, MuJoCo 패키지와 엔진 모두 `4.1.0`인지 확인한다.
- [x] 3.3.7 이후 변경 기록을 확인한다. 특히 4.0의 MJCF 컴파일 검사 강화와 충돌 계산 변경, 4.1의 geom별 `solmix` 제거와 접촉 API 변경을 현재 코드 및 생성 모델과 대조한다. [공식 변경 기록](https://mujoco.readthedocs.io/en/latest/changelog.html) · [4.0.0 릴리스](https://github.com/google-deepmind/mujoco/releases/tag/4.0.0) · [4.1.0 릴리스](https://github.com/google-deepmind/mujoco/releases/tag/4.1.0)
- [x] 소스 수정 전에 1단계의 검증을 4.1.0에서 다시 실행한다. 3.3.7에서 생성한 `scenes/_mycobot/`을 작업 트리 밖에 보관하고, 4.1.0에서 로봇 파일을 새로 생성한다. [파지 모델 구성 및 XML 저장](../scripts/check_neck_grasp.py), [로봇 include 생성](../scripts/prepare_v0_robot.py), [장면 동적 컴파일·렌더링](../scripts/check_v0_scene.py), [경로 기구학·접촉 판정](../scripts/check_v0_layout.py)을 우선 확인한다.
- [x] 두 버전에서 실패하면 기존 문제 또는 환경 문제인지 확인한다. 4.1.0에서만 실패하면 같은 명령으로 재현한 뒤 Python API, 모델 변환·컴파일, 물리 동작, 렌더링 중 원인이 있는 곳을 수정한다. 모델 변환 차이와 엔진 동작 차이의 구분이 필요하면 3.3.7에서 생성한 모델도 4.1.0에서 로드해 비교한다.
- [x] 수정한 경우 실패했던 검증부터 다시 실행한 뒤 전체 검증을 반복한다. 수치는 기존 허용 범위와 실제 동작으로 판정하고, 차이가 있으면 기록한다. 금지 접촉, 최소 들기 높이, 대기 이동량 등 기존 합격 기준을 유지한다. 기존 검증으로 재발을 잡기 어려운 경우에만 해당 문제의 회귀 테스트를 추가한다.

## 3. 문서 반영과 완료 판정

- [x] 검증 결과에 맞춰 [README.md](../README.md), [개발 환경 명세](env.md), [산출물 목록](register.md)의 현행 개발 버전을 갱신한다. [기존 모델 시험 기록](scene-model-notes.md)의 3.3.7 결과는 보존하고 4.1.0 측정 결과를 버전과 함께 추가한다.
- [x] 최종 잠금 파일로 동기화하고 pytest 및 모든 헤드리스 모델 검증을 다시 실행한다. 버전, 종료 코드, 주요 측정값, 호환성 수정 내역과 GUI 검증 상태를 남긴다. GUI 환경이 없으면 어느 검사가 미확인인지 기록한다.
- [x] `git diff --check`와 `git status --short --branch`를 확인한다. 버전 및 의존성, 관련 문서, 재현된 호환성 수정만 결과에 포함하고, 생성 모델·스크린샷·로그는 작업 트리 밖의 보관본이나 Git이 무시하는 경로에 둔다.
- [x] 4.1.0 설치와 기존 판정 기준 충족을 확인하면 브랜치 검증을 마친다. 기존 경로 검사는 이산 자세의 기하 검사이며 동적 이송과 안착, 실물 로봇은 범위 밖이다. 필수 검증이 통과하지 않으면 실패 명령과 차이를 기록하고 브랜치를 검토 상태로 둔다.

## 실행 결과

- 작업일은 2026-12-04다. `chore/mujoco-4.1.0` 브랜치는 `main`의 `e85aefe2c86ffdabd962bb8bca12c93c7e57c30f`에서 시작했다.
- Ubuntu 24.04, Python 3.12.16, uv 0.13.10에서 비교했다. 새 잠금 파일로 설치한 Python 패키지와 시뮬레이션 엔진 버전은 모두 4.1.0이다. 잠금 파일의 추가·삭제 항목은 MuJoCo 패키지 분리와 전이 의존성 변경에 해당한다.
- 4.1.0의 URDF 가져오기가 만든 제약을 기존 코드가 중복 추가해 단일 병 모델에 10개가 되었다. 기존 관절 쌍의 제약을 재사용하고 프로젝트의 연동 계수와 `solref`를 적용했다. 파지와 장면 모두에서 위치 액추에이터 7개와 중복 없는 연동 제약 5개를 확인했다. 수정한 코드로 3.3.7 단일 병 파지 시험도 다시 통과했다. [MuJoCo 4.1.0 URDF 변환 코드](https://github.com/google-deepmind/mujoco/blob/4.1.0/src/xml/xml_urdf.cc#L192-L213)
- 두 버전에서 pytest 10개와 URDF·장면·경로·파지 검증이 통과했다. 4.1.0의 대기 중 최대 병 이동량은 0.115 mm, 경로는 674개 자세, 파지 유지 구간 최저 높이는 29.42 mm였다. 양손가락 병목 접촉은 500/500 스텝, 받침 접촉은 0/500 스텝이었다. 브랜치의 [모델 시험 기록](scene-model-notes.md)에 버전별 측정값을 남겼다.
- 3.3.7 기준 pytest의 첫 시도에서는 셸의 ROS 2 `PYTHONPATH`로 인해 외부 플러그인 로딩 오류가 발생했다. `env -u PYTHONPATH`로 프로젝트 환경을 분리한 뒤 정상 통과했다.
- 같은 X11/OpenGL 환경에서 두 버전의 장면 PNG, 장면 뷰어, 단일 병 파지 재생과 창 닫기를 확인했다. README의 WSL 전용 Studio 실행 예제는 미검증이다.
- 명령 출력, 종료 코드, PNG 및 중복 제약 재현·수정 로그는 작업 트리 밖 `mujoco-4.1.0-evidence.7W3LUu/`에 보관했다. 그 안의 `baseline/`, `upgraded/`, `final/`에 각각 3.3.7 기준, 수정 전 4.1.0, 수정 후 4.1.0 결과가 있다.
