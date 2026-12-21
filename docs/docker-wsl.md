# WSL2에서 Docker 개발 환경 실행

Windows에서 WSL과 WSLg를 업데이트하고 Ubuntu 24.04 배포판과 WSL 지원 NVIDIA 드라이버를 준비한다. Docker Desktop의 WSL2 엔진을 켜고 **Settings → Resources → WSL Integration**에서 Ubuntu 24.04를 활성화한다. Windows의 VS Code에는 WSL과 Dev Containers 확장을 설치한다. [Docker Desktop WSL 안내](https://docs.docker.com/desktop/features/wsl/) · [Docker Desktop GPU 안내](https://docs.docker.com/desktop/features/gpu/)

Ubuntu 24.04 터미널에서 홈 디렉터리 아래에 저장소를 복제한다. [공통 준비 절차](docker.md#이미지-빌드와-볼륨-준비)를 마친 **같은 Bash 터미널**에서 아래 명령을 실행한다. `/mnt/wslg`, `/usr/lib/wsl/lib`, `/dev/dxg`가 있어야 한다.

```bash
docker run -d --name multi-ppp-dev \
  --mount "type=bind,src=$PWD,dst=/workspace" "${ppp_volumes[@]}" \
  --gpus all --device=/dev/dxg \
  --env NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  --env DISPLAY \
  --env LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
  --env GALLIUM_DRIVER=d3d12 --env __GLX_VENDOR_LIBRARY_NAME=mesa \
  --env MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA \
  --mount type=bind,src=/tmp/.X11-unix,dst=/tmp/.X11-unix,readonly \
  --mount type=bind,src=/mnt/wslg,dst=/mnt/wslg,readonly \
  --mount type=bind,src=/usr/lib/wsl,dst=/usr/lib/wsl,readonly \
  multi-ppp:jazzy sleep infinity
```

컨테이너에 NVIDIA GPU가 연결됐는지와 WSLg에서 OpenGL이 가속되는지 각각 확인한다.

```bash
docker exec multi-ppp-dev nvidia-smi --query-gpu=name --format=csv,noheader
docker exec multi-ppp-dev glxinfo -B
```

Ubuntu 터미널에서 `code .`을 실행해 WSL 창을 열고, [VS Code 접속 및 실행](docker.md#vs-code-접속-및-실행) 절차를 따른다.

`glxinfo -B`의 렌더러가 `D3D12 (NVIDIA …)`인지 확인하고 MuJoCo Viewer가 열리는지 확인한다. `llvmpipe`는 소프트웨어 렌더링이다. WSLg 경로나 장치 연결에서 오류가 나면 WSL 업데이트 상태와 Ubuntu 24.04 배포판의 Docker Desktop 연동 설정을 확인한다. 이 절차는 Ubuntu 네이티브 개발 PC에서 문법과 이미지 내 D3D12 드라이버를 확인했으며, WSL2와 Docker Desktop에서의 실행은 검증 대기 중이다. [Microsoft WSLg 컨테이너 예제](https://github.com/microsoft/wslg/blob/main/samples/container/Containers.md)
