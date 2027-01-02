FROM ghcr.io/astral-sh/uv:0.13.10 AS uv
FROM ros:jazzy-ros-base

COPY --from=uv /uv /uvx /usr/local/bin/
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake curl git \
    libgl1 libgl1-mesa-dri libglfw3 libglx-mesa0 libegl1 libegl-mesa0 \
    mesa-utils xauth python3-colcon-common-extensions \
    python3-rosdep python3-setuptools python3-pytest \
    ros-jazzy-ament-copyright ros-jazzy-ament-flake8 ros-jazzy-ament-pep257 \
    ros-jazzy-forward-command-controller ros-jazzy-joint-state-broadcaster \
    ros-jazzy-moveit ros-jazzy-rviz2 \
    ros-jazzy-mujoco-ros2-control ros-jazzy-robot-state-publisher \
    ros-jazzy-xacro \
    && rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-jazzy-joint-trajectory-controller \
    && rm -rf /var/lib/apt/lists/*

ARG USER_UID=1000
ARG USER_GID=1000
RUN set -eux; \
    test "$USER_UID" -gt 0; \
    test "$USER_GID" -gt 0; \
    if ! getent group "$USER_GID"; then groupadd --gid "$USER_GID" developer; fi; \
    existing_user="$(getent passwd "$USER_UID" | cut -d: -f1)"; \
    if [ "$existing_user" = ubuntu ]; then \
      usermod --login developer --home /home/developer --move-home --gid "$USER_GID" --shell /bin/bash ubuntu; \
    elif [ -z "$existing_user" ]; then \
      useradd --uid "$USER_UID" --gid "$USER_GID" --create-home --shell /bin/bash developer; \
    else \
      echo "UID $USER_UID is already assigned to $existing_user" >&2; exit 1; \
    fi; \
    install -d -o "$USER_UID" -g "$USER_GID" /workspace; \
    printf '\nsource /opt/ros/jazzy/setup.bash\n' >> /home/developer/.bashrc

ENV HOME=/home/developer \
    UV_PYTHON_INSTALL_DIR=/home/developer/.local/share/uv/python
COPY .python-version /tmp/project-python-version
USER developer
RUN uv python install "$(cat /tmp/project-python-version)"
WORKDIR /workspace
CMD ["bash"]
