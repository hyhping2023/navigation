ARG BASE_IMAGE=ros:noetic-ros-base-focal
FROM ${BASE_IMAGE}
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN rm -f /etc/apt/apt.conf.d/docker-clean && \
    sed -i 's,http://archive.ubuntu.com,https://archive.ubuntu.com,g; s,http://security.ubuntu.com,https://security.ubuntu.com,g' /etc/apt/sources.list && \
    apt-get -o Acquire::Retries=3 update && DEBIAN_FRONTEND=noninteractive apt-get -o Acquire::Retries=3 -o Acquire::https::Timeout=30 install -y --no-install-recommends \
    build-essential cmake git ca-certificates libarmadillo-dev libompl-dev \
    ros-noetic-pcl-ros ros-noetic-cv-bridge ros-noetic-tf ros-noetic-cmake-modules \
    ros-noetic-visualization-msgs ros-noetic-message-filters \
    python3-numpy python3-scipy python3-yaml && rm -rf /var/lib/apt/lists/* /var/cache/apt/archives/*.deb
RUN git clone --recursive --depth 1 --branch v0.6.3 https://github.com/osqp/osqp.git /tmp/osqp && \
    cmake -S /tmp/osqp -B /tmp/osqp/build -DBUILD_SHARED_LIBS=ON -DUNITTESTS=OFF && \
    cmake --build /tmp/osqp/build -j4 && cmake --install /tmp/osqp/build && \
    git clone --depth 1 --branch v0.8.1 https://github.com/robotology/osqp-eigen.git /tmp/osqp-eigen && \
    cmake -S /tmp/osqp-eigen -B /tmp/osqp-eigen/build -DBUILD_TESTING=OFF && \
    cmake --build /tmp/osqp-eigen/build -j4 && cmake --install /tmp/osqp-eigen/build && \
    ldconfig && rm -rf /tmp/osqp /tmp/osqp-eigen
WORKDIR /workspace
CMD ["bash"]
