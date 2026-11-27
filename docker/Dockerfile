# COGNITUS on x86 (CPU): simulation and development.
#
#   docker compose build cognitus
#
# ROS 2 Humble on Ubuntu 22.04.  Model weights are not baked in; they are
# mounted at /models (scripts/download_models.sh fetches them).
FROM ros:humble-ros-base

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics HF_HUB_DISABLE_TELEMETRY=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pip python3-colcon-common-extensions libportaudio2 libgl1 libglib2.0-0 git curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Speech synthesis: the official Piper binary (its own ONNX Runtime and espeak-ng), pinned by sha256;
# cognitus_voice finds it through COGNITUS_PIPER_BIN.  Voices stay in /models/piper.
ARG PIPER_RELEASE=2023.11.14-2
ARG PIPER_SHA256=a50cb45f355b7af1f6d758c1b360717877ba0a398cc8cbe6d2a7a3a26e225992
RUN curl -fsSL -o /tmp/piper.tar.gz \
        https://github.com/rhasspy/piper/releases/download/${PIPER_RELEASE}/piper_linux_x86_64.tar.gz \
 && echo "${PIPER_SHA256}  /tmp/piper.tar.gz" | sha256sum -c - \
 && mkdir -p /opt/piper && tar -xzf /tmp/piper.tar.gz -C /opt/piper --strip-components=1 \
 && rm /tmp/piper.tar.gz && /opt/piper/piper --help > /dev/null
ENV COGNITUS_PIPER_BIN=/opt/piper/piper

COPY docker/requirements.txt /tmp/requirements.txt
RUN python3 -m pip install --upgrade pip==24.3.1 \
 && python3 -m pip install --ignore-installed --extra-index-url https://download.pytorch.org/whl/cpu \
        -r /tmp/requirements.txt

WORKDIR /workspace
COPY src ./src
RUN . /opt/ros/humble/setup.sh && colcon build --packages-up-to cognitus_integration \
        --event-handlers console_direct- && rm -rf build log

COPY docker/entrypoint.sh /entrypoint.sh
COPY deploy/fastdds.xml /etc/cognitus/fastdds.xml
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
