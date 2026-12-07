# Reproducible environment for codec-in-the-loop.
# Driver libraries (NVENC, NVDEC, CUDA) are injected by the NVIDIA container
# runtime, so no NVIDIA SDK content is baked into the image.
#
#   docker build -f docker/Dockerfile -t cil .
#   docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=compute,video,utility \
#       -v "$PWD/cache:/work/cache" -v "$PWD/results:/work/results" cil cil env
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl xz-utils git build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.13 /uv /usr/local/bin/uv

WORKDIR /work
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY cil ./cil
RUN uv sync --frozen --extra sim --extra gpu

COPY scripts ./scripts
# Installed outside cache/ so a bind mount over /work/cache does not hide it.
RUN scripts/fetch_ffmpeg.sh && mv cache/tools/ffmpeg /opt/ffmpeg && rm -rf cache
ENV CIL_FFMPEG=/opt/ffmpeg/bin/ffmpeg CIL_FFPROBE=/opt/ffmpeg/bin/ffprobe

COPY . .
ENV PATH="/work/.venv/bin:$PATH"
CMD ["cil", "env"]
