FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# These named build contexts snapshot the exact Blackwell-tested Python
# environment and the locally patched SAM3 source.
ARG UV_PYTHON_ROOT
COPY --from=uv_python / ${UV_PYTHON_ROOT}/
COPY --from=sam3_env / /opt/venv/
COPY --from=sam3_source /sam3/ /opt/sam3/sam3/
COPY . /opt/SAM3-GUI/

ENV PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH="/opt/sam3:/opt/SAM3-GUI" \
    LD_LIBRARY_PATH="" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch

WORKDIR /opt/SAM3-GUI

RUN python -c "import torch; import sam3; import sam3_gui; print(torch.__version__)"

ARG SAM3_GUI_REVISION=unknown
ARG SAM3_SOURCE_REVISION=unknown
ARG SAM3_CHECKPOINT_SHA256=unknown
ENV SAM3_SOURCE_REVISION=${SAM3_SOURCE_REVISION}

LABEL org.opencontainers.image.title="SAM3-GUI" \
      org.opencontainers.image.description="SAM 3.1 GUI and HTTP API for reBot perception clients" \
      org.opencontainers.image.revision="${SAM3_GUI_REVISION}" \
      io.rebot.sam3.source-revision="${SAM3_SOURCE_REVISION}" \
      io.rebot.sam3.checkpoint-sha256="${SAM3_CHECKPOINT_SHA256}"

EXPOSE 8890

HEALTHCHECK --interval=15s --timeout=5s --start-period=120s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8890/api/health', timeout=4).read()"

ENTRYPOINT ["python", "-m", "sam3_gui.cli"]
CMD ["server.name=0.0.0.0", "server.port=8890", "data.root_dir=/data", "sam.checkpoint_path=/models/sam3.1_multiplex.pt", "sam.gpus=[0]", "sam.use_fa3=false"]
