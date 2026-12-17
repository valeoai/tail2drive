# syntax=docker/dockerfile:1

FROM carlasim/carla:1.0

USER root
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
    python3 \
    python3-dev \
    python3-pip \
    python3-venv \
    wget \
    curl \
    git \
    build-essential \
    sudo \
    openssh-server \
    rsync \
    libgl1 \
    libglib2.0-0 \
    libpng-dev \
    libtiff-dev \
    vim \
    tmux \
    htop \
    ffmpeg \
    pigz \
    && rm -rf /var/lib/apt/lists/*

RUN rm -f /usr/bin/python && ln -s /usr/bin/python3 /usr/bin/python

# The NVIDIA container runtime mounts the driver libraries but no Vulkan manifest; headless needs the EGL entry point (libGLX_nvidia fails vkCreateInstance without X), and Ubuntu 22.04 ships only Mesa
# ICDs (lavapipe = CPU): give the loader NVIDIA's, and pin it (eval scripts also export VK_ICD_FILENAMES).
RUN mkdir -p /etc/vulkan/icd.d && printf '{\n    "file_format_version" : "1.0.0",\n    "ICD": {\n        "library_path": "libEGL_nvidia.so.0",\n        "api_version" : "1.3.0"\n    }\n}\n' > /etc/vulkan/icd.d/nvidia_icd.json
ENV VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json

COPY release/tail2drive-75/requirements.txt /tmp/tail2drive-requirements.txt
RUN python3 -m pip install --no-cache-dir -r /tmp/tail2drive-requirements.txt

# shapely 1.8 (0.9.15 ran 1.7.1, which has no cp310 wheel) BUILT FROM SOURCE against Ubuntu's GEOS: the manylinux
# wheel bundles its own GEOS, and once it is imported torch's CUDA init fails ("random_device could not be read"
# or a segfault) -- Bench2Drive imports shapely before SimLingo moves its model to the GPU (2026-11-24).
RUN apt-get update && apt-get install -y libgeos-dev && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --no-cache-dir "cython<3" \
    && python3 -m pip install --no-cache-dir --no-binary shapely --no-build-isolation --no-deps "shapely==1.8.5.post1"

# CARLA's 1.0 client wheel, from the package itself (PyPI as a fallback)
RUN set -e; w=$(ls /workspace/PythonAPI/carla/dist/carla-*cp310*.whl 2>/dev/null | head -n 1); \
    if [ -n "$w" ]; then python3 -m pip install --no-cache-dir --no-deps "$w"; \
    else python3 -m pip install --no-cache-dir --no-deps carla==1.0; fi; \
    python3 -c "import carla, numpy, torch; print('carla', carla.__file__, 'numpy', numpy.__version__, 'torch', torch.__version__)"

# AdditionalMaps content pack (Town01-07_Opt, Town11, Town13, Town_C, Mine_01, Eixample), required for the benchmark routes.
RUN set -e; cp=$(ls /workspace/Tools/carla_pack.py 2>/dev/null || find /workspace -maxdepth 4 -name carla_pack.py | head -n 1); \
    echo "carla_pack: ${cp:-NOT FOUND}"; \
    test -n "$cp"; \
    wget -q --timeout=60 https://downloads.carlasim.com/Linux/AdditionalMaps_1.0.tar.gz -O /tmp/AdditionalMaps_1.0.tar.gz; \
    python3 "$cp" install /tmp/AdditionalMaps_1.0.tar.gz --server /workspace; \
    rm -f /tmp/AdditionalMaps_1.0.tar.gz

# the engine writes its logs/config under Saved/ (the container may run as any user, the package belongs to carla)
RUN mkdir -p /workspace/CarlaUnreal/Saved && chmod -R a+rwX /workspace/CarlaUnreal/Saved

ENV CARLA_ROOT=/workspace CARLA_VERSION=1.0 CORNER_VK_READY=1 PYTHONNOUSERSITE=1

COPY tools/install_tail2drive_runtime.py /opt/tail2drive/tools/install_tail2drive_runtime.py
COPY release/tail2drive-75/standalone-runtime.patch /opt/tail2drive/release/tail2drive-75/standalone-runtime.patch
RUN python3 /opt/tail2drive/tools/install_tail2drive_runtime.py
ENV CORNER_RUNTIME=/opt/tail2drive/.runtime/carla-garage/Bench2Drive

USER carla
CMD ["bash"]
