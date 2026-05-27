FROM nvidia/cuda:12.6.3-runtime-ubuntu24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    libgl1 \
    libglib2.0-0 \
    libegl1-mesa-dev \
    libgles2-mesa-dev \
    git \
    gcc \
    python3-dev \
    && ln -s /usr/bin/python3 /usr/bin/python \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first (cached unless requirements change)
COPY requirements.txt .
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt

# Install the package itself (fast, no deps)
COPY . .
RUN pip install --no-cache-dir --no-deps --break-system-packages .

ENV DISPLAY=""
ENV PYOPENGL_PLATFORM=egl

CMD ["/bin/bash"]
