# Simple Dockerfile template: modify CUDA base image and python version as needed
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y git python3 python3-venv python3-pip build-essential
RUN python3 -m pip install --upgrade pip

WORKDIR /app
COPY requirements.txt /app/
RUN pip install -r requirements.txt

# Expect user to mount model dirs and source code (DeepSeek-V3, Qwen) into container
COPY . /app

CMD [ "bash" ]
