# 使用NVIDIA官方的CUDA镜像作为基础，这包含了驱动和运行环境
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

# 防止在安装过程中出现交互式提示
ENV DEBIAN_FRONTEND=noninteractive

# 安装Python, pip和一些必要的系统库
RUN apt-get update && apt-get install -y \
    python3.11 \
    python3-pip \
    python3.11-venv \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# 将python3.11设置为默认的python
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

# 设置工作目录
WORKDIR /app

# 复制依赖文件并安装
COPY requirements.txt .
# 特别注意：为CUDA 12.1安装对应的torch版本
RUN pip3 install --no-cache-dir -r requirements.txt
RUN pip3 install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 复制你所有的项目文件到容器中
COPY . .

# 暴露API服务的端口
EXPOSE 8000

# 容器启动时运行的命令
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]