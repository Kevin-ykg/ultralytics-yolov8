# ============================================================================
# YOLOv8-Seg GPU 推理服务 Docker 镜像
#
# 【整体架构说明】
# 本 Dockerfile 构建一个包含 YOLOv8 模型的 GPU 推理服务容器。
# 容器启动后，FastAPI 服务常驻运行，模型一次性加载到 GPU，
# 外部客户端 (C#、Python、curl 等) 通过 HTTP REST API 发送图像并获取推理结果。
#
# 【文件依赖关系】
# Dockerfile → 构建镜像，打包以下文件到容器中：
#   ├── requirements-docker.txt   → Python 依赖列表 (FastAPI, OpenCV, etc.)
#   ├── pyproject.toml + ultralytics/ → YOLOv8 框架源码（作为 pip 包安装）
#   ├── yolo_seg_service.py       → 核心推理服务类 YOLOSegService
#   ├── inference_server.py       → FastAPI HTTP 服务器（REST API 端点定义）
#   ├── tiled_inference.py        → 大图切片推理模块（供 /predict_tiled 端点使用）
#   ├── export_tensorrt.py        → TensorRT 模型导出工具 (容器内导出)
#   ├── benchmark_models.py       → 性能基准测试工具
#   └── model.pt / model.engine   → 模型权重文件（支持 PyTorch 或 TensorRT 格式）
#
# 【构建和运行命令】
#   构建:  docker build -t yolov8-seg-service .
#          docker build --build-arg MODEL=best_seg_s.pt -t yolov8-seg-service .  # 指定模型
#   运行:  docker run -d --gpus all -p 8000:8000 --name yolo-server yolov8-seg-service
#   测试:  curl http://localhost:8000/health
#   文档:  浏览器打开 http://localhost:8000/docs (Swagger UI)
#   停止:  docker stop yolo-server && docker rm yolo-server
#
# 【镜像分层策略】
# Docker 的每条指令 (RUN/COPY) 都会创建一个"层"(layer)。
# 层是缓存的：如果某层的输入没变，Docker 会跳过该层直接使用缓存。
# 因此我们把「不常变动的操作」放在前面 (系统包、PyTorch)，
# 「频繁变动的操作」放在后面 (业务代码、模型文件)，
# 这样修改代码后重新构建只需重建最后几层，大大加快构建速度。
# ============================================================================

# ------ Stage 1: 基础环境 (CUDA + Python) ------
# FROM 指定基础镜像。这里使用 NVIDIA 官方的 CUDA 运行时镜像：
#   - cuda:12.4.1    → CUDA 版本，需与宿主机 GPU 驱动兼容
#   - cudnn          → 包含 cuDNN 库，PyTorch GPU 推理必需
#   - runtime        → 仅包含运行时库（比 devel 小很多），推理够用
#   - ubuntu22.04    → 基础 OS
# AS base 给这个阶段命名（虽然当前只有一个阶段，但保留便于未来多阶段构建）
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 AS base

# 禁止 apt 交互式提示（容器构建时无法手动输入）
ENV DEBIAN_FRONTEND=noninteractive

# 安装 Python 3.10 和系统依赖
# --no-install-recommends: 不安装推荐包，减小镜像体积
# libgl1:       OpenCV 的 GUI 后端依赖（即使 headless 版也需要）
# libglib2.0-0: OpenCV 依赖的 GLib 库
# rm -rf /var/lib/apt/lists/*: 清理 apt 缓存，减小镜像体积
# ln -sf: 创建 python → python3.10 的软链接，方便直接用 `python` 命令
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-venv \
    python3-pip \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3.10 /usr/bin/python

# ------ Stage 2: 安装 Python 依赖 ------
# WORKDIR 设置后续命令的工作目录（不存在会自动创建）
# 容器内所有业务文件都放在 /app 下
WORKDIR /app

# 先安装 PyTorch (单独一步，因为 PyTorch 体积大且版本稳定，利于 Docker 层缓存)
# --index-url: 指定 PyTorch 的 CUDA 12.4 专用索引，确保安装 GPU 版本
# --no-cache-dir: 不缓存下载的包，减小镜像体积
# 注意: torchvision 也一起安装，因为 tiled_inference.py 用到了 torchvision.ops.nms
# 使用国内上海交大 (SJTU) 镜像站加速 PyTorch 下载，防止因大文件（约 2.7GB）网络连接断开 (ProtocolError / IncompleteRead) 导致构建失败
RUN python -m pip install --no-cache-dir --upgrade pip && \
    python -m pip install --no-cache-dir --default-timeout=1000 \
    torch torchvision \
    --index-url https://mirror.sjtu.edu.cn/pytorch-wheels/cu124

# 安装 TensorRT Python 运行时 (用于加载和执行 .engine 模型)
# tensorrt-cu12:          TensorRT 核心库 (CUDA 12.x 版本)
# tensorrt-lean-cu12:     精简运行时 (仅推理，不含构建器，体积更小)
# tensorrt-dispatch-cu12: 版本分发器 (自动选择正确的 TRT 版本)
# 注意: 这些包仅提供 TensorRT 的 Python 绑定，不含 C++ 头文件
# 注意: 这里必须使用 NVIDIA 官方的 PyPI 索引，绝不能用国内镜像源（如阿里云），
# 因为国内镜像源同步不及时会导致 placeholder 占位包与 NVIDIA 真实包版本不匹配，引发 SHA256 校验失败 (Downloaded wheel and sha256 don't match)。
RUN pip install --no-cache-dir \
    tensorrt-cu12 tensorrt-lean-cu12 tensorrt-dispatch-cu12 \
    --extra-index-url https://pypi.nvidia.com

# 安装其余依赖 (含 FastAPI / uvicorn / OpenCV 等)
# COPY 先复制依赖文件，再 RUN 安装 —— 这样只要 requirements-docker.txt 没变，
# 这一层就会被缓存，即使业务代码改了也不需要重新安装依赖
COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt \
    -i https://mirrors.aliyun.com/pypi/simple/

# ------ Stage 3: 安装 ultralytics 源码 ------
# ultralytics (YOLOv8) 以源码方式安装：
# 1. 复制 pyproject.toml (包含包的元信息 and 依赖声明)
# 2. 复制 ultralytics/ 源码目录
# 3. pip install . 以"可编辑"方式安装到 Python 环境
# 为什么不直接 pip install ultralytics？因为我们使用的是本地修改过的版本
COPY pyproject.toml .
COPY ultralytics/ ./ultralytics/
RUN pip install --no-cache-dir . \
    -i https://mirrors.aliyun.com/pypi/simple/

# ------ Stage 4: 复制推理脚本和模型 ------
# 这三个 .py 文件是推理服务的核心业务代码：
#   yolo_seg_service.py   → YOLOSegService 类：模型加载、predict、predict_batch
#   inference_server.py    → FastAPI 服务器：HTTP 端点定义、请求/响应处理
#   tiled_inference.py     → 大图切片推理：切片、坐标映射、跨 tile NMS
COPY yolo_seg_service.py .
COPY inference_server.py .
COPY tiled_inference.py .
# TensorRT 导出和性能测试工具 (可在容器内执行导出)
COPY export_tensorrt.py .
COPY benchmark_models.py .

# 模型权重文件处理：
# ARG 定义构建时参数 (只在 docker build 阶段可用，运行时不可用)
# 支持两种模型格式:
#   .pt     → PyTorch 原生格式 (默认)
#   .engine → TensorRT 加速格式 (需先在容器内导出)
#
# 使用方式:
#   docker build -t yolov8-seg-service .                              # 使用默认 best_seg_m.pt
#   docker build --build-arg MODEL=my_model.engine -t yolov8-trt .   # 使用 TensorRT 模型
#
# COPY ${MODEL} ./model.pt → 将宿主机的模型文件复制到容器内
# 注意: 虽然扩展名统一为 .pt，但 YOLO_MODEL 环境变量可指向任意格式的文件
ARG MODEL=yolov8n-seg.pt
COPY ${MODEL} ./model_src
# 根据构建时传入模型的实际后缀名，动态创建对应的软链接，确保 ultralytics 底层能通过后缀名识别正确的模型格式
RUN if [ "${MODEL##*.}" = "engine" ]; then ln -sf model_src model.engine; else ln -sf model_src model.pt; fi

# 复制默认测试图片 (可用于容器内快速验证推理是否正常)
COPY ultralytics/assets/bus.jpg ./test_images/bus.jpg

# ------ Stage 5: 运行配置 ------
# ENV 设置运行时环境变量 (容器启动后生效，可通过 docker run -e 覆盖)
#
# 环境变量传递链路:
#   docker run -e YOLO_MODEL=xxx
#     → 容器内 ENV YOLO_MODEL=xxx
#       → inference_server.py 中 os.getenv("YOLO_MODEL")
#         → YOLOSegService(model_path=...)
#
# YOLO_MODEL:  模型文件路径（容器内路径）
#              支持 .pt (PyTorch) 和 .engine (TensorRT) 两种格式
#              若容器内导出了 .engine，可通过 docker run -e YOLO_MODEL=./model.engine 切换
# YOLO_DEVICE: 推理设备，空字符串 = 自动检测 (有 GPU 用 GPU，无则 CPU)
# YOLO_CONF:   默认置信度阈值 (客户端未指定时使用)
# YOLO_IOU:    默认 NMS IoU 阈值
# YOLO_IMGSZ:  模型输入尺寸 (YOLO 内部会自动 resize)
# SERVER_HOST: FastAPI 监听地址，0.0.0.0 表示接受所有网络接口的连接
# SERVER_PORT: FastAPI 监听端口
ENV YOLO_MODEL=""
ENV YOLO_DEVICE=""
ENV YOLO_CONF="0.25"
ENV YOLO_IOU="0.7"
ENV YOLO_IMGSZ="640"
ENV SERVER_HOST="0.0.0.0"
ENV SERVER_PORT="8000"

# NVIDIA Container Runtime 配置：
# 这两个环境变量告诉 nvidia-container-runtime 如何向容器暴露 GPU
# NVIDIA_VISIBLE_DEVICES=all → 容器内可见宿主机所有 GPU
# NVIDIA_DRIVER_CAPABILITIES=compute,utility → 启用计算和工具能力 (nvidia-smi 等)
# 注意: 运行时还需要 --gpus all 参数才能真正使用 GPU
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility

# EXPOSE 声明容器要使用的端口（文档性质，不实际开放端口）
# 实际端口映射需要 docker run -p 8000:8000
EXPOSE 8000

# VOLUME 声明匿名卷挂载点
# /app/runs 是推理结果的输出目录，挂载到宿主机可持久化保存结果
# 使用方式: docker run -v /host/output:/app/runs ...
VOLUME /app/runs

# CMD 定义容器启动时执行的默认命令
# 使用 exec 格式 (JSON 数组)：直接执行 python，不经过 shell
# 如果想运行其他脚本，可在 docker run 时覆盖:
#   docker run ... python yolo_seg_service.py         → 运行 demo 脚本
#   docker run ... uvicorn inference_server:app ...     → 用 uvicorn 启动 (支持多 worker)
CMD ["python", "inference_server.py"]
