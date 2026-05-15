# TensorRT 加速使用指南

## 概述

将 YOLOv8-Seg 模型从 PyTorch (`.pt`) 转换为 TensorRT (`.engine`) 格式，
通过层融合、FP16 精度优化、kernel 自动调优等技术实现 **2~5 倍推理加速**。

### 加速原理

| 优化技术 | 说明 |
|---------|------|
| **层融合** | 合并 Conv+BN+ReLU 为单个算子，减少 kernel 启动开销 |
| **FP16 精度** | 16 位浮点代替 32 位，计算量减半，精度损失 < 0.1% mAP |
| **Kernel 调优** | 针对目标 GPU 自动选择最优算法 (Winograd/FFT/Direct) |
| **内存优化** | 减少中间结果的显存占用，支持更大 batch |

### 约束条件

> **⚠️ 硬件绑定**：`.engine` 文件与 GPU 架构绑定。在 RTX 3060 上导出的不能在 RTX 4090 上使用。
> 必须在目标部署 GPU 上执行导出。

---

## 快速开始
重建 Docker 镜像：docker build -t yolov8-seg-service .
### 1. 在 Docker 容器内导出 (推荐)

```bash
# 启动带 GPU 的容器 (交互模式)
# docker run     → 创建并启动一个新容器
#   -it          → -i (交互模式，保持 stdin 打开) + -t (分配伪终端，让你能输入命令)
#   --gpus all   → 将宿主机所有 GPU 暴露给容器 (需要 nvidia-container-toolkit)
#   -v D:/models:/workspace
#                → 卷挂载: 将宿主机 D:/models 目录映射到容器内 /workspace
#                  容器内对 /workspace 的读写 = 直接操作宿主机 D:/models
#                  这样导出的 .engine 文件会直接保存到宿主机，容器删除后不丢失
#   yolov8-seg-service → 使用的 Docker 镜像名称
#   bash         → 覆盖默认 CMD，启动 bash shell 而非 FastAPI 服务
docker run -it --gpus all -v D:/models:/workspace yolov8-seg-service bash

# 容器内执行导出
# python export_tensorrt.py   → 执行导出脚本
#   --model /workspace/yolov8n-seg.pt
#          → 指定 PyTorch 源模型路径 (通过卷挂载访问宿主机文件)
#   --half → 启用 FP16 半精度 (推荐，2~3 倍加速，精度损失可忽略)
python export_tensorrt.py --model /workspace/yolov8n-seg.pt --half

# 导出完成后，.engine 文件自动保存在 .pt 同目录:
#   /workspace/yolov8n-seg.engine → 即宿主机 D:/models/yolov8n-seg.engine
exit
```

### 1b. 不挂载，直接对镜像内模型导出 (docker commit)

不需要宿主机上的模型文件，直接对 `docker build` 时 COPY 进镜像的 `model.pt` 进行导出，
然后用 `docker commit` 将导出结果固化为新镜像。

```bash
# 步骤 1: 启动容器 (不挂载卷，用镜像内已有的 model.pt)
# --name yolo-export → 给容器命名，方便后续 docker commit 引用
docker run -it --gpus all --name yolo-export yolov8-seg-service bash

# 步骤 2: 容器内导出 (model.pt 是 Dockerfile 构建时 COPY 进来的，位于 /app/)
python export_tensorrt.py --model ./yolov8n-seg.pt --half
# → 在 /app/ 目录下生成 model.engine 文件

# 步骤 3: 退出容器 (容器停止但未删除，文件仍保留在容器文件系统中)
exit

# 步骤 4: 将容器当前状态保存为新镜像
# docker commit → 将容器的文件系统快照保存为一个新的 Docker 镜像
#   -c 'ENV YOLO_MODEL=./model.engine'
#      → 修改新镜像的环境变量，让服务启动时加载 .engine 而非 .pt
#   yolo-export         → 源容器名称
#   yolov8-seg-trt      → 新镜像名称 (包含 .engine 的加速版本)
docker commit -c "ENV YOLO_MODEL=./model.engine" yolo-export yolov8-seg-trt

# 步骤 5: 用新镜像启动服务 (.engine 已固化在镜像内，无需挂载)
docker run -d --gpus all -p 8000:8000 --name yolo-server yolov8-seg-trt

# 清理临时导出容器 (新镜像已保存，不再需要)
docker rm yolo-export
```

> **两种方式对比**
>
> | | 方式 1a (卷挂载) | 方式 1b (docker commit) |
> |---|---|---|
> | .engine 保存位置 | 宿主机目录 | 固化在新镜像内 |
> | 部署时额外文件 | 需要挂载 .engine | 不需要，镜像自包含 |
> | 适用场景 | 开发调试、频繁更换模型 | 生产部署、一次性打包 |

### 2. 本地导出 (需安装 TensorRT)

```bash
# 安装 TensorRT Python 包
pip install tensorrt-cu12 tensorrt-lean-cu12 tensorrt-dispatch-cu12

# 导出
python export_tensorrt.py --model best_seg_m.pt --half --dynamic --imgsz 640
```

### 3. 使用 TensorRT 模型

```python
from yolo_seg_service import YOLOSegService

# 直接替换模型路径，其余代码不变
service = YOLOSegService("best_seg_m.engine")
result = service.predict(image)
```

### 4. Docker 部署 TensorRT 模型

```bash
# 方式一：构建时打包 .engine 文件
docker build --build-arg MODEL=best_seg_m.engine -t yolov8-trt .

# 方式二：运行时挂载 + 环境变量切换
docker run -d --gpus all -p 8000:8000 \
    -v D:/models/best_seg_m.engine:/app/model.engine \
    -e YOLO_MODEL=./model.engine \
    yolov8-seg-service
```

---

## 性能基准测试

```bash
# 对比 PyTorch 和 TensorRT 性能
python benchmark_models.py --pt best_seg_m.pt --engine best_seg_m.engine

# 只测试 TensorRT
python benchmark_models.py --engine best_seg_m.engine --rounds 50

# 指定测试图像
python benchmark_models.py --pt model.pt --engine model.engine --image test.jpg
```

输出示例：
```
  ══════════════════════════════════════════════════════════════
   性能基准测试报告
  ══════════════════════════════════════════════════════════════
    GPU: NVIDIA GeForce RTX 3060 (12.0 GB)

    指标                     [PyTorch]     [TensorRT]    加速比
    ─────────────────────────────────────────────────────────────
    加载 + 预热 (s)              5.20           8.50
    单张推理 avg (ms)           12.5            4.2      2.98×
    批量吞吐 (img/s)            85.0          245.0      2.88×
    显存占用 (MB)              850.0          520.0
```

---

## 导出参数说明

| 参数 | 默认值 | 说明 |
|------|-------|------|
| `--model` | 必填 | PyTorch 模型路径 (.pt) |
| `--half` | 启用 | FP16 半精度 (推荐，几乎无精度损失) |
| `--no-half` | - | 禁用 FP16，使用 FP32 全精度 |
| `--int8` | 禁用 | INT8 量化 (需标定数据集) |
| `--imgsz` | 640 | 模型输入尺寸 (必须与推理时一致) |
| `--dynamic` | 启用 | 支持动态 batch size (切片推理需要) |
| `--no-dynamic` | - | 固定 batch=1 |
| `--device` | 0 | GPU 设备号 |

---

## 常见问题

### Q: 导出时报错 "TensorRT not found"
**A:** 安装 TensorRT Python 包：
```bash
pip install tensorrt-cu12 tensorrt-lean-cu12 tensorrt-dispatch-cu12
```

### Q: .engine 文件在另一台机器上无法加载
**A:** TensorRT engine 与 GPU 架构绑定，需在目标 GPU 上重新导出。

### Q: 导出后检测结果数量不一致
**A:** FP16 精度略有差异，可能导致边界置信度的检测结果被过滤。
属于正常现象，不影响实际应用。可适当降低 `conf` 阈值。

### Q: 导出过程很慢 (超过 15 分钟)
**A:** TensorRT 在首次导出时需要尝试所有可能的算法组合以找到最优方案。
这是正常现象，只需导出一次，后续加载 .engine 文件只需几秒。

### Q: 显存不足 (OOM)
**A:** 导出过程显存需求较高。关闭其他 GPU 应用，或使用较小的 `--imgsz`。

---

## 文件说明

| 文件 | 用途 |
|------|------|
| `export_tensorrt.py` | TensorRT 模型导出脚本 |
| `benchmark_models.py` | 性能基准测试对比脚本 |
| `yolo_seg_service.py` | 核心推理服务 (自动识别 .pt / .engine) |
| `Dockerfile` | 已包含 TensorRT 运行时安装 |
