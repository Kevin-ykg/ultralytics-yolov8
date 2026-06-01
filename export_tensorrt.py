"""
TensorRT 模型导出脚本

【模块职责】
将 PyTorch (.pt) 格式的 YOLOv8-Seg 模型转换为 TensorRT (.engine) 格式。
TensorRT 通过层融合、精度优化、kernel 自动调优等技术，实现 2~5 倍推理加速。

【TensorRT 导出原理】
.pt (PyTorch) → ONNX (中间表示) → TensorRT 优化 → .engine (部署格式)

ultralytics 的 model.export() 内部自动完成上述三步，用户无需手动操作 ONNX。

【关键约束】
1. .engine 文件与 GPU 硬件绑定 — 在 RTX 3060 上导出的不能在 RTX 4090 上用
2. 必须在目标部署 GPU 上执行导出（Docker 容器内导出最佳）
3. 导出过程需要 5~15 分钟，显存占用较高
4. TensorRT 10.x 不支持 dynamic batch 导出 (Range 算子兼容性问题)
   如需动态 batch，可用 trtexec 两步法 (见下方说明)

【精度说明】
- FP32: 默认精度，与 PyTorch 完全一致
- FP16 (half): 推荐。计算量减半，精度损失可忽略 (< 0.1% mAP)
- INT8: 最快，但需要标定数据集，精度可能有明显下降

【使用方式】
    # 本地导出 (需有 NVIDIA GPU + TensorRT)
    python export_tensorrt.py --model yolov8n-seg.pt --half

    # Docker 容器内导出 (推荐，保证环境一致)
    docker run -it --gpus all -v $(pwd):/workspace yolov8-seg-service bash
    python export_tensorrt.py --model /workspace/yolov8n-seg.pt --half

    # 如需动态 batch (TRT 10.x 需用 trtexec 两步法):
    # 步骤 1: 导出 ONNX
    python -c "from ultralytics import YOLO; YOLO('model.pt').export(format='onnx', simplify=True, half=True)"
    # 步骤 2: 用 trtexec 转换
    trtexec --onnx=model.onnx --saveEngine=model.engine --fp16
"""

import os
import sys
import time
import argparse
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def check_environment():
    """
    检查导出环境是否满足要求。

    【必要条件】
    1. NVIDIA GPU 可用 (torch.cuda.is_available)
    2. TensorRT Python 包已安装
    3. 足够的 GPU 显存 (建议 >= 4GB 空闲)
    """
    import torch

    # 检查 GPU
    if not torch.cuda.is_available():
        logger.error("❌ 未检测到 NVIDIA GPU。TensorRT 导出需要 GPU。")
        sys.exit(1)

    gpu_name = torch.cuda.get_device_name(0)
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
    logger.info("GPU: %s (%.1f GB)", gpu_name, gpu_mem)

    # 检查 TensorRT
    try:
        import tensorrt as trt
        logger.info("TensorRT: %s", trt.__version__)
    except ImportError:
        logger.warning(
            "⚠️ TensorRT Python 包未安装。ultralytics 会尝试自动安装，"
            "若失败请手动执行: pip install tensorrt-cu12 tensorrt-lean-cu12 tensorrt-dispatch-cu12"
        )

    # 检查 CUDA 版本
    logger.info("CUDA: %s", torch.version.cuda)
    logger.info("PyTorch: %s", torch.__version__)


def export_model(
    model_path: str,
    half: bool = True,
    int8: bool = False,
    imgsz: int = 640,
    dynamic: bool = False,
    device: int = 0,
) -> str:
    """
    将 PyTorch 模型导出为 TensorRT engine。

    Parameters
    ----------
    model_path : str
        PyTorch 模型路径 (.pt 文件)。
    half : bool
        启用 FP16 半精度 (推荐，2~3 倍加速，精度损失可忽略)。
    int8 : bool
        启用 INT8 量化 (需标定数据集，此处仅预留接口)。
    imgsz : int
        模型输入尺寸。必须与推理时的 imgsz 一致。
    dynamic : bool
        是否支持动态 batch size。
        注意: TensorRT 10.x 对 dynamic 支持有兼容性问题 (Range 算子)，
        默认关闭。如需动态 batch，建议用 trtexec 两步法。
        False: 固定 batch=1 (默认，兼容性最好)
        True: 支持可变 batch (可能在 TRT 10.x 上失败)
    device : int
        GPU 设备号。

    Returns
    -------
    str
        导出的 .engine 文件路径。

    【内部过程】
    1. YOLO() 加载 .pt 模型
    2. model.export() 执行:
       a. PyTorch → ONNX (通过 torch.onnx.export)
       b. ONNX → TensorRT engine (通过 TensorRT Builder API)
       c. 保存 .engine 文件 (与 .pt 同目录，扩展名改为 .engine)
    3. 过程中 TensorRT 会自动:
       - 融合 Conv+BN+ReLU 为一个算子
       - 选择最优的卷积算法 (Winograd / FFT / Direct)
       - 按指定精度 (FP16/INT8) 优化权重
    """
    from ultralytics import YOLO

    if not os.path.isfile(model_path):
        logger.error("模型文件不存在: %s", model_path)
        sys.exit(1)

    logger.info("=" * 60)
    logger.info(" TensorRT 模型导出")
    logger.info("=" * 60)
    logger.info("  源模型  : %s", model_path)
    logger.info("  精度    : %s", "FP16" if half else ("INT8" if int8 else "FP32"))
    logger.info("  输入尺寸: %d × %d", imgsz, imgsz)
    logger.info("  动态batch: %s", "是" if dynamic else "否")
    logger.info("  GPU设备 : cuda:%d", device)
    logger.info("")

    # 加载 PyTorch 模型
    model = YOLO(model_path)
    logger.info("模型类别: %s", model.names)

    # 执行导出 (耗时较长，5~15 分钟)
    logger.info("开始导出，请耐心等待...")
    t0 = time.time()

    engine_path = model.export(
        format="engine",      # 导出格式: TensorRT
        half=half,            # FP16 半精度
        int8=int8,            # INT8 量化 (需标定数据)
        imgsz=imgsz,          # 输入尺寸
        dynamic=dynamic,      # 动态 batch
        device=device,        # GPU 设备
        workspace=2,          # 限制编译工作空间为 2GB，防止在 WSL2/容器中因显存不足 (OOM) 导致编译失败
        verbose=True,         # 显示编译时的详细日志与报错细节
    )

    elapsed = time.time() - t0

    # 输出结果
    engine_size_mb = os.path.getsize(engine_path) / 1024**2
    pt_size_mb = os.path.getsize(model_path) / 1024**2

    logger.info("")
    logger.info("=" * 60)
    logger.info(" 导出完成")
    logger.info("=" * 60)
    logger.info("  输出文件: %s", engine_path)
    logger.info("  导出耗时: %.1f 秒", elapsed)
    logger.info("  文件大小: %.1f MB (原 .pt: %.1f MB)", engine_size_mb, pt_size_mb)
    logger.info("")
    logger.info("使用方式:")
    logger.info('  service = YOLOSegService("%s")', engine_path)
    logger.info("")

    return engine_path


def main():
    parser = argparse.ArgumentParser(
        description="将 YOLOv8-Seg PyTorch 模型导出为 TensorRT engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # FP16 导出 (推荐)
  python export_tensorrt.py --model best_seg_m.pt --half

  # 指定输入尺寸
  python export_tensorrt.py --model best_seg_m.pt --half --imgsz 1024
        """,
    )
    parser.add_argument(
        "--model", required=True,
        help="PyTorch 模型路径 (.pt 文件)",
    )
    parser.add_argument(
        "--half", action="store_true", default=True,
        help="启用 FP16 半精度 (默认启用，推荐)",
    )
    parser.add_argument(
        "--no-half", action="store_true",
        help="禁用 FP16，使用 FP32 全精度",
    )
    parser.add_argument(
        "--int8", action="store_true",
        help="启用 INT8 量化 (需标定数据集)",
    )
    parser.add_argument(
        "--imgsz", type=int, default=640,
        help="模型输入尺寸 (默认 640)",
    )
    parser.add_argument(
        "--dynamic", action="store_true", default=False,
        help="支持动态 batch size (TRT 10.x 可能不兼容，默认关闭)",
    )
    parser.add_argument(
        "--no-dynamic", action="store_true",
        help="禁用动态 batch，固定 batch=1 (默认行为)",
    )
    parser.add_argument(
        "--device", type=int, default=0,
        help="GPU 设备号 (默认 0)",
    )
    args = parser.parse_args()

    # 处理互斥参数
    use_half = args.half and not args.no_half
    use_dynamic = args.dynamic and not args.no_dynamic

    # 环境检查
    check_environment()

    # 执行导出
    export_model(
        model_path=args.model,
        half=use_half,
        int8=args.int8,
        imgsz=args.imgsz,
        dynamic=use_dynamic,
        device=args.device,
    )


if __name__ == "__main__":
    main()
