"""
模型性能基准测试脚本

【模块职责】
对比 PyTorch (.pt) 和 TensorRT (.engine) 模型的推理性能，
输出结构化的基准测试报告，帮助评估 TensorRT 加速效果。

【测试指标】
- 模型加载 + 预热耗时
- 单张推理延迟 (ms)
- 批量推理吞吐量 (images/s)
- GPU 显存占用 (MB)

【使用方式】
    # 对比两种模型
    python benchmark_models.py --pt best_seg_m.pt --engine best_seg_m.engine

    # 只测试 TensorRT
    python benchmark_models.py --engine best_seg_m.engine

    # 自定义测试参数
    python benchmark_models.py --pt best_seg_m.pt --engine best_seg_m.engine \\
        --rounds 50 --batch-size 8 --imgsz 640
"""

"""
1. 启动临时测试容器并挂载当前目录
(这里用 -v "%cd%":/workspace 把您当前 Windows 所在的目录映射到了容器的 /workspace 里)
docker run -it --rm --gpus all -v "%cd%":/workspace yolov8-seg-service bash
执行后，您的命令行就进入了 Linux 容器内部。

2. 在容器内执行基准测试
因为整个项目目录都挂载在了 /workspace 下，所以您可以直接指定这两个文件：
python benchmark_models.py --pt /workspace/yolov8n-seg.pt --engine /workspace/yolov8n-seg.engine --image /workspace/bus.jpg
"""



import os
import time
import argparse
import logging
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    """单个模型的基准测试结果"""
    model_path: str                    # 模型文件路径
    model_format: str                  # "PyTorch" 或 "TensorRT"
    load_time_s: float                 # 模型加载 + 预热耗时 (秒)
    single_avg_ms: float               # 单张推理平均延迟 (ms)
    single_min_ms: float               # 单张推理最小延迟 (ms)
    single_max_ms: float               # 单张推理最大延迟 (ms)
    batch_total_ms: float              # 批量推理总耗时 (ms)
    batch_throughput: float            # 批量推理吞吐量 (images/s)
    gpu_memory_mb: float               # GPU 显存占用 (MB)
    num_detections: int                # 检测目标数 (用于验证结果一致性)


def get_gpu_memory_mb() -> float:
    """获取当前 GPU 显存占用 (MB)"""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024**2
    return 0.0


def benchmark_model(
    model_path: str,
    test_image: np.ndarray,
    rounds: int = 30,
    batch_size: int = 8,
    imgsz: int = 640,
    warmup_rounds: int = 5,
) -> BenchmarkResult:
    """
    对指定模型执行基准测试。

    Parameters
    ----------
    model_path : str
        模型文件路径 (.pt 或 .engine)。
    test_image : np.ndarray
        测试用 BGR 图像。
    rounds : int
        单张推理测试轮次 (去除预热后的有效测量次数)。
    batch_size : int
        批量推理时每批图像数。
    imgsz : int
        模型输入尺寸。
    warmup_rounds : int
        预热轮次 (不计入统计)。

    Returns
    -------
    BenchmarkResult
        基准测试结果。
    """
    from yolo_seg_service import YOLOSegService

    model_format = "TensorRT" if model_path.endswith(".engine") else "PyTorch"
    logger.info("测试模型: %s [%s]", model_path, model_format)

    # ---- 1. 模型加载 + 预热计时 ----
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    service = YOLOSegService(model_path, imgsz=imgsz)
    load_time = time.perf_counter() - t0
    logger.info("  加载耗时: %.2f s", load_time)

    # ---- 2. 额外预热 (确保 GPU 达到稳定状态) ----
    for _ in range(warmup_rounds):
        service.predict(test_image, return_mask=False)

    # ---- 3. 单张推理基准 ----
    single_times = []
    num_detections = 0

    for i in range(rounds):
        # 使用 CUDA event 计时（比 time.perf_counter 更准确）
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t_start = time.perf_counter()
        result = service.predict(test_image, return_mask=False)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t_end = time.perf_counter()
        single_times.append((t_end - t_start) * 1000)  # ms
        num_detections = len(result.detections)

    single_avg = sum(single_times) / len(single_times)
    single_min = min(single_times)
    single_max = max(single_times)

    logger.info("  单张推理: avg=%.1f ms, min=%.1f ms, max=%.1f ms",
                single_avg, single_min, single_max)

    # ---- 4. 批量推理基准 ----
    # 用测试图像复制 batch_size * 4 张，模拟批量推理
    batch_images = [test_image] * (batch_size * 4)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t_batch_start = time.perf_counter()
    batch_results = service.predict_batch(
        batch_images, batch_size=batch_size, return_mask=False
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    batch_total_ms = (time.perf_counter() - t_batch_start) * 1000
    batch_throughput = len(batch_images) / (batch_total_ms / 1000)

    logger.info("  批量推理: %d 张, 总耗时 %.1f ms, 吞吐量 %.1f img/s",
                len(batch_images), batch_total_ms, batch_throughput)

    # ---- 5. GPU 显存 ----
    gpu_mem = get_gpu_memory_mb()
    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / 1024**2
        logger.info("  显存占用: %.1f MB (峰值 %.1f MB)", gpu_mem, peak_mem)

    return BenchmarkResult(
        model_path=model_path,
        model_format=model_format,
        load_time_s=load_time,
        single_avg_ms=single_avg,
        single_min_ms=single_min,
        single_max_ms=single_max,
        batch_total_ms=batch_total_ms,
        batch_throughput=batch_throughput,
        gpu_memory_mb=gpu_mem,
        num_detections=num_detections,
    )


def print_comparison(pt_result: Optional[BenchmarkResult], engine_result: Optional[BenchmarkResult]):
    """打印对比报告"""
    results = [r for r in [pt_result, engine_result] if r is not None]
    if not results:
        return

    print("\n" + "=" * 70)
    print(" 性能基准测试报告")
    print("=" * 70)

    # GPU 信息
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  GPU: {gpu_name} ({gpu_mem:.1f} GB)")
        print(f"  CUDA: {torch.version.cuda}")

    print()
    print(f"  {'指标':<20} ", end="")
    for r in results:
        print(f"{'[' + r.model_format + ']':>15} ", end="")
    if len(results) == 2:
        print(f"{'加速比':>10}", end="")
    print()
    print("  " + "-" * 65)

    # 各指标对比
    metrics = [
        ("加载 + 预热 (s)", "load_time_s", "{:.2f}", False),
        ("单张推理 avg (ms)", "single_avg_ms", "{:.1f}", True),
        ("单张推理 min (ms)", "single_min_ms", "{:.1f}", True),
        ("单张推理 max (ms)", "single_max_ms", "{:.1f}", True),
        ("批量吞吐 (img/s)", "batch_throughput", "{:.1f}", False),
        ("显存占用 (MB)", "gpu_memory_mb", "{:.1f}", False),
        ("检测目标数", "num_detections", "{:d}", False),
    ]

    for label, attr, fmt, show_speedup in metrics:
        print(f"  {label:<20} ", end="")
        values = []
        for r in results:
            val = getattr(r, attr)
            values.append(val)
            print(f"{fmt.format(val):>15} ", end="")
        if show_speedup and len(values) == 2 and values[1] > 0:
            speedup = values[0] / values[1]
            print(f"{speedup:>9.2f}×", end="")
        elif not show_speedup and len(values) == 2 and attr == "batch_throughput" and values[0] > 0:
            speedup = values[1] / values[0]
            print(f"{speedup:>9.2f}×", end="")
        print()

    print("  " + "-" * 65)

    if len(results) == 2:
        speedup = results[0].single_avg_ms / results[1].single_avg_ms
        print(f"\n  ★ TensorRT 相比 PyTorch 单张推理加速: {speedup:.2f}×")
        print(f"  ★ 检测结果一致性: {'✅ 一致' if results[0].num_detections == results[1].num_detections else '⚠️ 不一致 (精度差异导致)'}")

    print()


def main():
    parser = argparse.ArgumentParser(
        description="YOLOv8-Seg 模型性能基准测试",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 对比测试
  python benchmark_models.py --pt yolov8n-seg.pt --engine yolov8n-seg.engine

  # 只测 TensorRT
  python benchmark_models.py --engine best_seg_m.engine --rounds 50

  # 自定义测试图像
  python benchmark_models.py --pt model.pt --image test.jpg
        """,
    )
    parser.add_argument("--pt", help="PyTorch 模型路径 (.pt)")
    parser.add_argument("--engine", help="TensorRT 模型路径 (.engine)")
    parser.add_argument("--image", help="测试图像路径 (默认使用 640×640 随机图像)")
    parser.add_argument("--rounds", type=int, default=30, help="单张推理测试轮次 (默认 30)")
    parser.add_argument("--batch-size", type=int, default=8, help="批量推理 batch size (默认 8)")
    parser.add_argument("--imgsz", type=int, default=640, help="模型输入尺寸 (默认 640)")
    args = parser.parse_args()

    if not args.pt and not args.engine:
        parser.error("请至少指定一个模型: --pt 或 --engine")

    # 准备测试图像
    if args.image and os.path.isfile(args.image):
        test_image = cv2.imread(args.image)
        if test_image is None:
            parser.error(f"无法读取图像，请检查路径: {args.image}")
        logger.info("测试图像: %s (%dx%d)", args.image, test_image.shape[1], test_image.shape[0])
    else:
        # 生成随机测试图像 (与模型输入尺寸一致)
        test_image = np.random.randint(0, 255, (args.imgsz, args.imgsz, 3), dtype=np.uint8)
        logger.info("测试图像: 随机生成 %d×%d", args.imgsz, args.imgsz)

    # 执行基准测试
    pt_result = None
    engine_result = None

    if args.pt:
        pt_result = benchmark_model(
            args.pt, test_image,
            rounds=args.rounds, batch_size=args.batch_size, imgsz=args.imgsz,
        )

    if args.engine:
        engine_result = benchmark_model(
            args.engine, test_image,
            rounds=args.rounds, batch_size=args.batch_size, imgsz=args.imgsz,
        )

    # 打印对比报告
    print_comparison(pt_result, engine_result)


if __name__ == "__main__":
    main()
