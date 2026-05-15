"""
YOLOv8-Seg 推理服务模块

【模块职责】
本模块是整个推理服务的核心。它封装了 YOLOv8 实例分割模型的加载和推理逻辑，
对上层提供简洁的 Python 函数级接口 (predict / predict_batch)。

【在部署架构中的位置】
    ┌──────────────────────────────────────────────────────────┐
    │  C# 客户端 (YoloSegClient.cs)                            │
    │    ↓ HTTP POST (multipart/form-data)                    │
    │  FastAPI 服务器 (inference_server.py)                     │
    │    ↓ 调用 Python 方法                                    │
    │  ★ 推理服务 (yolo_seg_service.py)  ← 本文件             │
    │    ↓ 调用 ultralytics YOLO API                          │
    │  ultralytics / PyTorch / CUDA                           │
    └──────────────────────────────────────────────────────────┘

【设计决策】
- 模型在 __init__ 中一次性加载，后续推理复用同一实例 → 避免重复加载开销
- predict 和 predict_batch 分开 → 单张推理更简洁，批量推理优化 GPU 利用率
- 返回结构化的 dataclass → 类型安全，IDE 友好，易于序列化
- 支持 return_mask 参数 → 按需返回二值掩码，节省内存和传输开销

Usage:
    from yolo_seg_service import YOLOSegService

    # PyTorch 模型
    service = YOLOSegService("yolov8n-seg.pt")

    # TensorRT 模型 (需先用 export_tensorrt.py 导出)
    service = YOLOSegService("yolov8n-seg.engine")

    result = service.predict(image)
    results = service.predict_batch([img1, img2, img3])
"""

import os
import time
import logging
from typing import List, Optional, Dict
from dataclasses import dataclass, field  # Python 标准库：用于定义数据类

import cv2
import numpy as np
import torch
from ultralytics import YOLO  # ultralytics 官方库：YOLOv8 模型加载与推理

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------
# 使用 @dataclass 代替普通 class，自动生成 __init__、__repr__ 等方法，
# 代码更简洁且类型提示更清晰。

@dataclass
class Detection:
    """
    单个检测目标的结构化结果

    【字段对应关系】
    Python Detection ←→ C# Detection (Models.cs)
    Python Detection ←→ JSON DetectionResponse (inference_server.py)
    """

    class_id: int                         # 类别 ID (如 0=person, 1=bicycle, ...)
    class_name: str                       # 类别名称 (如 "person", "bicycle", ...)
    confidence: float                     # 置信度 (0~1)，模型对该检测的确信程度
    bbox: List[float]                     # 边界框 [x1, y1, x2, y2] 像素坐标 (左上角, 右下角)
    mask_polygon: List[List[float]]       # 分割轮廓点 [[x, y], ...] 像素坐标 (多边形顶点序列)
    # 二值掩码 (H×W)，每个像素 0=背景, 1=目标。
    # repr=False: 不在 print 时输出掩码数据 (太大了)
    mask_binary: Optional[np.ndarray] = field(default=None, repr=False)


@dataclass
class PredictionResult:
    """
    单张图像的完整推理结果

    【字段对应关系】
    Python PredictionResult ←→ C# PredictionResult (Models.cs)
    Python PredictionResult ←→ JSON PredictionResponse (inference_server.py)
    """

    image_shape: tuple                    # 原图尺寸 (H, W)
    detections: List[Detection]           # 检测到的所有目标列表
    annotated_image: np.ndarray           # 带标注的渲染图像 (BGR 格式，由 ultralytics 绘制)
    inference_time_ms: float              # 模型推理耗时 (不含前后处理)


# ---------------------------------------------------------------------------
# 推理服务
# ---------------------------------------------------------------------------

class YOLOSegService:
    """
    YOLOv8 实例分割推理服务

    【核心思想】
    模型在 ``__init__`` 中 **一次性** 加载到指定设备（GPU / CPU），
    后续调用 ``predict`` / ``predict_batch`` 不再重复加载。
    这是生产环境部署模型的标准做法：加载一次，推理多次。

    【为什么需要预热 (warmup)？】
    GPU 首次推理时需要：
    1. 编译 CUDA kernel（JIT 编译）
    2. 将模型权重从 CPU 内存搬运到 GPU 显存
    3. 分配推理所需的显存缓冲区
    这些操作只在第一次推理时发生，导致首帧延迟很高（可能几秒）。
    预热就是用一张空白图触发这些操作，让后续推理延迟更稳定。

    Parameters
    ----------
    model_path : str
        模型权重路径 (.pt 文件)。
    device : str | None
        推理设备。``"cuda:0"``、``"cpu"``、或 ``None``（自动检测）。
    conf : float
        默认置信度阈值。低于此值的检测会被过滤掉。
    iou : float
        默认 NMS IoU 阈值。用于去除同一目标的重复检测框。
    imgsz : int
        模型输入尺寸。YOLO 会将输入图像 resize 到此尺寸再推理。

    Example
    -------
    >>> service = YOLOSegService("yolov8n-seg.pt", device="cuda:0")
    >>> # 或使用 TensorRT 加速模型
    >>> service = YOLOSegService("yolov8n-seg.engine", device="cuda:0")
    >>> result = service.predict(cv2.imread("test.jpg"))
    >>> print(f"检测到 {len(result.detections)} 个目标")
    >>> cv2.imwrite("result.jpg", result.annotated_image)
    """

    def __init__(
        self,
        model_path: str,
        device: Optional[str] = None,
        conf: float = 0.25,
        iou: float = 0.7,
        imgsz: int = 640,
    ):
        # 保存默认推理参数（客户端未指定时使用）
        self._conf = conf
        self._iou = iou
        self._imgsz = imgsz

        # ---- 设备选择 ----
        # 优先级: 用户指定 > CUDA 可用 > CPU
        if device is None:
            self._device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self._device = device

        # ---- 检测模型格式 ----
        # ultralytics YOLO() 自动识别后缀并选择后端:
        #   .pt     → PyTorch 原生推理
        #   .engine → TensorRT 加速推理
        #   .onnx   → ONNX Runtime 推理
        if model_path.endswith(".engine"):
            self._model_format = "TensorRT"
        elif model_path.endswith(".onnx"):
            self._model_format = "ONNX"
        else:
            self._model_format = "PyTorch"

        # ---- 一次性加载模型 ----
        # 始终传入 task="segment"，因为本服务专用于分割任务。
        # .engine 文件的元数据中虽然内嵌了 task 信息，但 YOLO() 在加载时
        # 可能无法自动提取（会警告 "Unable to automatically guess model task"），
        # 显式指定可避免被错误识别为 detect 任务。
        logger.info("Loading model: %s → %s [%s]", model_path, self._device, self._model_format)
        self._model = YOLO(model_path, task="segment")

        # 预热：首次推理触发 CUDA / TensorRT 初始化，后续推理延迟更稳定
        self._warmup()
        logger.info("Model ready [%s]. Classes: %s", self._model_format, self._model.names)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def predict(
        self,
        image: np.ndarray,
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        return_mask: bool = True,
    ) -> PredictionResult:
        """
        单张图像推理。

        【调用链路】
        C# PredictAsync → HTTP → inference_server.py /predict → 本方法

        Parameters
        ----------
        image : np.ndarray
            BGR 格式图像，shape ``(H, W, 3)``。
            注意: OpenCV 默认读取的就是 BGR 格式。
        conf : float | None
            置信度阈值（None 使用 __init__ 中设置的默认值）。
        iou : float | None
            NMS IoU 阈值（None 使用默认值）。
        return_mask : bool
            是否返回每个目标的二值掩码。
            HTTP API 场景下通常设为 False（掩码太大不适合 JSON 传输）。

        Returns
        -------
        PredictionResult
            包含检测列表、标注图像和推理耗时。
        """
        # self._model() 是 ultralytics YOLO 的推理入口
        # 内部自动完成: 图像预处理(resize/normalize) → GPU推理 → 后处理(NMS)
        # 返回一个 Results 列表，单张图像时列表长度为 1
        results = self._model(
            image,
            device=self._device,
            imgsz=self._imgsz,
            conf=conf if conf is not None else self._conf,
            iou=iou if iou is not None else self._iou,
            verbose=False,  # 不打印推理日志
        )
        return self._parse_result(results[0], return_mask)

    def predict_batch(
        self,
        images: List[np.ndarray],
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        return_mask: bool = True,
        batch_size: int = 8,
    ) -> List[PredictionResult]:
        """
        批量图像推理。

        【为什么要分批？】
        GPU 显存有限。如果一次送入 100 张图像，可能导致 CUDA OOM。
        内部按 batch_size 自动分批送入 GPU，在并行效率和显存占用之间取平衡。

        【调用链路】
        C# PredictBatchAsync → HTTP → inference_server.py /predict_batch → 本方法
        tiled_inference.py predict_tiled → 本方法 (大图的 tile 作为 batch)

        Parameters
        ----------
        images : list[np.ndarray]
            BGR 图像列表。每张图的尺寸可以不同，YOLO 内部会统一 resize。
        conf : float | None
            置信度阈值。
        iou : float | None
            NMS IoU 阈值。
        return_mask : bool
            是否返回二值掩码。
        batch_size : int
            每批处理图像数（根据显存大小调整，RTX 3060 12GB 大约 8~16）。

        Returns
        -------
        list[PredictionResult]
            与输入图像一一对应的结果列表。
        """
        all_results: List[PredictionResult] = []

        # TensorRT 静态 batch 引擎 (batch=1) 不支持多张图片并行推理，
        # 需要逐张处理。PyTorch / 动态 batch TRT 可以用列表批量推理。
        use_single_inference = (self._model_format == "TensorRT")

        if use_single_inference:
            # 逐张推理 (TensorRT 静态 batch=1)
            for img in images:
                result = self.predict(img, conf=conf, iou=iou, return_mask=return_mask)
                all_results.append(result)
        else:
            # 批量推理 (PyTorch / ONNX)
            # 按 batch_size 分批: [0:8], [8:16], [16:24], ...
            for i in range(0, len(images), batch_size):
                batch = images[i : i + batch_size]
                # 传入列表时，YOLO 自动做 batch 推理 (GPU 并行处理多张图)
                results = self._model(
                    batch,
                    device=self._device,
                    imgsz=self._imgsz,
                    conf=conf if conf is not None else self._conf,
                    iou=iou if iou is not None else self._iou,
                    verbose=False,
                )
                for r in results:
                    all_results.append(self._parse_result(r, return_mask))

        return all_results

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def device(self) -> str:
        """当前推理设备 (如 "cuda:0" 或 "cpu")"""
        return self._device

    @property
    def class_names(self) -> Dict[int, str]:
        """模型类别字典"""
        # 对于 PyTorch 模型，self._model.names 正常工作
        if self._model.names is not None:
            return self._model.names
        # 对于 TensorRT 模型，AutoBackend 存储在 predictor 中
        if hasattr(self._model, "predictor") and self._model.predictor is not None:
            if hasattr(self._model.predictor, "model") and hasattr(self._model.predictor.model, "names"):
                return self._model.predictor.model.names
        return {}

    @property
    def model_format(self) -> str:
        """模型格式: "PyTorch", "TensorRT", 或 "ONNX" """
        return self._model_format

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _warmup(self):
        """
        用一张空白图预热模型，消除首帧延迟。

        【原理】
        创建一张全黑的 imgsz × imgsz 图像，执行一次完整推理。
        这会触发 CUDA kernel 编译和显存分配，后续推理不再有这些开销。
        """
        dummy = np.zeros((self._imgsz, self._imgsz, 3), dtype=np.uint8)
        self._model(
            dummy,
            device=self._device,
            imgsz=self._imgsz,
            conf=self._conf,
            verbose=False,
        )
        logger.info("Warmup complete.")

    def _parse_result(self, result, return_mask: bool) -> PredictionResult:
        """
        将 ultralytics Result 对象转换为自定义的 PredictionResult。

        【ultralytics Result 结构】
        result.boxes       → 检测框信息 (类别、置信度、坐标)
        result.masks       → 分割掩码信息 (二值掩码、轮廓多边形)
        result.orig_shape  → 原图尺寸 (H, W)
        result.speed       → 各阶段耗时 {"preprocess", "inference", "postprocess"}
        result.plot()      → 在原图上绘制标注并返回 BGR 图像
        """
        detections: List[Detection] = []
        h, w = result.orig_shape  # 原图尺寸

        boxes = result.boxes   # 检测框: cls, conf, xyxy
        masks = result.masks   # 分割掩码: data (tensor), xy (polygon)

        if boxes is not None and len(boxes) > 0:
            for idx in range(len(boxes)):
                # ---- 提取检测框信息 ----
                cls_id = int(boxes.cls[idx].item())          # 类别 ID
                # 类别名称 (加入对 None 的容错，以防引擎未正确加载元数据)
                names_dict = self.class_names or {}
                cls_name = names_dict.get(cls_id, f"class_{cls_id}")
                confidence = float(boxes.conf[idx].item())   # 置信度
                # xyxy 格式: [x1, y1, x2, y2] → 左上角和右下角像素坐标
                # .cpu().numpy() 将 GPU tensor 转为 CPU numpy 数组
                bbox = boxes.xyxy[idx].cpu().numpy().tolist()

                # ---- 提取分割轮廓多边形 ----
                # masks.xy[idx] 是一个 numpy 数组，shape (N, 2)
                # 每行是一个轮廓点的 (x, y) 坐标
                polygon: List[List[float]] = []
                if masks is not None and masks.xy is not None and idx < len(masks.xy):
                    polygon = masks.xy[idx].tolist()

                # ---- 提取二值掩码 (可选) ----
                # masks.data[idx] 是模型输出的掩码 tensor，分辨率可能与原图不同
                # 需要 resize 到原图尺寸
                binary_mask = None
                if return_mask and masks is not None and masks.data is not None:
                    mask_raw = masks.data[idx].cpu().numpy().astype(np.uint8)
                    if mask_raw.shape[:2] != (h, w):
                        # INTER_NEAREST: 最近邻插值，保持二值掩码的清晰边界
                        mask_raw = cv2.resize(mask_raw, (w, h), interpolation=cv2.INTER_NEAREST)
                    binary_mask = mask_raw

                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=confidence,
                        bbox=bbox,
                        mask_polygon=polygon,
                        mask_binary=binary_mask,
                    )
                )

        # 带标注的渲染图像 (由 ultralytics 内部绘制 bbox + mask + label)
        annotated = result.plot()

        # 推理耗时 (仅模型推理部分，不含预处理和后处理)
        inference_ms = result.speed.get("inference", 0.0)

        return PredictionResult(
            image_shape=(h, w),
            detections=detections,
            annotated_image=annotated,
            inference_time_ms=inference_ms,
        )


# ============================================================================
# Demo / 使用示例
# ============================================================================
# 直接运行本文件时执行以下代码，演示推理服务的基本用法。
# 这段代码也可作为学习参考，了解 API 的调用方式。

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    # ---- 配置 (可通过环境变量覆盖) ----
    model_path = os.getenv("YOLO_MODEL", "./yolov8n-seg.pt")
    device = os.getenv("YOLO_DEVICE", None) or None  # "" → None → auto
    test_image_path = os.getenv(
        "YOLO_SOURCE",
        r"D:\Machine Vision Learning\深度学习\YOLO系列资料整理"
        r"\ultralytics-yolov8\ultralytics\assets\bus.jpg",
    )
    output_dir = "runs/service_output"
    os.makedirs(output_dir, exist_ok=True)

    # ---- 初始化服务 (模型只加载一次) ----
    service = YOLOSegService(model_path, device=device)
    print(f"Device : {service.device}")
    # print(f"Classes: {service.class_names}")

    # ---- 加载测试图像 ----
    image = cv2.imread(test_image_path)
    if image is None:
        raise FileNotFoundError(f"Image not found: {test_image_path}")

    # ---- 1. 单张推理 ----
    result = service.predict(image)
    print(f"\n{'='*50}")
    print(f" Single Image Inference")
    print(f"{'='*50}")
    print(f"  Shape     : {result.image_shape}")
    print(f"  Inference : {result.inference_time_ms:.1f} ms")
    print(f"  Detections: {len(result.detections)}")
    for det in result.detections:
        bbox_str = [round(v, 1) for v in det.bbox]
        print(f"    [{det.class_name}] conf={det.confidence:.2f} bbox={bbox_str}")

    out_path = os.path.join(output_dir, "single_result.jpg")
    cv2.imwrite(out_path, result.annotated_image)
    print(f"  Saved → {out_path}")

    # ---- 2. 批量推理 ----
    batch_images = [image] * 4  # 模拟 4 张图
    t0 = time.perf_counter()
    batch_results = service.predict_batch(batch_images, batch_size=4)
    elapsed_ms = (time.perf_counter() - t0) * 1000

    print(f"\n{'='*50}")
    print(f" Batch Inference ({len(batch_images)} images)")
    print(f"{'='*50}")
    print(f"  Total wall time: {elapsed_ms:.1f} ms")
    for i, r in enumerate(batch_results):
        print(f"    Image {i}: {len(r.detections)} detections, {r.inference_time_ms:.1f} ms")
        cv2.imwrite(os.path.join(output_dir, f"batch_result_{i}.jpg"), r.annotated_image)

    # ---- 3. 连续推理 (验证模型不重载) ----
    # 连续多次推理同一张图，耗时应稳定一致，证明模型没有重新加载
    print(f"\n{'='*50}")
    print(f" Continuous Inference (5 rounds)")
    print(f"{'='*50}")
    for i in range(5):
        r = service.predict(image)
        print(f"    Round {i + 1}: {r.inference_time_ms:.1f} ms, {len(r.detections)} detections")
