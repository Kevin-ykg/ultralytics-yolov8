"""
YOLOv8-Seg FastAPI 推理服务器

【模块职责】
将 YOLOSegService (模型推理核心) 封装为 HTTP REST API，
供 C#、Python、curl 等外部客户端通过网络调用。

【在 Docker 部署中的角色】
这是容器启动后运行的主进程 (Dockerfile CMD)。
容器启动流程:
    1. Docker 启动 → 执行 CMD ["python", "inference_server.py"]
    2. FastAPI lifespan 触发 → 从环境变量读取配置 → 加载模型到 GPU
    3. uvicorn 开始监听 0.0.0.0:8000 → 等待外部 HTTP 请求
    4. 收到请求 → 解码图像 → 调用模型推理 → 返回 JSON 结果
    5. docker stop → lifespan 退出 → 释放模型资源

【数据流】
    C# Client ──HTTP POST──→ /predict ──→ _decode_image() ──→ service.predict()
                                                                     │
    C# Client ←──JSON+base64──← _to_response() ←── PredictionResult ←┘

【API 端点】
    POST /predict        - 单张图像推理
    POST /predict_batch  - 批量图像推理
    POST /predict_tiled  - 大图切片推理 (自动切片 + 坐标映射 + 跨 tile NMS)
    GET  /health         - 健康检查 (C# 客户端用此轮询等待服务就绪)
    GET  /docs           - Swagger API 文档 (FastAPI 自动生成，浏览器可直接测试)

Usage:
    # 直接运行 (本地开发)
    python inference_server.py

    # Docker 容器内 (由 CMD 自动执行)
    # 或手动指定 uvicorn (支持多 worker 进程)
    uvicorn inference_server:app --host 0.0.0.0 --port 8000
"""

import os
import base64
import logging
from typing import List, Optional
from contextlib import asynccontextmanager  # Python 3.10+ 异步上下文管理器

import cv2
import numpy as np
# FastAPI 核心组件:
#   FastAPI     → 应用实例，定义路由和生命周期
#   UploadFile  → 文件上传参数类型 (multipart/form-data)
#   File(...)   → 声明必填的文件参数
#   Form(...)   → 声明表单参数 (和文件一起发送的普通字段)
#   HTTPException → 返回 HTTP 错误响应 (400, 404, 503 等)
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import JSONResponse
# Pydantic BaseModel: 定义请求/响应的数据结构 (JSON schema)
# FastAPI 会据此自动校验数据格式、生成 Swagger 文档
from pydantic import BaseModel

# 核心推理服务 (模型加载 + predict 方法)
from yolo_seg_service import YOLOSegService
# 大图切片推理函数 (切片 → 批量推理 → 坐标映射 → NMS → 标注)
from tiled_inference import predict_tiled as _predict_tiled

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pydantic 响应模型
# ---------------------------------------------------------------------------
# 这些类定义了 API 返回的 JSON 结构。
# FastAPI 会根据这些模型:
#   1. 自动序列化 Python 对象为 JSON
#   2. 在 /docs 页面生成响应示例
#   3. 校验返回数据是否符合 schema

class DetectionResponse(BaseModel):
    """单个检测目标 — 对应 C# 端的 DetectionApiResponse / Detection"""
    class_id: int                         # 类别 ID (0, 1, 2, ...)
    class_name: str                       # 类别名称 ("person", "car", ...)
    confidence: float                     # 置信度 (0~1)
    bbox: List[float]                     # 边界框 [x1, y1, x2, y2] 像素坐标
    mask_polygon: List[List[float]]       # 分割轮廓 [[x,y], [x,y], ...] 像素坐标


class PredictionResponse(BaseModel):
    """单张图像的推理结果 — 对应 C# 端的 PredictionApiResponse"""
    image_shape: List[int]                # 原图尺寸 [H, W]
    inference_time_ms: float              # 推理耗时 (毫秒)
    annotated_image_base64: str           # 标注图的 JPEG base64 编码
    detections: List[DetectionResponse]   # 检测目标列表


class TiledPredictionResponse(BaseModel):
    """大图切片推理结果 — 对应 C# 端的 TiledPredictionApiResponse"""
    original_shape: List[int]             # 原图尺寸 [H, W]
    tile_size: int                        # 切片尺寸 (像素)
    overlap: int                          # 重叠像素数
    total_tiles: int                      # 总切片数
    total_inference_time_ms: float        # 全部 tile 推理总耗时
    annotated_image_base64: str           # 完整大图标注的 JPEG base64
    detections: List[DetectionResponse]   # 去重后的检测目标列表


class HealthResponse(BaseModel):
    """服务健康状态 — C# 客户端用 WaitForReadyAsync 轮询此端点"""
    status: str       # "ready" 或 "not_ready"
    device: str       # 推理设备 (如 "cuda:0", "cpu")
    model_path: str   # 模型文件路径
    model_format: str # 模型格式: "PyTorch", "TensorRT", 或 "ONNX"
    class_names: dict # 类别映射 {id: name}


# ---------------------------------------------------------------------------
# 全局推理服务实例 (模型常驻内存/GPU)
# ---------------------------------------------------------------------------
# 使用全局变量而非依赖注入，因为:
# 1. 模型只需加载一次 (加载耗时 5~30 秒)
# 2. 所有请求共享同一个模型实例
# 3. 避免每次请求都重新加载模型

_service: Optional[YOLOSegService] = None

#修改V1.2
#模拟修改
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI 应用生命周期管理 (替代已废弃的 @app.on_event)

    【执行时机】
    - yield 之前: 应用启动时执行（加载模型）
    - yield 之后: 应用关闭时执行（释放资源）

    【环境变量配置链路】
    Dockerfile ENV → docker run -e 覆盖 → os.getenv() 读取 → 传入 YOLOSegService
    """
    global _service

    # 从环境变量读取配置 (Dockerfile 中定义了默认值)
    model_path = os.getenv("YOLO_MODEL")
    if not model_path:
        # 优先检测并使用容器内动态映射的默认模型文件，保留文件后缀以供 Ultralytics 识别后端
        if os.path.exists("./model.engine"):
            model_path = "./model.engine"
        elif os.path.exists("./model.pt"):
            model_path = "./model.pt"
        else:
            model_path = "./yolov8n-seg.pt"

    device = os.getenv("YOLO_DEVICE", None) or None            # 设备 ("" → None → 自动)
    conf = float(os.getenv("YOLO_CONF", "0.25"))               # 默认置信度阈值
    iou = float(os.getenv("YOLO_IOU", "0.7"))                  # 默认 NMS IoU 阈值
    imgsz = int(os.getenv("YOLO_IMGSZ", "640"))                # 模型输入尺寸

    # 初始化推理服务 (模型在此加载到 GPU，包含一次预热推理)
    _service = YOLOSegService(
        model_path=model_path,
        device=device,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
    )
    logger.info("Inference server ready on %s", _service.device)

    yield  # ← 服务运行中，处理 HTTP 请求；直到 CTRL+C 或 docker stop

    # 清理阶段 (容器关闭时)
    _service = None
    logger.info("Inference server shutdown")


# FastAPI 应用实例
# lifespan 参数替代了旧版的 @app.on_event("startup") / @app.on_event("shutdown")
app = FastAPI(
    title="YOLOv8-Seg Inference API",
    description="GPU 加速的 YOLOv8 实例分割推理服务，供 C# / Python 等客户端调用。",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _decode_image(file_bytes: bytes) -> np.ndarray:
    """
    将客户端上传的文件字节解码为 OpenCV BGR numpy 数组

    【数据流】
    客户端 File.ReadAllBytes → HTTP multipart → file.read() → bytes → 本函数 → np.ndarray

    为什么不直接用 cv2.imread？
    因为数据来自 HTTP 上传 (内存中的 bytes)，不是磁盘文件。
    cv2.imdecode 可以从内存 buffer 解码图像。
    """
    nparr = np.frombuffer(file_bytes, np.uint8)        # bytes → numpy 1D array
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)      # 解码为 BGR 3通道图像
    if image is None:
        raise ValueError("无法解码图像，请确认格式为 JPEG/PNG/BMP")
    return image


def _encode_image_base64(image: np.ndarray, quality: int = 90) -> str:
    """
    将 BGR 图像编码为 JPEG base64 字符串

    【为什么用 base64？】
    HTTP JSON 响应不能直接传输二进制数据，
    base64 将二进制编码为纯文本字符串，可嵌入 JSON。
    C# 端用 Convert.FromBase64String() 还原为 byte[]。

    代价: base64 编码后体积增加约 33%，但简化了接口设计。
    """
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, quality]
    _, buffer = cv2.imencode(".jpg", image, encode_params)  # np.ndarray → JPEG bytes
    return base64.b64encode(buffer.tobytes()).decode("utf-8")  # bytes → base64 字符串


def _to_response(result) -> PredictionResponse:
    """将 YOLOSegService 返回的 PredictionResult 转换为 API 响应模型"""
    return PredictionResponse(
        image_shape=list(result.image_shape),
        inference_time_ms=result.inference_time_ms,
        annotated_image_base64=_encode_image_base64(result.annotated_image),
        detections=[
            DetectionResponse(
                class_id=d.class_id,
                class_name=d.class_name,
                confidence=d.confidence,
                bbox=d.bbox,
                mask_polygon=d.mask_polygon,
            )
            for d in result.detections
        ],
    )


def _get_service() -> YOLOSegService:
    """获取全局服务实例，模型未就绪时返回 HTTP 503 (Service Unavailable)"""
    if _service is None:
        raise HTTPException(status_code=503, detail="模型未加载，服务尚未就绪")
    return _service


# ---------------------------------------------------------------------------
# API 端点
# ---------------------------------------------------------------------------
# 【FastAPI 路由装饰器说明】
# @app.post("/path")       → 注册 POST 端点
# response_model=...       → 指定响应 JSON 的 schema (用于文档和自动校验)
# summary=...              → Swagger UI 中显示的端点标题
#
# 【参数注入说明】
# File(...)                → 从 multipart/form-data 中提取上传文件
# Form(None)               → 从 multipart/form-data 中提取表单字段 (可选)
# 这些参数由 FastAPI 自动从 HTTP 请求中解析和注入

@app.post("/predict", response_model=PredictionResponse, summary="单张图像推理")
async def predict(
    file: UploadFile = File(..., description="图像文件 (JPEG/PNG/BMP)"),
    conf: Optional[float] = Form(None, description="置信度阈值 (0~1)"),
    iou: Optional[float] = Form(None, description="NMS IoU 阈值 (0~1)"),
):
    """
    接收单张图像，返回分割检测结果及标注图像。

    【C# 调用方式】
    client.PredictAsync("image.jpg") → POST /predict (multipart/form-data)

    - **file**: 图像文件 (multipart/form-data)
    - **conf**: 可选，置信度阈值
    - **iou**: 可选，NMS IoU 阈值
    """
    service = _get_service()

    try:
        contents = await file.read()       # 异步读取上传文件内容为 bytes
        image = _decode_image(contents)    # bytes → BGR numpy 数组
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # 调用核心推理 (return_mask=False: 不返回二值掩码，减少传输数据量)
    result = service.predict(image, conf=conf, iou=iou, return_mask=False)
    return _to_response(result)


@app.post("/predict_batch", response_model=List[PredictionResponse], summary="批量图像推理")
async def predict_batch(
    files: List[UploadFile] = File(..., description="多张图像文件"),
    conf: Optional[float] = Form(None, description="置信度阈值 (0~1)"),
    iou: Optional[float] = Form(None, description="NMS IoU 阈值 (0~1)"),
):
    """
    接收多张图像，批量推理并返回结果列表（与输入顺序一一对应）。

    【C# 调用方式】
    client.PredictBatchAsync(imagePaths) → POST /predict_batch (multipart/form-data)

    【内部原理】
    YOLOSegService.predict_batch 会自动按 batch_size 分批送入 GPU，
    充分利用 GPU 并行计算能力，同时避免显存溢出。

    - **files**: 多张图像文件 (multipart/form-data)
    - **conf**: 可选，置信度阈值
    - **iou**: 可选，NMS IoU 阈值
    """
    service = _get_service()

    if not files:
        raise HTTPException(status_code=400, detail="至少需要上传一张图像")

    images = []
    for i, f in enumerate(files):
        try:
            contents = await f.read()
            images.append(_decode_image(contents))
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"第 {i + 1} 张图像解码失败，请确认格式",
            )

    results = service.predict_batch(images, conf=conf, iou=iou, return_mask=False)
    return [_to_response(r) for r in results]


@app.post("/predict_tiled", response_model=TiledPredictionResponse, summary="大图切片推理")
async def predict_tiled_endpoint(
    file: UploadFile = File(..., description="大分辨率图像文件 (JPEG/PNG/BMP/TIFF)"),
    tile_size: int = Form(640, description="切片尺寸 (正方形，像素)"),
    overlap: Optional[int] = Form(None, description="相邻切片重叠像素数 (None → tile_size * 0.25)"),
    conf: Optional[float] = Form(None, description="置信度阈值 (0~1)"),
    iou: Optional[float] = Form(None, description="推理 NMS IoU 阈值 (0~1)"),
    nms_iou: float = Form(0.5, description="跨 tile NMS IoU 阈值 (独立于推理 iou)"),
    batch_size: int = Form(8, description="每批送入 GPU 的 tile 数量"),
    annotate_scale: Optional[float] = Form(None, description="标注图降采样比例 (0~1, None=不降采样)"),
):
    """
    接收一张大分辨率图像，自动切片为 tile_size×tile_size 的小图，
    批量推理后将坐标映射回原图，经跨 tile NMS 去重，返回完整结果。

    【C# 调用方式】
    client.PredictTiledAsync("large_image.tif", tileSize: 640, overlap: 160)

    【内部处理流程】(由 tiled_inference.py 实现)
    1. generate_tiles()  → 滑窗切片，边缘 padding 黑色
    2. predict_batch()   → GPU 批量推理所有 tile
    3. map_detections()  → 将 tile 内坐标 + 偏移量 = 原图坐标
    4. cross_tile_nms()  → torchvision.ops.nms 去除跨 tile 重复检测
    5. draw_detections() → 在原图上绘制去重后的 bbox + polygon

    【参数说明】
    - **file**: 大图文件 (multipart/form-data)
    - **tile_size**: 切片尺寸，默认 640 (与模型输入尺寸匹配)
    - **overlap**: 重叠像素数，默认 tile_size × 0.25 (确保边界目标被完整覆盖)
    - **conf**: 置信度阈值
    - **iou**: 推理时的 NMS IoU 阈值 (单个 tile 内去重)
    - **nms_iou**: 跨 tile NMS IoU 阈值 (全局去重，独立配置)
    - **batch_size**: 每批送入 GPU 的 tile 数量 (过大可能显存溢出)
    - **annotate_scale**: 标注图降采样比例 (大图标注图可能很大，0.5 = 半分辨率)
    """
    service = _get_service()

    # 解码图像
    try:
        contents = await file.read()
        image = _decode_image(contents)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # 计算默认 overlap (tile_size 的 25%)
    actual_overlap = overlap if overlap is not None else int(tile_size * 0.25)

    # 执行切片推理 (调用 tiled_inference.py 中的 predict_tiled 函数)
    result = _predict_tiled(
        service=service,
        image=image,
        tile_size=tile_size,
        overlap=actual_overlap,
        conf=conf,
        iou=iou,
        nms_iou=nms_iou,
        batch_size=batch_size,
        annotate_scale=annotate_scale,
    )

    # 构建响应 (将内部数据结构转换为 Pydantic 模型 → FastAPI 自动序列化为 JSON)
    return TiledPredictionResponse(
        original_shape=list(result.original_shape),
        tile_size=result.tile_size,
        overlap=result.overlap,
        total_tiles=result.total_tiles,
        total_inference_time_ms=result.total_inference_time_ms,
        annotated_image_base64=_encode_image_base64(result.annotated_image),
        detections=[
            DetectionResponse(
                class_id=d.class_id,
                class_name=d.class_name,
                confidence=d.confidence,
                bbox=d.bbox,
                mask_polygon=d.mask_polygon,
            )
            for d in result.detections
        ],
    )


@app.get("/health", response_model=HealthResponse, summary="健康检查")
async def health():
    """
    返回服务状态、设备信息和模型类别

    【用途】
    C# 客户端的 WaitForReadyAsync() 会循环调用此端点，
    直到返回 status="ready" 才开始发送推理请求。
    Docker 容器启动后模型加载需要 5~30 秒，这段时间内返回 503。
    """
    if _service is None:
        return JSONResponse(
            status_code=503,  # 503 Service Unavailable: 服务暂时不可用
            content={
                "status": "not_ready",
                "device": "",
                "model_path": "",
                "model_format": "",
                "class_names": {},
            },
        )
    # class_names 可能为 None (TensorRT 元数据未正确加载时)
    names = _service.class_names or {}
    return HealthResponse(
        status="ready",
        device=_service.device,
        model_path=os.getenv("YOLO_MODEL", ""),
        model_format=_service.model_format,
        class_names={str(k): v for k, v in names.items()},
    )


# ---------------------------------------------------------------------------
# 直接运行入口
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # 当直接执行 python inference_server.py 时进入此分支
    # Docker 容器中的 CMD ["python", "inference_server.py"] 也会走这里
    import uvicorn

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    # 从环境变量读取监听配置
    host = os.getenv("SERVER_HOST", "0.0.0.0")  # 0.0.0.0 = 接受所有网络接口
    port = int(os.getenv("SERVER_PORT", "8000")) # 默认 8000 端口

    # uvicorn.run 启动 ASGI 服务器
    # 注意: 生产环境可用 uvicorn 多 worker 模式提高并发:
    #   uvicorn inference_server:app --host 0.0.0.0 --port 8000 --workers 2
    uvicorn.run(app, host=host, port=port)
