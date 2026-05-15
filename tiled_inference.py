"""
大图切片推理模块 (Tiled Inference)

【模块职责】
将高分辨率图像（如 8192×8192）按滑窗策略切片为模型输入尺寸的小图，
批量送入 YOLOv8-Seg 推理，然后将检测结果的坐标映射回原图坐标系，
并通过跨 tile NMS 去除重复检测，最终在原图上绘制标注。

【为什么需要切片？】
YOLO 模型的输入尺寸固定为 imgsz (如 640×640)。
若直接将 8192×8192 的大图 resize 到 640×640，
图中的小缺陷 (如 10px) 会被缩小到不到 1px，完全无法检测。
切片推理保持了原始分辨率，确保小目标不被丢失。

【处理流程】
大图 ──→ generate_tiles (滑窗切片)
         ├── tile_0 ──→ predict ──→ detections_0 ──→ map_to_original
         ├── tile_1 ──→ predict ──→ detections_1 ──→ map_to_original
         ├── ...                                         │
         └── tile_N ──→ predict ──→ detections_N ──→ map_to_original
                                                         │
                                              all_detections (合并)
                                                         │
                                              cross_tile_nms (去重)
                                                         │
                                              draw_detections (标注)
                                                         │
                                              TiledPredictionResult

【在 Docker 部署中的角色】
本模块被 inference_server.py 的 /predict_tiled 端点调用。
容器内数据流: HTTP 请求 → 大图解码 → predict_tiled() → JSON 响应

典型用途：工业缺陷检测中的大面阵相机图像。

Usage:
    from tiled_inference import predict_tiled
    from yolo_seg_service import YOLOSegService

    service = YOLOSegService("model.pt")
    image = cv2.imread("large_image.tif")  # 8192×8192
    result = predict_tiled(service, image, tile_size=640, overlap=160)
"""

import time
import math
import logging
from typing import List, Tuple, Optional
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torchvision

from yolo_seg_service import YOLOSegService, Detection

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class TileInfo:
    """切片元信息"""
    index: int          # tile 序号 (从 0 开始)
    x_offset: int       # 在原图中的左上角 x 坐标
    y_offset: int       # 在原图中的左上角 y 坐标
    width: int          # tile 宽度 (含 padding 后始终 = tile_size)
    height: int         # tile 高度 (含 padding 后始终 = tile_size)


@dataclass
class TiledPredictionResult:
    """大图切片推理的完整结果"""
    original_shape: Tuple[int, int]       # (H, W) 原图尺寸
    tile_size: int                         # 切片尺寸
    overlap: int                           # 重叠像素数
    total_tiles: int                       # 总切片数
    detections: List[Detection]            # 坐标已映射回原图 + NMS 去重
    annotated_image: np.ndarray            # 原图上绘制标注的完整图像 (BGR)
    total_inference_time_ms: float         # 总推理耗时 (ms)


# ---------------------------------------------------------------------------
# 切片生成
# ---------------------------------------------------------------------------

def generate_tiles(
    image: np.ndarray,
    tile_size: int = 640,
    overlap: int = 160,
) -> List[Tuple[np.ndarray, TileInfo]]:
    """
    滑窗切片，将大图切分为 tile_size × tile_size 的小图。

    边缘 tile 若超出图像边界，使用黑色 (0) 填充至 tile_size。

    Parameters
    ----------
    image : np.ndarray
        BGR 格式大图，shape (H, W, 3)。
    tile_size : int
        每个切片的尺寸 (正方形)。
    overlap : int
        相邻切片的重叠像素数。必须满足 0 <= overlap < tile_size。

    Returns
    -------
    list[tuple[np.ndarray, TileInfo]]
        (tile_image, tile_info) 列表。tile_image shape 固定为 (tile_size, tile_size, 3)。
    """
    if overlap < 0 or overlap >= tile_size:
        raise ValueError(f"overlap ({overlap}) 必须满足 0 <= overlap < tile_size ({tile_size})")

    h, w = image.shape[:2]

    # stride (步长) = tile_size - overlap
    # 【滑窗示意】(tile_size=640, overlap=160, stride=480)
    #   原图宽度 2048px:
    #   |<--- 640 --->|
    #   |        |<--- 640 --->|
    #   |        |        |<--- 640 --->|
    #   |        |        |        |<--- 640 --->|
    #   0       480      960     1440      2048
    #            ↑ stride=480
    #
    # overlap 区域确保跨边界的目标至少在一个 tile 中被完整包含
    stride = tile_size - overlap

    # 计算每个方向的 tile 起始位置
    x_starts = list(range(0, w, stride))
    y_starts = list(range(0, h, stride))

    # 确保最后一个 tile 的起始位置不会遗漏图像右/下边缘
    # 例: w=2048, 最后一个 x_start=1440, 1440+640=2080 > 2048 → 已覆盖
    # 但: w=2000, 最后一个 x_start=1440, 1440+640=2080 > 2000 → 已覆盖
    #     w=2100, 最后一个 x_start=1920, 1920+640=2560 > 2100 → 已覆盖
    # 当 x_starts[-1]+tile_size < w 时，说明右边缘没被覆盖，需要补一个
    if x_starts[-1] + tile_size < w:
        x_starts.append(w - tile_size)
    if y_starts[-1] + tile_size < h:
        y_starts.append(h - tile_size)

    # 去重（当图像尺寸恰好整除 stride 时，补充的位置可能与已有的重复）
    x_starts = sorted(set(x_starts))
    y_starts = sorted(set(y_starts))

    tiles: List[Tuple[np.ndarray, TileInfo]] = []
    idx = 0

    for y0 in y_starts:
        for x0 in x_starts:
            # 计算实际可裁剪的区域（不超出图像边界）
            x_end = min(x0 + tile_size, w)
            y_end = min(y0 + tile_size, h)

            # 处理负偏移（当 w 或 h < tile_size 时 x_starts 可能包含负值）
            actual_x0 = max(x0, 0)
            actual_y0 = max(y0, 0)

            # 裁剪
            crop = image[actual_y0:y_end, actual_x0:x_end]

            # 若裁剪区域小于 tile_size，padding 黑色
            if crop.shape[0] != tile_size or crop.shape[1] != tile_size:
                tile_img = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
                paste_y = actual_y0 - x0 if x0 < 0 else 0  # 通常为 0
                paste_x = actual_x0 - x0 if x0 < 0 else 0
                tile_img[paste_y:paste_y + crop.shape[0],
                         paste_x:paste_x + crop.shape[1]] = crop
            else:
                tile_img = crop.copy()

            info = TileInfo(
                index=idx,
                x_offset=max(x0, 0),
                y_offset=max(y0, 0),
                width=tile_size,
                height=tile_size,
            )
            tiles.append((tile_img, info))
            idx += 1

    logger.info(
        "Generated %d tiles from (%d×%d) image, tile_size=%d, overlap=%d, stride=%d",
        len(tiles), w, h, tile_size, overlap, stride,
    )
    return tiles


# ---------------------------------------------------------------------------
# 坐标映射
# ---------------------------------------------------------------------------

def map_detections_to_original(
    detections: List[Detection],
    tile_info: TileInfo,
) -> List[Detection]:
    """
    将单个 tile 的检测结果坐标偏移到原图坐标系。

    Parameters
    ----------
    detections : list[Detection]
        单个 tile 内的检测结果（坐标相对于 tile 左上角）。
    tile_info : TileInfo
        该 tile 在原图中的位置信息。

    Returns
    -------
    list[Detection]
        坐标已转换为原图坐标系的检测列表。
    """
    # 【坐标映射原理】
    # tile 内的检测坐标是相对于 tile 左上角 (0,0) 的局部坐标。
    # 要还原到原图坐标系，只需将 tile 的偏移量 (x_offset, y_offset) 加上即可。
    #
    # 示例: tile 的 x_offset=480, y_offset=960
    #   tile 内 bbox = [100, 50, 200, 150]
    #   原图 bbox    = [580, 1010, 680, 1110]  (每个坐标 + 对应偏移)
    ox, oy = tile_info.x_offset, tile_info.y_offset
    mapped: List[Detection] = []

    for det in detections:
        # bbox: [x1, y1, x2, y2] → 每个值加对应方向的偏移
        new_bbox = [
            det.bbox[0] + ox,  # x1 + x_offset
            det.bbox[1] + oy,  # y1 + y_offset
            det.bbox[2] + ox,  # x2 + x_offset
            det.bbox[3] + oy,  # y2 + y_offset
        ]

        # mask_polygon: [[x, y], ...] → 每个顶点加偏移
        new_polygon: List[List[float]] = []
        for point in det.mask_polygon:
            new_polygon.append([point[0] + ox, point[1] + oy])

        mapped.append(Detection(
            class_id=det.class_id,
            class_name=det.class_name,
            confidence=det.confidence,
            bbox=new_bbox,
            mask_polygon=new_polygon,
            mask_binary=None,  # 大图模式下不传递 tile 级别的 binary mask
        ))

    return mapped


# ---------------------------------------------------------------------------
# 跨 tile NMS
# ---------------------------------------------------------------------------

def cross_tile_nms(
    all_detections: List[Detection],
    iou_threshold: float = 0.5,
) -> List[Detection]:
    """
    跨 tile 全局 NMS 去重。

    按 class_id 分组，对每个类别内的检测结果做 NMS，
    使用 torchvision.ops.nms 实现。

    Parameters
    ----------
    all_detections : list[Detection]
        所有 tile 的检测结果（坐标已映射到原图）。
    iou_threshold : float
        NMS 的 IoU 阈值。独立于推理时的 iou 参数。

    Returns
    -------
    list[Detection]
        去重后的检测列表。
    """
    if not all_detections:
        return []

    # 【NMS (Non-Maximum Suppression) 算法原理】
    # 当同一个目标被多个重叠的 tile 检测到时，会产生多个高度重叠的检测框。
    # NMS 的作用是去除这些重复检测，只保留置信度最高的那个。
    #
    # 算法步骤:
    # 1. 按置信度从高到低排序所有检测框
    # 2. 取最高置信度的框作为保留结果
    # 3. 计算该框与剩余所有框的 IoU (Intersection over Union)
    # 4. 删除 IoU > 阈值的框 (认为是同一目标的重复检测)
    # 5. 重复 2-4 直到处理完所有框
    #
    # 按 class_id 分组: 不同类别的框即使完全重叠也不应该互相抑制
    # (例如同一位置可能同时有 "裂纹" 和 "划痕" 两种缺陷)

    # 按 class_id 分组
    class_groups: dict[int, List[int]] = {}
    for i, det in enumerate(all_detections):
        class_groups.setdefault(det.class_id, []).append(i)

    keep_indices: List[int] = []

    for cls_id, indices in class_groups.items():
        if len(indices) == 1:
            # 该类别只有一个检测，无需 NMS
            keep_indices.extend(indices)
            continue

        # 构建 torchvision NMS 需要的 tensor 格式
        # boxes: shape [N, 4], 格式 [x1, y1, x2, y2]
        # scores: shape [N], 置信度
        boxes = torch.tensor(
            [all_detections[i].bbox for i in indices],
            dtype=torch.float32,
        )
        scores = torch.tensor(
            [all_detections[i].confidence for i in indices],
            dtype=torch.float32,
        )

        # torchvision.ops.nms: 高性能 NMS 实现 (C++ 后端)
        # 返回保留的索引 (在 boxes tensor 中的位置)
        nms_keep = torchvision.ops.nms(boxes, scores, iou_threshold)
        for k in nms_keep.tolist():
            keep_indices.append(indices[k])  # 映射回 all_detections 中的全局索引

    # 按 confidence 降序排列，最有把握的检测排在前面
    keep_indices.sort(key=lambda i: all_detections[i].confidence, reverse=True)
    return [all_detections[i] for i in keep_indices]


# ---------------------------------------------------------------------------
# 标注绘制
# ---------------------------------------------------------------------------

# 预定义调色板 (20 种鲜明颜色，BGR 格式)
_PALETTE = [
    (56, 56, 255),    (151, 157, 255),  (31, 112, 255),   (29, 178, 255),
    (49, 210, 207),   (10, 249, 72),    (23, 204, 146),   (134, 219, 61),
    (0, 190, 255),    (0, 165, 255),    (0, 138, 255),    (0, 94, 255),
    (255, 106, 0),    (255, 178, 56),   (209, 0, 151),    (187, 0, 255),
    (255, 56, 56),    (255, 157, 151),  (255, 112, 31),   (0, 255, 255),
]


def draw_detections(
    image: np.ndarray,
    detections: List[Detection],
    line_thickness: int = 2,
    font_scale: float = 0.6,
) -> np.ndarray:
    """
    在原图上绘制检测结果的 bbox、mask polygon 和标签。

    Parameters
    ----------
    image : np.ndarray
        BGR 格式原图。
    detections : list[Detection]
        坐标为原图坐标系的检测列表。
    line_thickness : int
        线条粗细。
    font_scale : float
        字体缩放。

    Returns
    -------
    np.ndarray
        带标注的图像副本 (BGR)。
    """
    annotated = image.copy()

    for det in detections:
        color = _PALETTE[det.class_id % len(_PALETTE)]

        # 绘制 bbox
        x1, y1, x2, y2 = [int(v) for v in det.bbox]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, line_thickness)

        # 绘制 mask polygon (半透明填充)
        # 【半透明绘制技巧】
        # OpenCV 不直接支持半透明绘制，需要用以下技巧:
        # 1. 复制一份图像作为 overlay
        # 2. 在 overlay 上用不透明方式填充多边形
        # 3. 用 addWeighted 将 overlay 和原图按比例混合
        #    dst = overlay * alpha + annotated * (1 - alpha)
        # alpha=0.35 表示 35% 的填充色 + 65% 的原图 = 半透明效果
        if det.mask_polygon:
            pts = np.array(det.mask_polygon, dtype=np.int32)
            overlay = annotated.copy()
            cv2.fillPoly(overlay, [pts], color)
            cv2.addWeighted(overlay, 0.35, annotated, 0.65, 0, annotated)
            cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=1)

        # 绘制标签
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        cv2.rectangle(annotated, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            annotated, label, (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA,
        )

    return annotated


# ---------------------------------------------------------------------------
# 完整流程编排
# ---------------------------------------------------------------------------

def predict_tiled(
    service: YOLOSegService,
    image: np.ndarray,
    tile_size: int = 640,
    overlap: int = 160,
    conf: Optional[float] = None,
    iou: Optional[float] = None,
    nms_iou: float = 0.5,
    batch_size: int = 8,
    annotate_scale: Optional[float] = None,
) -> TiledPredictionResult:
    """
    完整的大图切片推理流程。

    切片 → 批量推理 → 坐标映射 → 跨 tile NMS → 标注绘制。

    Parameters
    ----------
    service : YOLOSegService
        已加载模型的推理服务实例。
    image : np.ndarray
        BGR 格式大图，shape (H, W, 3)。
    tile_size : int
        切片尺寸 (正方形)。
    overlap : int
        相邻切片重叠像素数。
    conf : float | None
        置信度阈值 (None 使用服务端默认值)。
    iou : float | None
        推理 NMS IoU 阈值 (None 使用服务端默认值)。
    nms_iou : float
        跨 tile NMS 的 IoU 阈值，独立于推理 iou。
    batch_size : int
        每批送入 GPU 的 tile 数量。
    annotate_scale : float | None
        标注图降采样比例 (0~1)。None 或 1.0 表示不降采样。
        例如 0.5 表示输出标注图为原图一半分辨率。

    Returns
    -------
    TiledPredictionResult
        包含去重后的检测列表和完整标注图像。
    """
    h, w = image.shape[:2]
    logger.info(
        "Starting tiled inference: image=(%d×%d), tile=%d, overlap=%d, nms_iou=%.2f",
        w, h, tile_size, overlap, nms_iou,
    )

    # 1. 切片
    tiles = generate_tiles(image, tile_size, overlap)
    tile_images = [t[0] for t in tiles]
    tile_infos = [t[1] for t in tiles]

    # 2. 批量推理
    t0 = time.perf_counter()
    tile_results = service.predict_batch(
        tile_images,
        conf=conf,
        iou=iou,
        return_mask=False,
        batch_size=batch_size,
    )
    total_inference_ms = (time.perf_counter() - t0) * 1000

    # 3. 坐标映射
    all_detections: List[Detection] = []
    for tile_result, tile_info in zip(tile_results, tile_infos):
        mapped = map_detections_to_original(tile_result.detections, tile_info)
        all_detections.extend(mapped)

    logger.info(
        "Mapped %d raw detections from %d tiles", len(all_detections), len(tiles),
    )

    # 4. 跨 tile NMS 去重
    final_detections = cross_tile_nms(all_detections, iou_threshold=nms_iou)
    logger.info(
        "After cross-tile NMS (iou=%.2f): %d → %d detections",
        nms_iou, len(all_detections), len(final_detections),
    )

    # 5. 标注绘制
    # 根据图像尺寸自动调整线宽和字体
    max_dim = max(h, w)
    line_thickness = max(1, int(max_dim / 1000))
    font_scale = max(0.4, max_dim / 3000)

    annotated = draw_detections(
        image, final_detections,
        line_thickness=line_thickness,
        font_scale=font_scale,
    )

    # 6. 降采样标注图（可选）
    if annotate_scale is not None and 0 < annotate_scale < 1.0:
        new_w = int(w * annotate_scale)
        new_h = int(h * annotate_scale)
        annotated = cv2.resize(annotated, (new_w, new_h), interpolation=cv2.INTER_AREA)
        logger.info("Annotated image downscaled to (%d×%d)", new_w, new_h)

    return TiledPredictionResult(
        original_shape=(h, w),
        tile_size=tile_size,
        overlap=overlap,
        total_tiles=len(tiles),
        detections=final_detections,
        annotated_image=annotated,
        total_inference_time_ms=total_inference_ms,
    )
