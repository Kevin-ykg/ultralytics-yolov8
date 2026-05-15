# 大图切片推理（Tiled Inference）功能实现

将大分辨率图像（如 8192×8192）自动切片为模型输入尺寸（640×640），批量推理后将坐标映射回原图，并生成完整标注图像。

## User Review Required

> [!IMPORTANT]
> **架构选择：Python 端实现 vs C# 端实现**
>
> 本方案选择在 **Python 端（服务器）** 完成切片 + 坐标映射 + 标注拼接，C# 端只需调用新的 `/predict_tiled` 接口。理由：
> - 避免 C# 端引入图像处理库（SkiaSharp / System.Drawing）
> - 大图只传输一次（~几 MB），而非几百张 tile（~几十 MB）
> - 切片、推理、拼接在同一进程完成，无重复序列化开销
> - 标注图绘制直接用 cv2，效果与现有 `/predict` 一致

> [!WARNING]
> **跨 tile 边界的重复检测问题**
>
> 当目标横跨两个 tile 的边界时，可能在两个 tile 中各检测到一次（或各检测到一部分）。方案采用**带 overlap 的滑窗 + 跨 tile NMS** 解决：
> - 默认 overlap = tile_size 的 25%（160px for 640 tiles），确保边界目标至少有一个 tile 能完整包含
> - 坐标映射回原图后执行全局 NMS 去重

## Open Questions

> [!IMPORTANT]
> 1. **默认 overlap 比例**：方案默认 25%（160px）。overlap 越大覆盖越完整但 tile 数越多（8192² 图像：0% → 169 tiles, 25% → 225 tiles）。你的缺陷尺度范围大致是多少？如果缺陷远小于 640px，可以降低 overlap 到 10%
> 2. **跨 tile NMS 的 IoU 阈值**：默认复用服务端的 `iou` 参数（0.7），是否需要独立配置？
> 3. **标注图质量**：大图（8192²）的标注图 JPEG base64 可能达 10-30 MB。是否需要支持降采样输出或按需跳过标注图？

## Proposed Changes

### Python 端

---

#### [NEW] [tiled_inference.py](file:///d:/Machine%20Vision%20Learning/深度学习/YOLO系列资料整理/ultralytics-yolov8/tiled_inference.py)

独立的切片推理模块，与 `inference_server.py` 解耦，便于单元测试。

**核心类/函数：**

```python
@dataclass
class TileInfo:
    """切片元信息"""
    index: int              # tile 序号
    x_offset: int           # 在原图中的左上角 x
    y_offset: int           # 在原图中的左上角 y
    width: int              # tile 实际宽度（边缘 tile 可能 < tile_size）
    height: int             # tile 实际高度

@dataclass
class TiledPredictionResult:
    """大图推理的完整结果"""
    original_shape: tuple            # (H, W)
    tile_size: int
    overlap: int
    total_tiles: int
    detections: List[Detection]      # 坐标已映射回原图 + NMS 去重
    annotated_image: np.ndarray      # 原图上绘制标注的完整图像
    total_inference_time_ms: float

def generate_tiles(image, tile_size, overlap) -> List[Tuple[np.ndarray, TileInfo]]:
    """滑窗切片，返回 (tile_image, tile_info) 列表"""

def map_detections_to_original(detections, tile_info) -> List[Detection]:
    """将单个 tile 的检测结果坐标偏移到原图坐标系"""

def cross_tile_nms(all_detections, iou_threshold) -> List[Detection]:
    """跨 tile 全局 NMS 去重"""

def predict_tiled(service, image, tile_size, overlap, conf, iou, batch_size) -> TiledPredictionResult:
    """完整的大图推理流程：切片 → 批量推理 → 坐标映射 → NMS → 标注绘制"""
```

**关键算法细节：**

- **切片策略**：stride = tile_size - overlap，从 (0,0) 开始滑窗。边缘 tile 允许超出图像边界（padding 黑色）或截取实际区域
- **坐标映射**：`bbox[i] += offset`，`polygon[j][k] += offset`，直接加偏移量
- **NMS 实现**：按 class_id 分组，对每个类别内的 bbox 做 IoU 计算，保留 conf 最高的。使用 `torchvision.ops.nms` 或手写 numpy 版
- **标注绘制**：在原图副本上调用 cv2 绘制所有去重后的 bbox + polygon（不依赖 ultralytics 的 `result.plot()`，因为这里需要自行拼接）

---

#### [MODIFY] [inference_server.py](file:///d:/Machine%20Vision%20Learning/深度学习/YOLO系列资料整理/ultralytics-yolov8/inference_server.py)

新增 `/predict_tiled` 端点和对应的响应模型。

**新增 Pydantic 模型：**

```python
class TiledPredictionResponse(BaseModel):
    """大图切片推理结果"""
    original_shape: List[int]         # [H, W]
    tile_size: int
    overlap: int
    total_tiles: int
    total_inference_time_ms: float
    annotated_image_base64: str       # 完整大图标注
    detections: List[DetectionResponse]
```

**新增端点：**

```python
@app.post("/predict_tiled", response_model=TiledPredictionResponse)
async def predict_tiled_endpoint(
    file: UploadFile = File(...),
    tile_size: int = Form(640),
    overlap: Optional[int] = Form(None),    # None → tile_size * 0.25
    conf: Optional[float] = Form(None),
    iou: Optional[float] = Form(None),
    batch_size: int = Form(8),
):
```

---

### C# 端

---

#### [MODIFY] [Models.cs](file:///d:/Machine%20Vision%20Learning/深度学习/YOLO系列资料整理/ultralytics-yolov8/clients/csharp/YoloSegClient/Models.cs)

新增大图推理结果模型。

```csharp
/// <summary>
/// 大图切片推理结果
/// </summary>
public class TiledPredictionResult
{
    public int[] OriginalShape { get; set; }    // [H, W]
    public int TileSize { get; set; }
    public int Overlap { get; set; }
    public int TotalTiles { get; set; }
    public double TotalInferenceTimeMs { get; set; }
    public List<Detection> Detections { get; set; } = new();
    public byte[]? AnnotatedImageData { get; set; }
    public int Count => Detections.Count;
}

// 对应的内部 API 反序列化模型
internal class TiledPredictionApiResponse { ... }
```

---

#### [MODIFY] [YoloSegClient.cs](file:///d:/Machine%20Vision%20Learning/深度学习/YOLO系列资料整理/ultralytics-yolov8/clients/csharp/YoloSegClient/YoloSegClient.cs)

新增大图推理方法。

```csharp
// ---------- 大图切片推理 ----------

/// <summary>
/// 大图切片推理（从文件路径）。
/// 自动将大图切片为 tile_size×tile_size 的小图送入批量推理，
/// 结果坐标已映射回原图并经过跨 tile NMS 去重。
/// </summary>
public async Task<TiledPredictionResult> PredictTiledAsync(
    string imagePath,
    int tileSize = 640,
    int? overlap = null,
    float? conf = null,
    float? iou = null,
    int batchSize = 8,
    CancellationToken cancellationToken = default)

/// <summary>
/// 大图切片推理（从字节数组）。
/// </summary>
public async Task<TiledPredictionResult> PredictTiledAsync(
    byte[] imageData,
    string fileName = "image.jpg",
    int tileSize = 640,
    int? overlap = null,
    float? conf = null,
    float? iou = null,
    int batchSize = 8,
    CancellationToken cancellationToken = default)
```

**内部实现：** 构建 `MultipartFormDataContent`，POST 到 `/predict_tiled`，反序列化 `TiledPredictionApiResponse`。

---

#### [MODIFY] [Program.cs](file:///d:/Machine%20Vision%20Learning/深度学习/YOLO系列资料整理/ultralytics-yolov8/clients/csharp/YoloSegClient.Demo/Program.cs)

新增大图推理演示段。

```csharp
// ---- 大图切片推理 ----
Console.WriteLine(" 大图切片推理演示");
var tiledResult = await client.PredictTiledAsync(
    validPaths[0],
    tileSize: 640,
    overlap: 160);
Console.WriteLine($"  原图尺寸  : {tiledResult.OriginalShape[0]}x{tiledResult.OriginalShape[1]}");
Console.WriteLine($"  切片数    : {tiledResult.TotalTiles}");
Console.WriteLine($"  检测目标  : {tiledResult.Count} 个");
Console.WriteLine($"  总耗时    : {tiledResult.TotalInferenceTimeMs:F1} ms");
```

## Verification Plan

### Automated Tests

1. **Python 单元测试** — `tiled_inference.py` 的独立验证：
   ```bash
   python -c "
   from tiled_inference import generate_tiles, cross_tile_nms
   import numpy as np
   # 测试切片数量
   img = np.zeros((2048, 2048, 3), dtype=np.uint8)
   tiles = generate_tiles(img, 640, 160)
   print(f'Tiles: {len(tiles)}')  # 预期 ~16
   "
   ```

2. **端到端集成测试** — 启动服务后用 curl 测试：
   ```bash
   curl -X POST http://localhost:8000/predict_tiled \
     -F "file=@test_large.jpg" \
     -F "tile_size=640" \
     -F "overlap=160"
   ```

3. **C# Demo** — `dotnet run` 执行完整的大图切片推理流程

### Manual Verification

- 对比检查：标注图中的检测框是否准确对应原图中的目标位置
- 边界检查：验证位于 tile 边界上的目标是否被正确检测且未重复
