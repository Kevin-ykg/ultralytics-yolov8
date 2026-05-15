# 大图切片推理 (Tiled Inference) — 实现总结

## 变更概览

| 文件 | 操作 | 说明 |
|------|------|------|
| [tiled_inference.py](file:///d:/Machine%20Vision%20Learning/深度学习/YOLO系列资料整理/ultralytics-yolov8/tiled_inference.py) | **新增** | 核心切片推理模块 |
| [inference_server.py](file:///d:/Machine%20Vision%20Learning/深度学习/YOLO系列资料整理/ultralytics-yolov8/inference_server.py) | 修改 | 新增 `/predict_tiled` 端点 |
| [Models.cs](file:///d:/Machine%20Vision%20Learning/深度学习/YOLO系列资料整理/ultralytics-yolov8/clients/csharp/YoloSegClient/Models.cs) | 修改 | 新增 `TiledPredictionResult` 模型 |
| [YoloSegClient.cs](file:///d:/Machine%20Vision%20Learning/深度学习/YOLO系列资料整理/ultralytics-yolov8/clients/csharp/YoloSegClient/YoloSegClient.cs) | 修改 | 新增 `PredictTiledAsync` 方法 |
| [Program.cs](file:///d:/Machine%20Vision%20Learning/深度学习/YOLO系列资料整理/ultralytics-yolov8/clients/csharp/YoloSegClient.Demo/Program.cs) | 修改 | 新增大图推理演示段 |

## 核心设计

### 数据流

```mermaid
graph LR
    A["C# Client<br/>PredictTiledAsync"] -->|"HTTP POST<br/>一张大图"| B["/predict_tiled"]
    B --> C["generate_tiles<br/>滑窗切片 + padding"]
    C --> D["predict_batch<br/>GPU 批量推理"]
    D --> E["map_detections<br/>坐标偏移映射"]
    E --> F["cross_tile_nms<br/>torchvision NMS"]
    F --> G["draw_detections<br/>原图标注绘制"]
    G --> H["降采样(可选)"]
    H -->|"JSON + base64"| A
```

### 关键参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `tile_size` | int | 640 | 切片尺寸（正方形） |
| `overlap` | int? | tile_size × 0.25 | 相邻切片重叠像素数，**可自定义** |
| `nms_iou` | float | 0.5 | 跨 tile NMS IoU 阈值，**独立于推理 iou** |
| `batch_size` | int | 8 | 每批送入 GPU 的 tile 数 |
| `annotate_scale` | float? | None | 标注图降采样比例（如 0.5 = 半分辨率） |
| `conf` | float? | 服务端默认 | 推理置信度阈值 |
| `iou` | float? | 服务端默认 | 推理 NMS IoU 阈值 |

### 切片策略

- **stride** = tile_size - overlap
- 从 (0, 0) 开始按 stride 滑窗
- 边缘 tile 若超出图像边界，**padding 黑色 (0)** 至 tile_size
- 确保图像右/下边缘不被遗漏

### 跨 tile NMS

- 使用 `torchvision.ops.nms`（GPU 加速）
- 按 `class_id` 分组，组内按 IoU 去重
- 保留 confidence 最高的检测框

## 验证结果

### Python 切片逻辑

```
Image: 2048x2048, tile=640, overlap=160 → 25 tiles
Image: 8192x8192, tile=640, overlap=160 → 324 tiles
Image: 1000x1000, tile=640, overlap=0   → 4 tiles
All tiles have shape (640, 640, 3): True

Cross-tile NMS:
  Input: 4 detections → After NMS: 3 detections
  ✓ 近重复框被正确去除，不同类别/位置的检测被保留
```

### C# 编译

```
YoloSegClient     → Build succeeded. 0 warnings, 0 errors
YoloSegClient.Demo → Build succeeded. 0 warnings, 0 errors
```

## 使用示例

### Python 端直接调用

```python
from tiled_inference import predict_tiled
from demo_predict_train import YOLOSegService

service = YOLOSegService("best_seg_s.pt")
image = cv2.imread("large_8192x8192.tif")

result = predict_tiled(
    service, image,
    tile_size=640,
    overlap=160,
    nms_iou=0.5,
    batch_size=8,
    annotate_scale=0.5,
)
print(f"Detections: {len(result.detections)}")
cv2.imwrite("annotated.jpg", result.annotated_image)
```

### C# 端调用

```csharp
using var client = new YoloSegClient("http://localhost:8000");

var result = await client.PredictTiledAsync(
    "large_image.tif",
    tileSize: 640,
    overlap: 160,
    nmsIou: 0.5f,
    annotateScale: 0.5f);

Console.WriteLine($"Detections: {result.Count}");
File.WriteAllBytes("annotated.jpg", result.AnnotatedImageData!);
```

### curl 测试

```bash
curl -X POST http://localhost:8000/predict_tiled \
  -F "file=@large_image.tif" \
  -F "tile_size=640" \
  -F "overlap=160" \
  -F "nms_iou=0.5" \
  -F "annotate_scale=0.5"
```
