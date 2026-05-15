# C# 调用 Docker YOLO 推理服务

## 背景

在现有 Python `YOLOSegService` 基础上，让 C# 应用能调用 Docker 容器中的推理服务，实现 `predict` / `predict_batch`，并以 C# 类封装输入输出。

## 架构设计

```
┌──────────────────────────────┐     HTTP/REST      ┌─────────────────────────────────┐
│  C# Application              │ ◄──────────────── │  Docker Container (GPU)          │
│                              │                    │                                 │
│  YoloSegClient               │  POST /predict     │  FastAPI (uvicorn)               │
│    .PredictAsync(image)      │ ─────────────────►│    inference_server.py           │
│    .PredictBatchAsync(imgs)  │  POST /predict_batch│    └─ YOLOSegService (常驻GPU)   │
│    .HealthCheckAsync()       │  GET  /health      │                                 │
│                              │                    │  Port: 8000                      │
│  Detection / PredictionResult│ ◄─ JSON + base64 ─ │                                 │
└──────────────────────────────┘                    └─────────────────────────────────┘
```

C# 与 Docker 之间通过 **HTTP REST** 通信，原因：
- C# `HttpClient` 原生支持，无额外依赖
- Docker 天然支持端口映射
- JSON 序列化/反序列化在 .NET 中高度成熟
- 图像通过 `multipart/form-data` 传输，标注图通过 base64 返回
- 调试方便（Postman / Swagger 可直接测试）

## User Review Required

> [!IMPORTANT]
> **C# 项目位置**：方案将在 `ultralytics-yolov8/clients/csharp/` 下创建 .NET 类库项目。如果你有现有的 C# 解决方案需要集成，请告知路径。

> [!IMPORTANT]
> **.NET 版本**：默认使用 **.NET 8.0**。如有其他版本要求请告知。

## Proposed Changes

### Python 端：新增 FastAPI 推理服务器

#### [NEW] [inference_server.py](file:///d:/Machine%20Vision%20Learning/深度学习/YOLO系列资料整理/ultralytics-yolov8/inference_server.py)

基于现有 `YOLOSegService` 封装 HTTP 接口：

- **`POST /predict`**：接收单张图像（multipart），返回 JSON 检测结果 + base64 标注图
- **`POST /predict_batch`**：接收多张图像（multipart），返回结果数组
- **`GET /health`**：返回模型状态、设备、类别信息
- 模型在 FastAPI `lifespan` 中一次性加载到 GPU，全局单例

JSON 响应格式：
```json
{
  "image_shape": [720, 1280],
  "inference_time_ms": 16.5,
  "annotated_image_base64": "/9j/4AAQ...",
  "detections": [
    {
      "class_id": 0,
      "class_name": "person",
      "confidence": 0.92,
      "bbox": [100.5, 200.3, 300.1, 600.8],
      "mask_polygon": [[100, 200], [101, 201], ...]
    }
  ]
}
```

> [!NOTE]
> `mask_binary` 不通过 HTTP 传输（数据量大且 C# 端不易反序列化）。如需二值掩码，C# 端可根据 `mask_polygon` 用 OpenCV 自行绘制。

---

#### [MODIFY] [requirements-docker.txt](file:///d:/Machine%20Vision%20Learning/深度学习/YOLO系列资料整理/ultralytics-yolov8/requirements-docker.txt)

新增：
- `fastapi>=0.100.0`
- `uvicorn[standard]>=0.20.0`
- `python-multipart>=0.0.6`

---

#### [MODIFY] [Dockerfile](file:///d:/Machine%20Vision%20Learning/深度学习/YOLO系列资料整理/ultralytics-yolov8/Dockerfile)

- `COPY inference_server.py .`
- 暴露端口 `EXPOSE 8000`
- `CMD` 改为启动 uvicorn 服务（保留 demo 脚本可通过 `docker run ... python demo_predict_train.py` 手动运行）

---

### C# 端：推理客户端类库

#### [NEW] clients/csharp/YoloSegClient/YoloSegClient.csproj

.NET 8.0 类库项目，依赖：
- `System.Net.Http.Json`（内置）
- `System.Text.Json`（内置）

无第三方 NuGet 依赖。

#### [NEW] clients/csharp/YoloSegClient/Models.cs

数据模型类：

```csharp
/// <summary>单个检测目标</summary>
public class Detection
{
    public int ClassId { get; set; }
    public string ClassName { get; set; }
    public float Confidence { get; set; }
    public float[] BBox { get; set; }           // [x1, y1, x2, y2]
    public float[][] MaskPolygon { get; set; }  // [[x,y], ...]
}

/// <summary>单张图像的推理结果</summary>
public class PredictionResult
{
    public int[] ImageShape { get; set; }        // [H, W]
    public List<Detection> Detections { get; set; }
    public byte[] AnnotatedImageData { get; set; } // JPEG 字节数据
    public double InferenceTimeMs { get; set; }
}

/// <summary>服务健康状态</summary>
public class HealthStatus
{
    public string Status { get; set; }
    public string Device { get; set; }
    public Dictionary<int, string> ClassNames { get; set; }
}
```

#### [NEW] clients/csharp/YoloSegClient/YoloSegClient.cs

核心客户端类：

```csharp
public class YoloSegClient : IDisposable
{
    public YoloSegClient(string baseUrl = "http://localhost:8000");

    // 单张推理
    public async Task<PredictionResult> PredictAsync(
        byte[] imageData, float? conf = null, float? iou = null);

    // 从文件路径推理
    public async Task<PredictionResult> PredictAsync(
        string imagePath, float? conf = null, float? iou = null);

    // 批量推理
    public async Task<List<PredictionResult>> PredictBatchAsync(
        List<byte[]> images, float? conf = null, float? iou = null);

    // 健康检查
    public async Task<HealthStatus> HealthCheckAsync();
}
```

#### [NEW] clients/csharp/YoloSegClient.Demo/Program.cs

控制台演示程序，展示完整调用流程。

## Open Questions

> [!IMPORTANT]
> 1. **标注图像格式**：默认返回 JPEG 编码的 base64。如需 PNG（无损），请告知，但会增加传输时间。
> 2. **C# 项目位置**：默认在 `ultralytics-yolov8/clients/csharp/` 下。如需放在其他位置请指定。
> 3. **是否需要同步方法**？默认提供 `async` 异步方法。如果你的调用场景是同步的（如 WPF 后台线程），可以额外提供同步包装。

## Verification Plan

### Automated Tests
1. Docker 构建并启动服务：`docker run -d --gpus all -p 8000:8000 yolov8-seg-service`
2. 浏览器访问 `http://localhost:8000/health` 验证服务就绪
3. 浏览器访问 `http://localhost:8000/docs` 查看 Swagger API 文档
4. 运行 C# Demo 项目，验证单张/批量推理结果
