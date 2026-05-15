// ============================================================================
// YOLOv8-Seg 推理客户端
//
// 【模块职责】
// 提供 C# 端与 Python FastAPI 推理服务通信的完整封装。
// 业务代码只需调用本类的异步方法，无需关心 HTTP 细节。
//
// 【架构设计】
// 本客户端采用 "薄客户端" 设计：
// - 所有推理计算都在 Python 服务端 (GPU) 完成
// - 客户端仅负责: 发送图像 → 等待结果 → 解析 JSON
// - 好处: C# 端无需安装 PyTorch/CUDA/OpenCV 等重量级依赖
//
// 【通信协议】
// - 传输方式: HTTP REST API
// - 请求格式: multipart/form-data (上传图像 + 表单参数)
// - 响应格式: JSON (检测结果 + base64 编码的标注图像)
//
// 【方法一览】
// ┌─────────────────────────┬──────────────────┬──────────────────────────┐
// │ 方法                     │ 服务端端点        │ 用途                     │
// ├─────────────────────────┼──────────────────┼──────────────────────────┤
// │ PredictAsync             │ POST /predict    │ 单张图像推理              │
// │ PredictBatchAsync        │ POST /predict_b  │ 批量图像推理              │
// │ PredictTiledAsync        │ POST /predict_t  │ 大图切片推理              │
// │ HealthCheckAsync         │ GET  /health     │ 服务健康检查              │
// │ WaitForReadyAsync        │ GET  /health     │ 轮询等待服务就绪          │
// └─────────────────────────┴──────────────────┴──────────────────────────┘
//
// 【使用示例】
//   using var client = new YoloSegClient("http://localhost:8000");
//   await client.WaitForReadyAsync();
//   var result = await client.PredictAsync("test.jpg");
//   File.WriteAllBytes("annotated.jpg", result.AnnotatedImageData!);
// ============================================================================

using System.Net.Http.Json;    // ReadFromJsonAsync 扩展方法
using System.Text.Json;        // JSON 序列化/反序列化

namespace YoloSeg.Client;

/// <summary>
/// YOLOv8 实例分割推理客户端。
/// <para>
/// 通过 HTTP 与 Docker 容器中的推理服务通信，支持单张、批量和大图切片推理。
/// 推理模型常驻 GPU，客户端仅负责图像传输和结果解析。
/// </para>
/// <para>
/// 实现 IDisposable：使用完毕后调用 Dispose() 释放 HttpClient 连接池。
/// 推荐使用 using 语句自动管理生命周期。
/// </para>
/// <example>
/// <code>
/// using var client = new YoloSegClient("http://localhost:8000");
///
/// // 单张推理
/// var result = await client.PredictAsync("test.jpg");
/// Console.WriteLine($"检测到 {result.Count} 个目标");
/// File.WriteAllBytes("annotated.jpg", result.AnnotatedImageData!);
///
/// // 批量推理
/// var results = await client.PredictBatchAsync(new[] { "img1.jpg", "img2.jpg" });
/// </code>
/// </example>
/// </summary>
public class YoloSegClient : IDisposable
{
    private readonly HttpClient _httpClient;        // HTTP 客户端 (连接池化，整个生命周期复用)
    private readonly JsonSerializerOptions _jsonOptions;  // JSON 反序列化配置
    private bool _disposed;                         // 防止重复释放

    /// <summary>
    /// 初始化推理客户端。
    /// </summary>
    /// <param name="baseUrl">
    /// 推理服务地址 (如 "http://localhost:8000")。
    /// 本地运行 Docker 时通常是 localhost，远程部署时改为服务器 IP。
    /// </param>
    /// <param name="timeoutSeconds">
    /// HTTP 请求超时时间 (秒)。
    /// 默认 120 秒，大图切片推理或大批量推理时可能需要更长。
    /// </param>
    public YoloSegClient(string baseUrl = "http://localhost:8000", int timeoutSeconds = 120)
    {
        _httpClient = new HttpClient
        {
            // BaseAddress: 所有后续请求的基础 URL
            // 后续 PostAsync("/predict", ...) 实际请求 http://localhost:8000/predict
            BaseAddress = new Uri(baseUrl.TrimEnd('/')),
            Timeout = TimeSpan.FromSeconds(timeoutSeconds),
        };

        _jsonOptions = new JsonSerializerOptions
        {
            // 允许 JSON 属性名大小写不敏感
            // (虽然我们已用 JsonPropertyName 显式映射，但这是额外的安全保障)
            PropertyNameCaseInsensitive = true,
        };
    }

    // ------------------------------------------------------------------
    // 单张推理
    // ------------------------------------------------------------------
    // 提供两个重载:
    //   1. byte[] imageData → 已在内存中的图像数据 (如从数据库读取、相机采集)
    //   2. string imagePath → 从磁盘读取文件 (内部转为 byte[] 后调用重载 1)

    /// <summary>
    /// 单张图像推理（从字节数组）。
    /// <para>
    /// 【内部流程】
    /// 1. 构建 multipart/form-data 请求 (图像 + 可选参数)
    /// 2. POST 到 /predict 端点
    /// 3. 接收 JSON 响应，反序列化为 PredictionApiResponse
    /// 4. 转换为 PredictionResult (base64 → byte[], snake_case → PascalCase)
    /// </para>
    /// </summary>
    /// <param name="imageData">图像字节数据 (JPEG/PNG/BMP)</param>
    /// <param name="fileName">文件名（用于 HTTP Content-Disposition 头）</param>
    /// <param name="conf">置信度阈值 (null 使用服务端默认值 0.25)</param>
    /// <param name="iou">NMS IoU 阈值 (null 使用服务端默认值 0.7)</param>
    /// <param name="cancellationToken">取消令牌 (用于超时或用户取消操作)</param>
    /// <returns>推理结果</returns>
    public async Task<PredictionResult> PredictAsync(
        byte[] imageData,
        string fileName = "image.jpg",
        float? conf = null,
        float? iou = null,
        CancellationToken cancellationToken = default)
    {
        // 构建 multipart/form-data 请求体
        using var content = BuildSingleImageContent(imageData, fileName, conf, iou);
        // 发送 POST 请求
        var response = await _httpClient.PostAsync("/predict", content, cancellationToken);
        // 检查 HTTP 状态码，非 2xx 抛出异常
        response.EnsureSuccessStatusCode();

        // 解析 JSON 响应
        var json = await response.Content.ReadAsStringAsync(cancellationToken);
        var apiResult = JsonSerializer.Deserialize<PredictionApiResponse>(json, _jsonOptions)
            ?? throw new InvalidOperationException("服务返回了空响应");

        // 转换为 Public 模型 (包含 base64 → byte[] 的解码)
        return ConvertResult(apiResult);
    }

    /// <summary>
    /// 单张图像推理（从文件路径）。
    /// <para>内部读取文件为 byte[] 后调用上面的重载。</para>
    /// </summary>
    /// <param name="imagePath">图像文件路径</param>
    /// <param name="conf">置信度阈值</param>
    /// <param name="iou">NMS IoU 阈值</param>
    /// <param name="cancellationToken">取消令牌</param>
    /// <returns>推理结果</returns>
    public async Task<PredictionResult> PredictAsync(
        string imagePath,
        float? conf = null,
        float? iou = null,
        CancellationToken cancellationToken = default)
    {
        // 异步读取文件到内存
        var imageData = await File.ReadAllBytesAsync(imagePath, cancellationToken);
        var fileName = Path.GetFileName(imagePath);
        return await PredictAsync(imageData, fileName, conf, iou, cancellationToken);
    }

    // ------------------------------------------------------------------
    // 批量推理
    // ------------------------------------------------------------------
    // 将多张图像打包在一个 HTTP 请求中发送，服务端一次性返回所有结果。
    // 比逐张发送效率高得多 (减少 HTTP 往返开销 + GPU 批量并行)。

    /// <summary>
    /// 批量图像推理（从字节数组列表）。
    /// </summary>
    /// <param name="images">图像字节数据列表</param>
    /// <param name="conf">置信度阈值</param>
    /// <param name="iou">NMS IoU 阈值</param>
    /// <param name="cancellationToken">取消令牌</param>
    /// <returns>结果列表（与输入顺序一一对应）</returns>
    public async Task<List<PredictionResult>> PredictBatchAsync(
        IReadOnlyList<byte[]> images,
        float? conf = null,
        float? iou = null,
        CancellationToken cancellationToken = default)
    {
        using var content = BuildBatchImageContent(images, conf, iou);
        var response = await _httpClient.PostAsync("/predict_batch", content, cancellationToken);
        response.EnsureSuccessStatusCode();

        var json = await response.Content.ReadAsStringAsync(cancellationToken);
        // 注意: 批量推理返回的是 JSON 数组 [result1, result2, ...]
        var apiResults = JsonSerializer.Deserialize<List<PredictionApiResponse>>(json, _jsonOptions)
            ?? throw new InvalidOperationException("服务返回了空响应");

        // 逐个转换为 Public 模型
        return apiResults.Select(ConvertResult).ToList();
    }

    /// <summary>
    /// 批量图像推理（从文件路径列表）。
    /// </summary>
    /// <param name="imagePaths">图像文件路径列表</param>
    /// <param name="conf">置信度阈值</param>
    /// <param name="iou">NMS IoU 阈值</param>
    /// <param name="cancellationToken">取消令牌</param>
    /// <returns>结果列表</returns>
    public async Task<List<PredictionResult>> PredictBatchAsync(
        IReadOnlyList<string> imagePaths,
        float? conf = null,
        float? iou = null,
        CancellationToken cancellationToken = default)
    {
        // 先把所有文件读入内存
        var images = new List<byte[]>(imagePaths.Count);
        foreach (var path in imagePaths)
        {
            images.Add(await File.ReadAllBytesAsync(path, cancellationToken));
        }
        return await PredictBatchAsync(images, conf, iou, cancellationToken);
    }

    // ------------------------------------------------------------------
    // 健康检查
    // ------------------------------------------------------------------
    // Docker 容器启动后，模型加载需要 5~30 秒。
    // 在此期间调用推理接口会返回 503 错误。
    // 使用 HealthCheckAsync / WaitForReadyAsync 等待服务就绪。

    /// <summary>
    /// 检查推理服务是否就绪。
    /// <para>发送 GET /health 请求，返回服务状态信息。</para>
    /// </summary>
    /// <param name="cancellationToken">取消令牌</param>
    /// <returns>服务健康状态</returns>
    public async Task<HealthStatus> HealthCheckAsync(CancellationToken cancellationToken = default)
    {
        var response = await _httpClient.GetAsync("/health", cancellationToken);
        response.EnsureSuccessStatusCode();

        // ReadFromJsonAsync 是 System.Net.Http.Json 提供的便捷扩展方法
        // 直接从 HTTP 响应体读取并反序列化 JSON
        var apiResult = await response.Content.ReadFromJsonAsync<HealthApiResponse>(
            _jsonOptions, cancellationToken)
            ?? throw new InvalidOperationException("服务返回了空响应");

        return new HealthStatus
        {
            Status = apiResult.Status,
            Device = apiResult.Device,
            ModelPath = apiResult.ModelPath,
            ClassNames = apiResult.ClassNames,
        };
    }

    /// <summary>
    /// 等待服务就绪（轮询 /health 直到返回 ready 或超时）。
    /// <para>
    /// 【典型用法】
    /// Docker 容器启动后立即调用此方法，阻塞等待模型加载完毕，
    /// 然后再开始发送推理请求。
    /// </para>
    /// </summary>
    /// <param name="timeoutSeconds">最大等待时间 (秒)</param>
    /// <param name="pollIntervalMs">轮询间隔 (毫秒)</param>
    /// <param name="cancellationToken">取消令牌</param>
    /// <returns>true=就绪, false=超时</returns>
    public async Task<bool> WaitForReadyAsync(
        int timeoutSeconds = 60,
        int pollIntervalMs = 1000,
        CancellationToken cancellationToken = default)
    {
        var deadline = DateTime.UtcNow.AddSeconds(timeoutSeconds);

        while (DateTime.UtcNow < deadline)
        {
            try
            {
                var health = await HealthCheckAsync(cancellationToken);
                if (health.IsReady)
                    return true;
            }
            catch (HttpRequestException)
            {
                // 服务尚未启动 (连接被拒绝)，继续轮询
            }

            await Task.Delay(pollIntervalMs, cancellationToken);
        }

        return false;  // 超时
    }

    // ------------------------------------------------------------------
    // 大图切片推理
    // ------------------------------------------------------------------
    // 用于处理高分辨率图像 (如 8192×8192)。
    // C# 端只需发送一张大图，所有切片、推理、坐标映射、NMS
    // 都在 Python 服务端完成 → 客户端无需 OpenCV 依赖。

    /// <summary>
    /// 大图切片推理（从字节数组）。
    /// <para>
    /// 将大分辨率图像发送到服务端，服务端自动执行:
    /// 切片 → 批量推理 → 坐标映射 → 跨 tile NMS → 标注绘制
    /// </para>
    /// </summary>
    /// <param name="imageData">图像字节数据 (JPEG/PNG/BMP/TIFF)</param>
    /// <param name="fileName">文件名</param>
    /// <param name="tileSize">切片尺寸 (像素)，通常与模型 imgsz 一致 (640)</param>
    /// <param name="overlap">
    /// 相邻切片重叠像素数 (null → tile_size × 0.25)。
    /// 重叠区域确保跨 tile 边界的目标不被遗漏。
    /// </param>
    /// <param name="conf">置信度阈值 (null 使用服务端默认值)</param>
    /// <param name="iou">推理 NMS IoU 阈值 (null 使用服务端默认值)</param>
    /// <param name="nmsIou">
    /// 跨 tile NMS IoU 阈值 (独立于推理 iou)。
    /// 用于去除不同 tile 对同一目标的重复检测。
    /// </param>
    /// <param name="batchSize">每批送入 GPU 的 tile 数量 (过大可能 OOM)</param>
    /// <param name="annotateScale">
    /// 标注图降采样比例 (0~1, null=不降采样)。
    /// 大图的标注图可能非常大，0.5 = 输出一半分辨率。
    /// </param>
    /// <param name="cancellationToken">取消令牌</param>
    /// <returns>大图推理结果 (检测坐标已映射回原图)</returns>
    public async Task<TiledPredictionResult> PredictTiledAsync(
        byte[] imageData,
        string fileName = "image.jpg",
        int tileSize = 640,
        int? overlap = null,
        float? conf = null,
        float? iou = null,
        float nmsIou = 0.5f,
        int batchSize = 8,
        float? annotateScale = null,
        CancellationToken cancellationToken = default)
    {
        using var content = BuildTiledImageContent(
            imageData, fileName, tileSize, overlap, conf, iou, nmsIou, batchSize, annotateScale);
        var response = await _httpClient.PostAsync("/predict_tiled", content, cancellationToken);
        response.EnsureSuccessStatusCode();

        var json = await response.Content.ReadAsStringAsync(cancellationToken);
        var apiResult = JsonSerializer.Deserialize<TiledPredictionApiResponse>(json, _jsonOptions)
            ?? throw new InvalidOperationException("服务返回了空响应");

        return ConvertTiledResult(apiResult);
    }

    /// <summary>
    /// 大图切片推理（从文件路径）。
    /// </summary>
    /// <param name="imagePath">图像文件路径</param>
    /// <param name="tileSize">切片尺寸 (像素)</param>
    /// <param name="overlap">相邻切片重叠像素数 (null → tile_size × 0.25)</param>
    /// <param name="conf">置信度阈值</param>
    /// <param name="iou">推理 NMS IoU 阈值</param>
    /// <param name="nmsIou">跨 tile NMS IoU 阈值</param>
    /// <param name="batchSize">每批送入 GPU 的 tile 数量</param>
    /// <param name="annotateScale">标注图降采样比例 (0~1, null=不降采样)</param>
    /// <param name="cancellationToken">取消令牌</param>
    /// <returns>大图推理结果</returns>
    public async Task<TiledPredictionResult> PredictTiledAsync(
        string imagePath,
        int tileSize = 640,
        int? overlap = null,
        float? conf = null,
        float? iou = null,
        float nmsIou = 0.5f,
        int batchSize = 8,
        float? annotateScale = null,
        CancellationToken cancellationToken = default)
    {
        var imageData = await File.ReadAllBytesAsync(imagePath, cancellationToken);
        var fileName = Path.GetFileName(imagePath);
        return await PredictTiledAsync(
            imageData, fileName, tileSize, overlap, conf, iou, nmsIou, batchSize, annotateScale,
            cancellationToken);
    }

    // ------------------------------------------------------------------
    // 内部方法 — HTTP 请求构建
    // ------------------------------------------------------------------
    // 以下方法构建 MultipartFormDataContent (multipart/form-data 格式)。
    //
    // 【multipart/form-data 简介】
    // 这是 HTTP 上传文件的标准格式。一个请求可以同时包含:
    // - 文件数据 (ByteArrayContent): 图像的二进制内容
    // - 表单字段 (StringContent): 参数值 (conf, iou 等)
    //
    // 格式示例:
    //   --boundary
    //   Content-Disposition: form-data; name="file"; filename="image.jpg"
    //   Content-Type: image/jpeg
    //   <图像二进制数据>
    //   --boundary
    //   Content-Disposition: form-data; name="conf"
    //   0.25
    //   --boundary--

    /// <summary>构建单张图像推理请求</summary>
    private static MultipartFormDataContent BuildSingleImageContent(
        byte[] imageData, string fileName, float? conf, float? iou)
    {
        var content = new MultipartFormDataContent();
        // "file" 对应 Python 端 FastAPI 参数名: file: UploadFile = File(...)
        content.Add(new ByteArrayContent(imageData), "file", fileName);
        AddOptionalFormField(content, "conf", conf);
        AddOptionalFormField(content, "iou", iou);
        return content;
    }

    /// <summary>构建批量图像推理请求</summary>
    private static MultipartFormDataContent BuildBatchImageContent(
        IReadOnlyList<byte[]> images, float? conf, float? iou)
    {
        var content = new MultipartFormDataContent();
        for (var i = 0; i < images.Count; i++)
        {
            // "files" 对应 Python 端: files: List[UploadFile] = File(...)
            // 多个同名字段 → FastAPI 自动组装为列表
            content.Add(new ByteArrayContent(images[i]), "files", $"image_{i}.jpg");
        }
        AddOptionalFormField(content, "conf", conf);
        AddOptionalFormField(content, "iou", iou);
        return content;
    }

    /// <summary>添加可选的 float 表单字段 (仅在值不为 null 时添加)</summary>
    private static void AddOptionalFormField(
        MultipartFormDataContent content, string name, float? value)
    {
        if (value.HasValue)
        {
            // "G" 格式: 通用格式，去除尾部多余的 0 (如 0.250 → 0.25)
            content.Add(new StringContent(value.Value.ToString("G")), name);
        }
    }

    /// <summary>添加可选的 int 表单字段</summary>
    private static void AddOptionalFormField(
        MultipartFormDataContent content, string name, int? value)
    {
        if (value.HasValue)
        {
            content.Add(new StringContent(value.Value.ToString()), name);
        }
    }

    /// <summary>构建大图切片推理请求</summary>
    private static MultipartFormDataContent BuildTiledImageContent(
        byte[] imageData, string fileName,
        int tileSize, int? overlap,
        float? conf, float? iou, float nmsIou,
        int batchSize, float? annotateScale)
    {
        var content = new MultipartFormDataContent();
        content.Add(new ByteArrayContent(imageData), "file", fileName);
        // 以下字段名必须与 Python 端 Form(...) 参数名完全一致
        content.Add(new StringContent(tileSize.ToString()), "tile_size");
        AddOptionalFormField(content, "overlap", overlap);
        AddOptionalFormField(content, "conf", conf);
        AddOptionalFormField(content, "iou", iou);
        content.Add(new StringContent(nmsIou.ToString("G")), "nms_iou");
        content.Add(new StringContent(batchSize.ToString()), "batch_size");
        AddOptionalFormField(content, "annotate_scale", annotateScale);
        return content;
    }

    // ------------------------------------------------------------------
    // 内部方法 — 数据转换
    // ------------------------------------------------------------------
    // 将 Internal API 模型 (snake_case) 转换为 Public 模型 (PascalCase)。
    // 主要工作: base64 字符串 → byte[] 解码。

    /// <summary>将单张推理的 API 响应转换为 Public 模型</summary>
    private static PredictionResult ConvertResult(PredictionApiResponse api)
    {
        // 将 base64 编码的标注图像还原为 JPEG byte[]
        byte[]? annotatedData = null;
        if (!string.IsNullOrEmpty(api.AnnotatedImageBase64))
        {
            annotatedData = Convert.FromBase64String(api.AnnotatedImageBase64);
        }

        return new PredictionResult
        {
            ImageShape = api.ImageShape,
            InferenceTimeMs = api.InferenceTimeMs,
            AnnotatedImageData = annotatedData,
            // LINQ Select: 将每个 DetectionApiResponse 映射为 Detection
            Detections = api.Detections.Select(d => new Detection
            {
                ClassId = d.ClassId,
                ClassName = d.ClassName,
                Confidence = d.Confidence,
                BBox = d.BBox,
                MaskPolygon = d.MaskPolygon,
            }).ToList(),
        };
    }

    /// <summary>将大图切片推理的 API 响应转换为 Public 模型</summary>
    private static TiledPredictionResult ConvertTiledResult(TiledPredictionApiResponse api)
    {
        byte[]? annotatedData = null;
        if (!string.IsNullOrEmpty(api.AnnotatedImageBase64))
        {
            annotatedData = Convert.FromBase64String(api.AnnotatedImageBase64);
        }

        return new TiledPredictionResult
        {
            OriginalShape = api.OriginalShape,
            TileSize = api.TileSize,
            Overlap = api.Overlap,
            TotalTiles = api.TotalTiles,
            TotalInferenceTimeMs = api.TotalInferenceTimeMs,
            AnnotatedImageData = annotatedData,
            Detections = api.Detections.Select(d => new Detection
            {
                ClassId = d.ClassId,
                ClassName = d.ClassName,
                Confidence = d.Confidence,
                BBox = d.BBox,
                MaskPolygon = d.MaskPolygon,
            }).ToList(),
        };
    }

    // ------------------------------------------------------------------
    // IDisposable — 资源释放
    // ------------------------------------------------------------------
    // HttpClient 内部维护了连接池 (TCP 连接复用)。
    // Dispose() 会关闭所有连接并释放资源。
    // 使用 using 语句可自动调用: using var client = new YoloSegClient();

    public void Dispose()
    {
        if (!_disposed)
        {
            _httpClient.Dispose();
            _disposed = true;
        }
        // 通知 GC 不需要再调用终结器 (性能优化)
        GC.SuppressFinalize(this);
    }
}
