// ============================================================================
// YOLOv8-Seg 推理结果数据模型
//
// 【模块职责】
// 定义 C# 端使用的数据结构，用于接收和表示 Python 服务端返回的推理结果。
//
// 【文件结构】
// 本文件包含两组模型:
//   1. Public 模型 (Detection, PredictionResult, TiledPredictionResult, HealthStatus)
//      → 对外暴露的、面向业务的数据结构，属性名使用 C# 的 PascalCase 命名
//      → 你的 WPF/WinForms 应用代码直接使用这些类
//
//   2. Internal 模型 (DetectionApiResponse, PredictionApiResponse, ...)
//      → 仅用于 JSON 反序列化，属性名通过 [JsonPropertyName] 映射到 Python 的 snake_case
//      → 由 YoloSegClient 内部使用，外部代码不需要接触这些类
//
// 【数据流】
// Python FastAPI JSON → HttpClient 接收 → 反序列化为 Internal 模型
//     → YoloSegClient 内部转换 → Public 模型 → 你的应用代码
//
// 【与 Python 端的对应关系】
//   C# Detection               ←→ Python Detection (demo_predict_train.py)
//   C# PredictionResult        ←→ Python PredictionResult (demo_predict_train.py)
//   C# TiledPredictionResult   ←→ Python TiledPredictionResult (tiled_inference.py)
//   C# HealthStatus            ←→ Python HealthResponse (inference_server.py)
// ============================================================================

using System.Text.Json.Serialization;  // JSON 属性映射特性

namespace YoloSeg.Client;

// ===========================================================================
// Public 模型 — 对外暴露的业务数据结构
// ===========================================================================

/// <summary>
/// 单个检测目标
/// <para>
/// 表示模型在图像中检测到的一个目标实例，包含类别、置信度、位置和轮廓。
/// </para>
/// </summary>
public class Detection
{
    /// <summary>
    /// 类别 ID (从 0 开始的整数)
    /// <para>对应模型训练时的类别编号，如 0=person, 1=bicycle 等</para>
    /// </summary>
    public int ClassId { get; set; }

    /// <summary>
    /// 类别名称 (如 "person", "car", "defect")
    /// <para>由模型的 names 字典提供，便于直接显示</para>
    /// </summary>
    public string ClassName { get; set; } = string.Empty;

    /// <summary>
    /// 置信度 (0~1)
    /// <para>
    /// 模型对该检测的确信程度。0.25 以下通常被过滤，0.8 以上较为可靠。
    /// 可通过 conf 参数调整阈值。
    /// </para>
    /// </summary>
    public float Confidence { get; set; }

    /// <summary>
    /// 边界框 [x1, y1, x2, y2] 像素坐标
    /// <para>
    /// (x1, y1) = 左上角, (x2, y2) = 右下角。
    /// 坐标相对于原图 (非模型输入尺寸)。
    /// </para>
    /// </summary>
    public float[] BBox { get; set; } = Array.Empty<float>();

    /// <summary>
    /// 分割轮廓多边形 [[x,y], [x,y], ...] 像素坐标
    /// <para>
    /// 目标的精确轮廓 (比 BBox 更精细)。
    /// 可用于绘制多边形、计算面积、生成二值掩码等。
    /// 坐标相对于原图。
    /// </para>
    /// </summary>
    public float[][] MaskPolygon { get; set; } = Array.Empty<float[]>();

    /// <summary>格式化输出，方便调试和日志</summary>
    public override string ToString()
        => $"[{ClassName}] conf={Confidence:F2} bbox=[{string.Join(", ", BBox.Select(v => v.ToString("F1")))}]";
}


/// <summary>
/// 单张图像的推理结果
/// <para>
/// 对应 Python 端 PredictionResult + 标注图像的 base64 解码结果。
/// 由 YoloSegClient.PredictAsync() 返回。
/// </para>
/// </summary>
public class PredictionResult
{
    /// <summary>原图尺寸 [H, W]</summary>
    public int[] ImageShape { get; set; } = Array.Empty<int>();

    /// <summary>模型推理耗时 (毫秒)，不含网络传输</summary>
    public double InferenceTimeMs { get; set; }

    /// <summary>检测目标列表</summary>
    public List<Detection> Detections { get; set; } = new();

    /// <summary>
    /// 带标注的渲染图像数据 (JPEG 字节)。
    /// <para>
    /// 由服务端绘制 bbox + mask + label 后编码为 JPEG。
    /// 可直接写入文件: File.WriteAllBytes("result.jpg", AnnotatedImageData)
    /// 或转换为 WPF BitmapImage / WinForms Bitmap 用于 GUI 显示。
    /// </para>
    /// </summary>
    public byte[]? AnnotatedImageData { get; set; }

    /// <summary>检测到的目标数量 (便捷属性)</summary>
    public int Count => Detections.Count;
}


/// <summary>
/// 服务健康状态
/// <para>
/// 对应服务端 GET /health 端点的响应。
/// 用于客户端判断服务是否已就绪 (模型是否已加载完毕)。
/// </para>
/// </summary>
public class HealthStatus
{
    /// <summary>"ready" 或 "not_ready"</summary>
    public string Status { get; set; } = string.Empty;

    /// <summary>推理设备 (如 "cuda:0", "cpu")</summary>
    public string Device { get; set; } = string.Empty;

    /// <summary>模型文件路径</summary>
    public string ModelPath { get; set; } = string.Empty;

    /// <summary>类别名称映射 {id: name}</summary>
    public Dictionary<string, string> ClassNames { get; set; } = new();

    /// <summary>服务是否就绪 (便捷属性)</summary>
    public bool IsReady => Status == "ready";
}


/// <summary>
/// 大图切片推理结果
/// <para>
/// 对应 Python 端 TiledPredictionResult。
/// 由 YoloSegClient.PredictTiledAsync() 返回。
/// 所有检测坐标已映射回原图坐标系，且经过跨 tile NMS 去重。
/// </para>
/// </summary>
public class TiledPredictionResult
{
    /// <summary>原图尺寸 [H, W]</summary>
    public int[] OriginalShape { get; set; } = Array.Empty<int>();

    /// <summary>切片尺寸 (像素)</summary>
    public int TileSize { get; set; }

    /// <summary>相邻切片重叠像素数</summary>
    public int Overlap { get; set; }

    /// <summary>总切片数 (= 网格行数 × 网格列数)</summary>
    public int TotalTiles { get; set; }

    /// <summary>所有 tile 的推理总耗时 (毫秒)</summary>
    public double TotalInferenceTimeMs { get; set; }

    /// <summary>检测目标列表 (坐标已映射回原图 + NMS 去重)</summary>
    public List<Detection> Detections { get; set; } = new();

    /// <summary>
    /// 带标注的完整大图数据 (JPEG 字节)。
    /// <para>
    /// 若请求时指定了 annotate_scale (如 0.5)，则图像已降采样，
    /// 减少传输和存储开销。
    /// </para>
    /// </summary>
    public byte[]? AnnotatedImageData { get; set; }

    /// <summary>检测到的目标数量</summary>
    public int Count => Detections.Count;
}


// ===========================================================================
// Internal 模型 — JSON 反序列化专用
// ===========================================================================
//
// 【为什么需要两套模型？】
// Python FastAPI 返回的 JSON 字段名是 snake_case (如 class_id, image_shape)，
// 而 C# 的命名规范是 PascalCase (如 ClassId, ImageShape)。
//
// 解决方案: 使用 [JsonPropertyName] 特性将 JSON 字段名映射到 C# 属性名。
// 这些 internal 类仅在 YoloSegClient 内部使用，外部代码看到的是上面的 Public 模型。
//
// 数据转换流程:
//   JSON string → JsonSerializer.Deserialize<XxxApiResponse>() → XxxApiResponse
//     → ConvertResult() / ConvertTiledResult() → PredictionResult / TiledPredictionResult
// ---------------------------------------------------------------------------

/// <summary>
/// [内部] 单个检测目标的 JSON 反序列化模型
/// <para>对应 Python DetectionResponse</para>
/// </summary>
internal class DetectionApiResponse
{
    [JsonPropertyName("class_id")]       // JSON: "class_id" → C#: ClassId
    public int ClassId { get; set; }

    [JsonPropertyName("class_name")]
    public string ClassName { get; set; } = string.Empty;

    [JsonPropertyName("confidence")]
    public float Confidence { get; set; }

    [JsonPropertyName("bbox")]
    public float[] BBox { get; set; } = Array.Empty<float>();

    [JsonPropertyName("mask_polygon")]
    public float[][] MaskPolygon { get; set; } = Array.Empty<float[]>();
}

/// <summary>
/// [内部] 单张推理结果的 JSON 反序列化模型
/// <para>对应 Python PredictionResponse</para>
/// </summary>
internal class PredictionApiResponse
{
    [JsonPropertyName("image_shape")]
    public int[] ImageShape { get; set; } = Array.Empty<int>();

    [JsonPropertyName("inference_time_ms")]
    public double InferenceTimeMs { get; set; }

    // 标注图像以 base64 字符串形式传输 (因为 JSON 不支持二进制数据)
    // 客户端收到后用 Convert.FromBase64String() 还原为 byte[]
    [JsonPropertyName("annotated_image_base64")]
    public string AnnotatedImageBase64 { get; set; } = string.Empty;

    [JsonPropertyName("detections")]
    public List<DetectionApiResponse> Detections { get; set; } = new();
}

/// <summary>
/// [内部] 健康检查结果的 JSON 反序列化模型
/// <para>对应 Python HealthResponse</para>
/// </summary>
internal class HealthApiResponse
{
    [JsonPropertyName("status")]
    public string Status { get; set; } = string.Empty;

    [JsonPropertyName("device")]
    public string Device { get; set; } = string.Empty;

    [JsonPropertyName("model_path")]
    public string ModelPath { get; set; } = string.Empty;

    [JsonPropertyName("class_names")]
    public Dictionary<string, string> ClassNames { get; set; } = new();
}

/// <summary>
/// [内部] 大图切片推理结果的 JSON 反序列化模型
/// <para>对应 Python TiledPredictionResponse</para>
/// </summary>
internal class TiledPredictionApiResponse
{
    [JsonPropertyName("original_shape")]
    public int[] OriginalShape { get; set; } = Array.Empty<int>();

    [JsonPropertyName("tile_size")]
    public int TileSize { get; set; }

    [JsonPropertyName("overlap")]
    public int Overlap { get; set; }

    [JsonPropertyName("total_tiles")]
    public int TotalTiles { get; set; }

    [JsonPropertyName("total_inference_time_ms")]
    public double TotalInferenceTimeMs { get; set; }

    [JsonPropertyName("annotated_image_base64")]
    public string AnnotatedImageBase64 { get; set; } = string.Empty;

    [JsonPropertyName("detections")]
    public List<DetectionApiResponse> Detections { get; set; } = new();
}
