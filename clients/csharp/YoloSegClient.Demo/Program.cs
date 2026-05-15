// ============================================================================
// YOLOv8-Seg 推理客户端 C# 演示程序
//
// 【程序职责】
// 这是一个完整的端到端演示，展示如何使用 YoloSegClient 调用推理服务。
// 覆盖三种推理模式: 单张推理、批量推理、大图切片推理。
//
// 【前提条件】
//   1. Docker 推理服务已启动:
//      docker run -d --gpus all -p 8000:8000 --name yolo-server yolov8-seg-service
//   2. 等待服务就绪 (约 10~30 秒)
//   3. 准备测试图像文件
//
// 【运行方式】
//   dotnet run                                      → 使用默认测试图像
//   dotnet run -- D:\images\test1.jpg               → 指定单张图像
//   dotnet run -- D:\images\test1.jpg test2.jpg     → 指定多张图像
//
// 【执行流程】
//   1. 创建客户端 → 连接推理服务
//   2. 轮询等待服务就绪 (WaitForReadyAsync)
//   3. 单张推理 → 保存标注图像
//   4. 批量推理 → 统计吞吐量
//   5. 大图切片推理 → 自动切片 + NMS + 标注
//   6. 所有结果保存到 results/ 目录
// ============================================================================

using YoloSeg.Client;  // 引入 YoloSegClient 和数据模型

// ---- 配置常量 ----
const string serviceUrl = "http://localhost:8000";  // 推理服务地址
const string outputDir = "results";                 // 结果输出目录

Console.WriteLine("=" + new string('=', 59));
Console.WriteLine(" YOLOv8-Seg C# 推理客户端演示");
Console.WriteLine("=" + new string('=', 59));
Console.WriteLine();

// ---- 初始化客户端 ----
// using 语句: 作用域结束时自动调用 Dispose()，释放 HttpClient 连接池
using var client = new YoloSegClient(serviceUrl);

// ---- 等待服务就绪 ----
// Docker 容器启动后模型加载需要 5~30 秒
// WaitForReadyAsync 会每秒轮询 /health 端点，最多等待 60 秒
Console.Write($"正在连接推理服务 ({serviceUrl}) ...");
var ready = await client.WaitForReadyAsync(timeoutSeconds: 60);
if (!ready)
{
    Console.WriteLine(" 失败！");
    Console.WriteLine("请确认 Docker 推理服务已启动：");
    Console.WriteLine("  docker run -d --gpus all -p 8000:8000 --name yolo-server yolov8-seg-service");
    return;
}

// 服务就绪后获取服务信息
var health = await client.HealthCheckAsync();
Console.WriteLine($" 已连接");
Console.WriteLine($"  设备  : {health.Device}");     // 如 "cuda:0"
Console.WriteLine($"  模型  : {health.ModelPath}");   // 如 "./model.pt"
Console.WriteLine($"  类别数: {health.ClassNames.Count}");
Console.WriteLine();

// ---- 获取输入图像路径 ----
// 优先使用命令行参数，否则使用默认测试图像
var imagePaths = args.Length > 0
    ? args.ToList()
    : new List<string>
    {
        // 默认测试图像路径 (根据实际环境修改)
        //Path.Combine("..", "..", "..", "..", "..", "ultralytics", "assets", "bus.jpg"),
        "D:\\Machine Vision Learning\\深度学习\\YOLO系列资料整理\\ultralytics-yolov8\\test.jpg"
    };

// 验证文件存在 (跳过不存在的文件)
var validPaths = new List<string>();
foreach (var path in imagePaths)
{
    if (File.Exists(path))
    {
        validPaths.Add(path);
    }
    else
    {
        Console.WriteLine($"[跳过] 文件不存在: {path}");
    }
}

if (validPaths.Count == 0)
{
    Console.WriteLine("没有有效的图像文件。请提供图像路径作为命令行参数。");
    Console.WriteLine("用法: dotnet run -- <图像路径1> [图像路径2] ...");
    return;
}

// 创建输出目录 (不存在则自动创建)
Directory.CreateDirectory(outputDir);

// ====================================================================
// 演示 1: 单张图像推理
// ====================================================================
// PredictAsync 内部:
//   1. 读取图像文件 → byte[]
//   2. 构建 multipart/form-data → POST /predict
//   3. 接收 JSON 响应 → 反序列化 → PredictionResult
Console.WriteLine($"{"=",-60}");
Console.WriteLine($" 单张图像推理: {Path.GetFileName(validPaths[0])}");
Console.WriteLine($"{"=",-60}");

var singleResult = await client.PredictAsync(validPaths[0]);

Console.WriteLine($"  图像尺寸 : {singleResult.ImageShape[0]}x{singleResult.ImageShape[1]}");
Console.WriteLine($"  推理耗时 : {singleResult.InferenceTimeMs:F1} ms");
Console.WriteLine($"  检测目标 : {singleResult.Count} 个");

// 遍历每个检测目标 (Detection.ToString() 已格式化输出)
foreach (var det in singleResult.Detections)
{
    Console.WriteLine($"    {det}");
}

// 保存标注图像
// AnnotatedImageData 是 JPEG 格式的 byte[]，直接写入文件即可
if (singleResult.AnnotatedImageData != null)
{
    var outPath = Path.Combine(outputDir, "single_result.jpg");
    await File.WriteAllBytesAsync(outPath, singleResult.AnnotatedImageData);
    Console.WriteLine($"  标注图像 → {outPath}");
}
Console.WriteLine();

// ====================================================================
// 演示 2: 批量图像推理
// ====================================================================
// 将多张图像打包在一个 HTTP 请求中发送
// 优势: 减少 HTTP 往返 + GPU 批量并行 → 吞吐量远高于逐张推理
if (validPaths.Count >= 1)
{
    // 复制图像列表以模拟批量 (至少 2 张)
    // 实际使用时传入真实的多张不同图像
    var batchPaths = validPaths.Count >= 2
        ? validPaths
        : Enumerable.Repeat(validPaths[0], 10).ToList();

    Console.WriteLine($"{"=",-60}");
    Console.WriteLine($" 批量推理: {batchPaths.Count} 张图像");
    Console.WriteLine($"{"=",-60}");

    // Stopwatch: 高精度计时器，测量端到端耗时 (含网络传输)
    var sw = System.Diagnostics.Stopwatch.StartNew();
    var batchResults = await client.PredictBatchAsync(batchPaths);
    sw.Stop();

    Console.WriteLine($"  总耗时     : {sw.ElapsedMilliseconds} ms");
    Console.WriteLine($"  平均每张   : {sw.ElapsedMilliseconds / (double)batchResults.Count:F1} ms");
    Console.WriteLine();

    for (var i = 0; i < batchResults.Count; i++)
    {
        var r = batchResults[i];
        Console.WriteLine($"  图像 {i}: {r.Count} 个目标, {r.InferenceTimeMs:F1} ms");

        // 保存每张标注图像
        if (r.AnnotatedImageData != null)
        {
            var outPath = Path.Combine(outputDir, $"batch_result_{i}.jpg");
            await File.WriteAllBytesAsync(outPath, r.AnnotatedImageData);
        }
    }
    Console.WriteLine($"  标注图像已保存到 {outputDir}/");
}

// ====================================================================
// 演示 3: 大图切片推理
// ====================================================================
// 适用于高分辨率图像 (如 8192×8192 的工业检测图像)。
// 服务端自动处理: 切片 → 批量推理 → 坐标映射 → 跨 tile NMS → 标注
// C# 端只需发送一张大图，无需额外处理。
Console.WriteLine();
Console.WriteLine($"{"=",-60}");
Console.WriteLine($" 大图切片推理: {Path.GetFileName(validPaths[0])}");
Console.WriteLine($"{"=",-60}");

var tiledResult = await client.PredictTiledAsync(
    validPaths[0],
    tileSize: 640,          // 切片尺寸，与模型 imgsz 一致
    overlap: 100,           // 相邻 tile 重叠 100px (确保边界目标被覆盖)
    nmsIou: 0.5f,           // 跨 tile NMS 阈值 (IoU > 0.5 的框视为重复)
    batchSize: 8,           // 每批 8 个 tile 送 GPU (根据显存调整)
    annotateScale: 1.0f);   // 标注图不降采样 (1.0 = 原尺寸)

Console.WriteLine($"  原图尺寸  : {tiledResult.OriginalShape[0]}x{tiledResult.OriginalShape[1]}");
Console.WriteLine($"  切片参数  : tile={tiledResult.TileSize}, overlap={tiledResult.Overlap}");
Console.WriteLine($"  切片数    : {tiledResult.TotalTiles}");
Console.WriteLine($"  检测目标  : {tiledResult.Count} 个");
Console.WriteLine($"  总耗时    : {tiledResult.TotalInferenceTimeMs:F1} ms");

foreach (var det in tiledResult.Detections)
{
    Console.WriteLine($"    {det}");
}

if (tiledResult.AnnotatedImageData != null)
{
    var outPath = Path.Combine(outputDir, "tiled_result.jpg");
    await File.WriteAllBytesAsync(outPath, tiledResult.AnnotatedImageData);
    Console.WriteLine($"  标注图像 → {outPath}");
}

Console.WriteLine();
Console.WriteLine("演示完成。");
