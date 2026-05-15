"""
大图切片推理测试脚本

【用途】
本地快速验证 tiled_inference 模块的切片推理功能，
无需启动 FastAPI 服务或 Docker 容器，直接调用 Python API。

【使用方式】
python test_tiled_inference.py

【前提条件】
- 模型权重文件 yolov8l-seg.pt 存在于当前目录
- 测试图像 test2.jpg 存在于当前目录
- 已安装 ultralytics, torch, torchvision, opencv-python
"""

from tiled_inference import predict_tiled       # 大图切片推理完整流程
from yolo_seg_service import YOLOSegService     # 核心推理服务 (模型加载)
import cv2

# 1. 初始化推理服务 (模型一次性加载到 GPU)
service = YOLOSegService("yolov8l-seg.pt")

# 2. 读取测试图像
image = cv2.imread("test2.jpg")

# 3. 执行切片推理
#    tile_size=640  → 切片尺寸，与模型输入尺寸匹配
#    overlap=100    → 相邻 tile 重叠 100px，确保边界目标被覆盖
#    nms_iou=0.1    → 跨 tile NMS 阈值 (较低值 → 更激进地去重)
#    batch_size=8   → 每批 8 个 tile 送 GPU
#    annotate_scale=1 → 标注图不降采样 (原尺寸输出)
result = predict_tiled(
    service, image,
    tile_size=640,
    overlap=100,
    nms_iou=0.1,
    batch_size=8,
    annotate_scale=1,
)

# 4. 输出结果
print(f"Detections: {len(result.detections)}")
cv2.imwrite("annotated.jpg", result.annotated_image)
