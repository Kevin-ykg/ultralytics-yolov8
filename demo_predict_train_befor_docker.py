import torch
import onnx  # 仅在导出/解析 ONNX 模型时需要，推理模式下不使用
import numpy as np
from ultralytics.nn.tasks import SegmentationModel
from torch.nn.modules.container import Sequential, ModuleList
from torch.nn import Conv2d, BatchNorm2d
from ultralytics.nn.modules.conv import Conv
from torch.nn.modules.activation import SiLU
from ultralytics.nn.modules.block import C2f, Bottleneck  # 新增 Bottleneck
import os

torch.serialization.add_safe_globals([
    SegmentationModel, Sequential, ModuleList, Conv2d, BatchNorm2d, Conv, SiLU, C2f, Bottleneck
])
from ultralytics import YOLO
import ultralytics.data.dataset as ultralytics_dataset
import ultralytics.data.utils as ultralytics_data_utils



# 模型预测
# model_path = os.getenv("YOLO_MODEL", "./yolov8x-seg.pt")
# source_path = os.getenv(
#     "YOLO_SOURCE",
#     r"D:\Machine Vision Learning\深度学习\YOLO系列资料整理\ultralytics-yolov8\ultralytics\assets\bus.jpg",
# )
# yolo = YOLO(model_path, task="segment")
# result = yolo(
#     source=source_path,
#     save=True,
#     show=False,
#     batch = 1
# )

# print(result[0].masks.xy)



# data_root = r"D:\Machine Vision Learning\深度学习\YOLO系列资料整理\labelme标注数据转YOLO格式\ceramic_images_seg"
# data_yaml_path = os.path.join(data_root, "_ceramic_images_seg_test.yaml")

# data_root_yaml = data_root.replace("\\", "/")
# with open(data_yaml_path, "w", encoding="utf-8") as f:
#     f.write(f"path: {data_root_yaml}\n")
#     f.write("train: images/train\n")
#     f.write("val: images/val\n")
#     f.write("test: test_images\n")
#     f.write("names:\n")
#     for k, v in yolo.names.items():
#         f.write(f"  {k}: {v}\n")


# def _img2label_paths_custom(img_paths):
#     sa_images, sb_labels = f"{os.sep}images{os.sep}", f"{os.sep}labels{os.sep}"
#     sa_test_images, sb_test_labels = f"{os.sep}test_images{os.sep}", f"{os.sep}test_labels{os.sep}"
#     out = []
#     for x in img_paths:
#         if sa_images in x:
#             y = sb_labels.join(x.rsplit(sa_images, 1)).rsplit(".", 1)[0] + ".txt"
#         elif sa_test_images in x:
#             y = sb_test_labels.join(x.rsplit(sa_test_images, 1)).rsplit(".", 1)[0] + ".txt"
#         else:
#             y = x.rsplit(".", 1)[0] + ".txt"
#         out.append(y)
#     return out


# ultralytics_dataset.img2label_paths = _img2label_paths_custom
# ultralytics_data_utils.img2label_paths = _img2label_paths_custom

# metrics = yolo.val(
#     data=data_yaml_path,
#     split="test",
#     imgsz=640,
#     batch=1,
#     plots=True,
# )

# results = getattr(metrics, "results_dict", {})
# print("\n===== Evaluation (test) results_dict =====")
# print(results)

# def _get_metric(key):
#     v = results.get(key, None)
#     return float(v) if v is not None else None

# print("\n===== Key metrics =====")
# print(f"Box  P: {_get_metric('metrics/precision(B)')}")
# print(f"Box  R: {_get_metric('metrics/recall(B)')}")
# print(f"Box mAP50: {_get_metric('metrics/mAP50(B)')}")
# print(f"Box mAP50-95: {_get_metric('metrics/mAP50-95(B)')}")
# print(f"Mask P: {_get_metric('metrics/precision(M)')}")
# print(f"Mask R: {_get_metric('metrics/recall(M)')}")
# print(f"Mask mAP50: {_get_metric('metrics/mAP50(M)')}")
# print(f"Mask mAP50-95: {_get_metric('metrics/mAP50-95(M)')}")





# #模型导出
# # Load a model
# model = YOLO('./yolov8n-seg.pt')  # load an official model
# # #model = YOLO('path/to/best.pt')  # load a custom trained model

# # # 导出 ONNX，固定 batch=4
# model.export(
#     format="onnx",
#     imgsz=512,
#     batch=6,          # 关键：固定 batch
#     dynamic=False,    # 关闭动态 batch
#     opset=13
# )





#模型训练
#load a model,二选一
# model = YOLO("yolov8n-seg.pt")
model = YOLO("./ultralytics/cfg/models/v8/yolov8m-seg-CBAM.yaml")
# train the model,workers在windows中有冲突，需要设置为0
model.train(cfg="ultralytics/cfg/default.yaml")







#在终端中执行yolo cfg=default_copy.yaml可以进行模型的训练
#在终端中执行yolo task=detect mode=predict model=yolov8n.pt source=./ultralytics/assets/bus.jpg可以进行模型的预测
#在终端中执行yolo task=detect mode=predict model=yolov8s-seg.pt source=0 show=true save=true可以进行视频流的分割检测以及保存


# m = onnx.load("best_seg_m.onnx")
# shape = [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]
# print("output0 shape:", shape)

# # 计算类别数
# num_channels = shape[1]
# num_classes = num_channels - (4 + 1 + 32)
# print("推理出的类别数:", num_classes)

# 1. ONNX 输出通道数
# onnx_model = onnx.load("yolov8m-seg.onnx")
# shape = [d.dim_value for d in onnx_model.graph.output[0].type.tensor_type.shape.dim]
# num_channels = shape[1]
# num_classes = num_channels - (4 + 1 + 32)
# print("ONNX 推理类别数:", num_classes)

# # 2. 类别名称
# yolo_model = YOLO("yolov8m-seg.pt")
# print("训练模型类别数:", yolo_model.model.nc)
# print("类别名称:", yolo_model.names)