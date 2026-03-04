from ultralytics.data.utils import check_det_dataset
from ultralytics.data.dataset import YOLODataset
import cv2
import os
import torch

# 加载数据集配置
data_info = check_det_dataset("defect_detection.yaml")
img_path = data_info["train"]

# 创建数据集实例（原始长度 1500）
dataset = YOLODataset(
    img_path=img_path,
    data=data_info,
    augment=True)

# 定义保存目录
save_image_dir = "dataset/images"
save_label_dir = "dataset/labels"
os.makedirs(save_image_dir, exist_ok=True)
os.makedirs(save_label_dir, exist_ok=True)

# 生成 6000 张增强样本（每个原始样本生成 4 次增强）
for i in range(6000):
    idx = i % len(dataset)  # 循环索引 0~1499
    sample = dataset[idx]
    image = sample['img']
    cls = sample['cls']
    bboxes = sample['bboxes']

    # 处理空标签并合并维度
    if cls.numel() == 0 or bboxes.numel() == 0:
        labels = torch.empty((0, 5))
    else:
        cls = cls.unsqueeze(1) if len(cls.shape) == 1 else cls
        labels = torch.cat([cls, bboxes], dim=1)

    # 转换图像通道顺序
    image_np = image.permute(1, 2, 0).numpy()
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    # 保存图像和标签
    image_path = os.path.join(save_image_dir, f"augmented_{i}.jpg")
    label_path = os.path.join(save_label_dir, f"augmented_{i}.txt")

    cv2.imwrite(image_path, image_bgr)
    with open(label_path, "w") as f:
        for label in labels:
            class_id, x_center, y_center, width, height = label.tolist()
            line = f"{int(class_id)} {x_center} {y_center} {width} {height}\n"
            f.write(line)

print("增强文件保存完成！")