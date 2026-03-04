from ultralytics.data.utils import check_det_dataset
import cv2

# 加载数据集配置（无需修改 dataset.yaml 的增强参数）
data_info = check_det_dataset("ultralytics/cfg/datasets/defect_detection.yaml")
print("数据集信息:", data_info)
# # 生成增强后的样本（保存 3 张示例）
# for i in range(300):
#     # 获取增强后的图像和标签（augment=True 触发增强）
#     image, labels, _, _ = data_info["train"].get_image_and_labels(i, augment=True)
#
#     # 保存增强后的图像
#     cv2.imwrite(f"augmented_{i}.jpg", image)
#
#     # 解析并保存标签（YOLO 格式）
#     with open(f"augmented_{i}.txt", "w") as f:
#         for label in labels:
#             class_id, x_center, y_center, width, height = label.tolist()
#             # 将坐标值转为字符串并写入文件
#             line = f"{int(class_id)} {x_center} {y_center} {width} {height}\n"
#             f.write(line)