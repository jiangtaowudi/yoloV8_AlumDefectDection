import os
import cv2
import albumentations as A
import random
import numpy as np
from tqdm import tqdm

# ===================== 配置参数 =====================
ORIGINAL_IMAGE_DIR = "datasets/images/val"  # 原始图像目录
ORIGINAL_LABEL_DIR = "datasets/labels/val"  # 原始标签目录
SAVE_DIR = "datasets/images_aug/val"  # 增强数据保存目录
NUM_AUGMENTS_PER_IMAGE = 4  # 每张图片的增强次数
SEED = 42  # 随机种子
IMG_SIZE = (640, 640)  # 输出图像尺寸
random.seed(SEED)
np.random.seed(SEED)

# ===================== 增强策略配置 =====================
def get_augmentation_pipeline(class_ids: list):
    """动态生成增强管道（修复括号不匹配问题）"""
    base_pipeline = [
        A.LongestMaxSize(max_size=max(IMG_SIZE)),
        A.PadIfNeeded(
            min_height=IMG_SIZE[1],
            min_width=IMG_SIZE[0],
            border_mode=cv2.BORDER_CONSTANT,
            value=(114, 114, 114)  # 修正点
        )
    ]

    # 根据类别添加特定增强（修正括号嵌套错误）
    if 0 in class_ids:  # 针对类别0的特殊增强
        base_pipeline += [
            A.GaussNoise(var_limit=(30.0, 80.0), p=0.5),  # 修正1：补全GaussNoise的闭合括号
            A.RandomRain(rain_type='heavy', p=0.3),
            A.Rotate(limit=30, p=0.5)  # 修正2：移除错误嵌套的括号
        ]
    elif 1 in class_ids:
        base_pipeline += [
            A.ISONoise(color_shift=(0.01, 0.05), p=0.5),  # 修正3：补全ISONoise的闭合括号
            A.RandomSunFlare(p=0.2),
            A.HorizontalFlip(p=0.5)
        ]
    else:  # 默认增强
        base_pipeline += [
            A.MotionBlur(blur_limit=7, p=0.3),
            A.RandomBrightnessContrast(p=0.5)
        ]

    # 必须包含的边界框安全增强（移出条件判断）
    base_pipeline += [
        A.BBoxSafeRandomCrop(p=0.8),  # 修正4：确保所有流程都包含安全裁剪
        A.Resize(height=IMG_SIZE[1], width=IMG_SIZE[0])
    ]

    return A.Compose(
        base_pipeline,
        bbox_params=A.BboxParams(
            format='yolo',
            min_visibility=0.4,
            label_fields=['class_ids']
        )
    )


# ===================== 核心处理函数 =====================
def process_image(image_path: str, label_path: str, save_dir: str):
    try:
        # 读取原始数据
        image = cv2.imread(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 解析标签
        bboxes = []
        class_ids = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                    bboxes.append([x_center, y_center, width, height])
                    class_ids.append(class_id)

        # 生成增强管道
        transform = get_augmentation_pipeline(class_ids)

        # 生成增强版本
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        for aug_idx in range(NUM_AUGMENTS_PER_IMAGE):
            transformed = transform(
                image=image,
                bboxes=bboxes,
                class_ids=class_ids
            )

            # 提取增强结果
            aug_image = transformed["image"]
            aug_bboxes = np.array(transformed["bboxes"])
            aug_class_ids = transformed["class_ids"]

            # 过滤无效目标
            valid_indices = [i for i, bbox in enumerate(aug_bboxes)
                             if bbox[2] > 0 and bbox[3] > 0]
            aug_bboxes = aug_bboxes[valid_indices]
            aug_class_ids = [aug_class_ids[i] for i in valid_indices]

            # 生成保存路径
            aug_image_name = f"{base_name}_aug{aug_idx}.jpg"
            aug_label_name = f"{base_name}_aug{aug_idx}.txt"

            # 保存图像（BGR格式）
            cv2.imwrite(
                os.path.join(save_dir, "images", aug_image_name),
                cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR)
            )

            # 保存标签
            with open(os.path.join(save_dir, "labels", aug_label_name), 'w') as f:
                for cls_id, bbox in zip(aug_class_ids, aug_bboxes):
                    line = f"{cls_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n"
                    f.write(line)

    except Exception as e:
        print(f"处理失败: {image_path} | 错误: {str(e)}")


# ===================== 主程序 =====================
if __name__ == "__main__":
    # 创建输出目录
    os.makedirs(os.path.join(SAVE_DIR, "images"), exist_ok=True)
    os.makedirs(os.path.join(SAVE_DIR, "labels"), exist_ok=True)

    # 获取文件列表
    image_files = [f for f in os.listdir(ORIGINAL_IMAGE_DIR)
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    # 带进度条处理
    for image_name in tqdm(image_files, desc="处理进度"):
        image_path = os.path.join(ORIGINAL_IMAGE_DIR, image_name)
        label_name = os.path.splitext(image_name)[0] + ".txt"
        label_path = os.path.join(ORIGINAL_LABEL_DIR, label_name)

        if not os.path.exists(label_path):
            print(f"\n警告: 缺失标签文件 {label_name}")
            continue

        process_image(image_path, label_path, SAVE_DIR)

    print(f"\n增强完成！结果保存在: {os.path.abspath(SAVE_DIR)}")
    print(f"生成统计: {len(image_files) * NUM_AUGMENTS_PER_IMAGE} 张增强图片")