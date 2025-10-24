import torch
import numpy as np
from PIL import Image
import cv2
import os
import glob
import argparse
from segment_anything import SamPredictor, sam_model_registry, SamAutomaticMaskGenerator


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='使用SAM模型批量分割图片')

    # 设置默认值，这样就不需要每次都输入
    parser.add_argument('--input_dir', type=str, default='datasets/my_images', help='输入图片文件夹路径')
    parser.add_argument('--output_dir', type=str, default='datasets/masks', help='输出掩码文件夹路径')
    parser.add_argument('--checkpoint', type=str, default='sam_vit_b_01ec64.pth', help='SAM权重文件路径')
    parser.add_argument('--model_type', type=str, default='vit_b', choices=['vit_b', 'vit_l', 'vit_h'],
                        help='SAM模型类型')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'], help='运行设备')
    parser.add_argument('--points_per_side', type=int, default=32, help='每边生成的点数')
    parser.add_argument('--min_mask_area', type=int, default=100, help='最小掩码区域面积')
    parser.add_argument('--output_format', type=str, default='png', choices=['png', 'jpg'], help='输出格式')
    parser.add_argument('--save_combined', action='store_true', help='是否保存组合掩码')
    parser.add_argument('--save_overlay', action='store_true', help='是否保存彩色叠加效果图')
    parser.add_argument('--save_extracted', action='store_true', default=True, help='是否保存提取的彩色区域')

    return parser.parse_args()


def ensure_checkpoint_exists(checkpoint_path):
    """检查权重文件是否存在"""
    if not os.path.exists(checkpoint_path):
        print(f"错误: 找不到权重文件 {checkpoint_path}")
        print("请从以下链接下载SAM权重文件:")
        print("ViT-B: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth")
        print("ViT-L: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth")
        print("ViT-H: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth")
        return False
    return True


def setup_model(checkpoint_path, model_type, device):
    """设置SAM模型"""
    print(f"加载模型: {model_type}")
    print(f"权重文件: {checkpoint_path}")

    sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
    sam.to(device=device)

    return sam


def create_mask_generator(sam, points_per_side=32, min_mask_area=100):
    """创建自动掩码生成器"""
    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=points_per_side,
        pred_iou_thresh=0.86,
        stability_score_thresh=0.92,
        crop_n_layers=1,
        crop_n_points_downscale_factor=2,
        min_mask_region_area=min_mask_area,
    )
    return mask_generator


def extract_color_regions(original_image, masks):
    """提取分割区域的彩色原图部分"""
    # 创建黑色背景
    extracted_color = np.zeros_like(original_image)

    # 创建合并掩码（所有分割区域的并集）
    combined_mask = np.zeros(original_image.shape[:2], dtype=np.bool_)
    for mask_data in masks:
        mask = mask_data["segmentation"]
        combined_mask = np.logical_or(combined_mask, mask)

    # 在掩码区域显示原图的彩色部分
    extracted_color[combined_mask] = original_image[combined_mask]

    return extracted_color


def extract_individual_color_regions(original_image, masks, min_area=100):
    """提取每个分割区域的彩色原图部分（单独保存）"""
    individual_extractions = []

    for i, mask_data in enumerate(masks):
        mask = mask_data["segmentation"]

        # 过滤太小的区域
        if np.sum(mask) < min_area:
            continue

        # 创建黑色背景
        extracted = np.zeros_like(original_image)
        # 在掩码区域显示原图的彩色部分
        extracted[mask] = original_image[mask]

        individual_extractions.append(extracted)

    return individual_extractions


def create_white_background_extraction(original_image, masks):
    """在白底背景上显示提取的彩色区域"""
    # 创建白色背景
    white_bg_extraction = np.ones_like(original_image) * 255

    # 创建合并掩码
    combined_mask = np.zeros(original_image.shape[:2], dtype=np.bool_)
    for mask_data in masks:
        mask = mask_data["segmentation"]
        combined_mask = np.logical_or(combined_mask, mask)

    # 在掩码区域显示原图的彩色部分
    white_bg_extraction[combined_mask] = original_image[combined_mask]

    return white_bg_extraction


def create_comparison_grid(original_image, extracted_color, white_bg_extraction, individual_extractions):
    """创建对比网格图"""
    h, w = original_image.shape[:2]

    # 调整图像大小以适合网格
    scale = 0.4  # 更小的缩放比例以适应更多图像
    new_h, new_w = int(h * scale), int(w * scale)

    # 调整主要图像
    orig_resized = cv2.resize(original_image, (new_w, new_h))
    extracted_resized = cv2.resize(extracted_color, (new_w, new_h))
    white_bg_resized = cv2.resize(white_bg_extraction, (new_w, new_h))

    # 创建顶部行：原图 + 提取结果 + 白底提取
    top_row = np.hstack([orig_resized, extracted_resized, white_bg_resized])

    # 创建底部行：单个提取结果（最多显示3个）
    bottom_images = []
    for i, individual in enumerate(individual_extractions[:3]):  # 最多显示3个
        individual_resized = cv2.resize(individual, (new_w, new_h))
        bottom_images.append(individual_resized)

    # 如果不足3个，用黑色图像填充
    while len(bottom_images) < 3:
        bottom_images.append(np.zeros((new_h, new_w, 3), dtype=np.uint8))

    bottom_row = np.hstack(bottom_images)

    # 合并网格
    grid = np.vstack([top_row, bottom_row])

    # 添加标签
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    color = (255, 255, 255)
    shadow_color = (0, 0, 0)

    labels_top = ["Original", "Extracted Color", "White BG"]
    labels_bottom = ["Individual 1", "Individual 2", "Individual 3"]

    # 添加顶部标签（带阴影效果）
    for i, label in enumerate(labels_top):
        x_pos = i * new_w + 10
        # 阴影
        cv2.putText(grid, label, (x_pos + 1, 31), font, font_scale, shadow_color, thickness)
        # 文字
        cv2.putText(grid, label, (x_pos, 30), font, font_scale, color, thickness)

    # 添加底部标签（带阴影效果）
    for i, label in enumerate(labels_bottom):
        x_pos = i * new_w + 10
        y_pos = new_h + 30
        # 阴影
        cv2.putText(grid, label, (x_pos + 1, y_pos + 1), font, font_scale, shadow_color, thickness)
        # 文字
        cv2.putText(grid, label, (x_pos, y_pos), font, font_scale, color, thickness)

    return grid


def process_single_image(image_path, mask_generator, output_dir, save_combined=False, save_overlay=False,
                         save_extracted=True, output_format='png'):
    """处理单张图片"""
    # 读取图片
    image = cv2.imread(image_path)
    if image is None:
        print(f"  错误: 无法读取图片 {image_path}")
        return 0

    original_image = image.copy()
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 生成掩码
    masks = mask_generator.generate(image_rgb)

    if len(masks) == 0:
        print(f"  未检测到任何目标")
        return 0

    base_name = os.path.splitext(os.path.basename(image_path))[0]

    # 创建图片特定的输出目录
    img_output_dir = os.path.join(output_dir, base_name)
    os.makedirs(img_output_dir, exist_ok=True)

    # 保存原始图片
    cv2.imwrite(os.path.join(img_output_dir, f"original.{output_format}"), original_image)

    # 保存每个掩码
    valid_masks = 0
    all_masks_combined = np.zeros(image_rgb.shape[:2], dtype=np.uint8)

    for j, mask_data in enumerate(masks):
        mask = mask_data["segmentation"]

        # 过滤太小的掩码
        if np.sum(mask) < 100:  # 面积阈值
            continue

        valid_masks += 1

        # 保存单个掩码
        mask_image = (mask * 255).astype(np.uint8)
        mask_save_path = os.path.join(img_output_dir, f"mask_{valid_masks:03d}.{output_format}")
        Image.fromarray(mask_image).save(mask_save_path)

        # 添加到组合掩码（用不同灰度值区分）
        all_masks_combined[mask] = min(255, valid_masks * 50)

    # 保存组合掩码
    if save_combined and valid_masks > 0:
        combined_path = os.path.join(img_output_dir, f"combined_masks.{output_format}")
        Image.fromarray(all_masks_combined).save(combined_path)

    # 保存彩色叠加效果图
    if save_overlay and valid_masks > 0:
        # 创建彩色叠加效果
        overlay = original_image.copy()

        # 为每个掩码创建随机颜色
        colors = []
        for i in range(valid_masks):
            colors.append(np.random.randint(0, 255, 3).tolist())

        # 应用颜色叠加
        mask_idx = 0
        for j, mask_data in enumerate(masks):
            mask = mask_data["segmentation"]
            if np.sum(mask) >= 100:
                color = colors[mask_idx]
                overlay[mask] = overlay[mask] * 0.6 + np.array(color) * 0.4
                mask_idx += 1

        overlay_path = os.path.join(img_output_dir, f"color_overlay.{output_format}")
        cv2.imwrite(overlay_path, overlay)

    # 保存提取的彩色区域
    if save_extracted and valid_masks > 0:
        # 1. 提取所有分割区域的彩色部分（黑底）
        extracted_color = extract_color_regions(original_image, masks)
        extracted_path = os.path.join(img_output_dir, f"extracted_color.{output_format}")
        cv2.imwrite(extracted_path, extracted_color)

        # 2. 在白底背景上显示提取的彩色区域
        white_bg_extraction = create_white_background_extraction(original_image, masks)
        white_bg_path = os.path.join(img_output_dir, f"extracted_white_bg.{output_format}")
        cv2.imwrite(white_bg_path, white_bg_extraction)

        # 3. 提取每个分割区域的彩色部分（单独保存）
        individual_extractions = extract_individual_color_regions(original_image, masks)
        for idx, individual in enumerate(individual_extractions):
            individual_path = os.path.join(img_output_dir, f"extracted_individual_{idx + 1:03d}.{output_format}")
            cv2.imwrite(individual_path, individual)

        # 4. 创建对比网格图
        comparison_grid = create_comparison_grid(original_image, extracted_color, white_bg_extraction,
                                                 individual_extractions)
        grid_path = os.path.join(img_output_dir, f"extraction_comparison.{output_format}")
        cv2.imwrite(grid_path, comparison_grid)

        print(f"  生成 {len(individual_extractions)} 个彩色提取区域")

    return valid_masks


def main():
    """主函数"""
    args = parse_arguments()

    # 检查权重文件
    if not ensure_checkpoint_exists(args.checkpoint):
        return

    # 设置设备
    if args.device == 'auto':
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    print(f"使用设备: {device}")

    # 检查输入目录
    if not os.path.exists(args.input_dir):
        print(f"错误: 输入目录不存在 {args.input_dir}")
        return

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 设置模型
    try:
        sam = setup_model(args.checkpoint, args.model_type, device)
        mask_generator = create_mask_generator(
            sam,
            points_per_side=args.points_per_side,
            min_mask_area=args.min_mask_area
        )
    except Exception as e:
        print(f"模型加载失败: {e}")
        return

    # 获取图片文件
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(glob.glob(os.path.join(args.input_dir, ext)))

    if not image_paths:
        print(f"在 {args.input_dir} 中未找到图片文件")
        return

    print(f"找到 {len(image_paths)} 张图片")
    print(f"输出目录: {args.output_dir}")
    print(f"参数: points_per_side={args.points_per_side}, min_mask_area={args.min_mask_area}")
    print("-" * 50)

    # 处理图片
    total_masks = 0
    successful_images = 0

    for i, image_path in enumerate(image_paths):
        print(f"处理 [{i + 1}/{len(image_paths)}]: {os.path.basename(image_path)}")

        try:
            masks_count = process_single_image(
                image_path,
                mask_generator,
                args.output_dir,
                save_combined=args.save_combined,
                save_overlay=args.save_overlay,
                save_extracted=args.save_extracted,
                output_format=args.output_format
            )

            if masks_count > 0:
                successful_images += 1
                total_masks += masks_count
                print(f"  生成 {masks_count} 个掩码")
            else:
                print(f"  未生成有效掩码")

        except Exception as e:
            print(f"  处理失败: {e}")

    # 输出统计信息
    print("-" * 50)
    print(f"处理完成!")
    print(f"成功处理: {successful_images}/{len(image_paths)} 张图片")
    print(f"总共生成: {total_masks} 个掩码")
    print(f"输出目录: {args.output_dir}")


if __name__ == "__main__":
    main()