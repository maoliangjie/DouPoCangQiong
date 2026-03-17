import os
import cv2
import numpy as np
from stage1 import stage1_pixelize_improved
from stage2 import stage2_map_and_label_improved, render_plan_image
from mard_221_palette import MARD_221

# ============================================================
# 参数配置
# ============================================================

# 基础
TARGET_SIZE = (48, 48)
RESIZE_MODE = "stretch" 
BG_COLOR = (255, 255, 255)

# Stage 1: 下采样
PRE_ENHANCE_MODE = "both"
CLAHE_CLIP_LIMIT = 2.5
UNSHARP_AMOUNT = 1.5
BRIGHTNESS_BOOST = 15
SUPERPIXELS = 400
BILATERAL_D = 7

# Stage 1: 边缘 (保持弱边缘检测，主要靠 Stage 2 过滤)
EDGE_DETECT_MODE = "on"
EDGE_RESIZE_MODE = "strength"
EDGE_STRENGTH_SMALL_THRESH = 50  
EDGE_DILATE_KERNEL = 1           

# Stage 2: 颜色与边缘
MAX_COLORS = 20           # 聚类算法能很好地控制颜色，20色通常比16色更有层次感
EDGE_COLOR_CODE = "H7"    # 黑色
EDGE_STRENGTH_THRESH = 125 # 稍微调高一点点，配合中值滤波后的图像
DENOISE_STRENGTH = 1      # 1=开启中值滤波

# Plan
PLAN_CELL_SIZE = 24

def run_pipeline(input_path, output_dir="target"):
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(input_path))[0]
    
    codes = list(MARD_221.keys())
    palette_rgb = np.array(list(MARD_221.values()), dtype=np.uint8)
    edge_color = np.array(MARD_221[EDGE_COLOR_CODE][::-1], dtype=np.uint8)
    
    print(f"Processing: {input_path}")
    
    # ==========================================
    # Stage 1
    # ==========================================
    pixel_img, edges_small, edge_strength = stage1_pixelize_improved(
        path=input_path,
        target_size=TARGET_SIZE,
        superpixels=SUPERPIXELS,
        resize_mode=RESIZE_MODE,
        bg_color=BG_COLOR,
        pre_enhance_mode=PRE_ENHANCE_MODE,
        clahe_clip_limit=CLAHE_CLIP_LIMIT,
        unsharp_amount=UNSHARP_AMOUNT,
        brightness_boost=BRIGHTNESS_BOOST,
        bilateral_d=BILATERAL_D,
        edge_detect_mode=EDGE_DETECT_MODE,
        edge_resize_mode=EDGE_RESIZE_MODE,
        edge_strength_small_thresh=EDGE_STRENGTH_SMALL_THRESH,
        edge_dilate_kernel=EDGE_DILATE_KERNEL,
    )
    
    cv2.imwrite(os.path.join(output_dir, f"{base_name}_stage1.png"), pixel_img)
    print("  Stage 1 Done.")

    # ==========================================
    # Stage 2
    # ==========================================
    mapped, code_grid, color_counts = stage2_map_and_label_improved(
        pixel_img_bgr=pixel_img,
        edges_small=edges_small,
        edge_color=edge_color,
        full_palette_rgb=palette_rgb,
        codes=codes,
        max_colors=MAX_COLORS,
        edge_strength_small=edge_strength,
        edge_strength_thresh=EDGE_STRENGTH_THRESH, 
        edge_mode="on",
        denoise_strength=DENOISE_STRENGTH
    )
    
    cv2.imwrite(os.path.join(output_dir, f"{base_name}_beads.png"), mapped)
    print("  Stage 2 Done.")
    
    # ==========================================
    # Plan
    # ==========================================
    plan = render_plan_image(mapped, code_grid, PLAN_CELL_SIZE, color_counts)
    cv2.imwrite(os.path.join(output_dir, f"{base_name}_plan.png"), plan)
    
    print(f"\nColor Usage ({len(color_counts)} colors):")
    for code, count in color_counts:
        print(f"  {code}: {count}")
    print(f"  Total Beads: {sum(c for _, c in color_counts)}")

if __name__ == "__main__":
    SRC_DIR = "src"
    input_file = "2_3-removebg.png" # 修改为你的文件名
    run_pipeline(os.path.join(SRC_DIR, input_file))