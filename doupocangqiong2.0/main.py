import os
import cv2
import numpy as np
from stage1 import stage1_pixelize
from stage2 import stage2_map_and_label, render_plan_image
from mard_221_palette import MARD_221


# Stage1 params (ordered to match stage1_pixelize steps)
TARGET_SIZE = (48, 48)  # Step 2 and Step 7 output grid size (w, h), fixed 48x48
RESIZE_MODE = "stretch"  # Step 2 size policy: "stretch"/"crop"/"pad"
BG_COLOR = (255, 255, 255)  # Step 2 background color (BGR), for alpha/pad

PRE_ENHANCE_MODE = "off"  # Step 3 pre-enhance: "off"/"clahe"/"unsharp"/"both"
CLAHE_CLIP_LIMIT = 2.0  # Step 3 CLAHE clipLimit (suggest 1.2~3.5)
CLAHE_TILE_GRID_SIZE = 8  # Step 3 CLAHE tileGridSize (suggest 4~16)
UNSHARP_AMOUNT = 1.2  # Step 3 unsharp amount (suggest 0.6~1.8)
UNSHARP_RADIUS = 1  # Step 3 unsharp radius (suggest 1~2)
UNSHARP_THRESHOLD = 2  # Step 3 unsharp threshold (suggest 0~8)

EDGE_DETECT_MODE = "on"  # Step 4 edge detect: "on"/"off"
CANNY_LOW = 60  # Step 4 Canny low (only used when edge_resize_mode="nearest")
CANNY_HIGH = 160  # Step 4 Canny high (only used when edge_resize_mode="nearest")
EDGE_BLUR_KSIZE = 5  # Step 4 pre-Canny blur kernel (>=3 and odd)
EDGE_BLUR_SIGMA = 0  # Step 4 pre-Canny blur sigma (>=0, 0=auto)

BILATERAL_D = 5  # Step 5 bilateral diameter (<=0 to disable)
BILATERAL_SIGMA_COLOR = 40  # Step 5 bilateral sigmaColor (0~200)
BILATERAL_SIGMA_SPACE = 40  # Step 5 bilateral sigmaSpace (0~200)

SUPERPIXELS = 350  # Step 6 SLIC segments (suggest 200~1200)

EDGE_RESIZE_MODE = "strength"  # Step 8 edge resize: "nearest"/"strength"
EDGE_STRENGTH_SMALL_THRESH = 55  # Step 8 threshold for strength mode (0~255)
EDGE_DILATE_KERNEL = 1  # Step 8 edge dilate kernel (>=1)
EDGE_CLOSE_KERNEL = 3  # Step 8 edge close kernel (>=1)
EDGE_MIN_AREA = 6  # Step 8 min edge component area (>=0)

DIRECT_PALETTE_MODE = "off"  # Step 9 skip KMeans: "on"/"off"
MAX_COLORS = 20  # Step 9 max KMeans colors (1~256)

GRID_CLEANUP_MODE = "on"  # Step 10 grid cleanup: "on"/"off"
GRID_CLEANUP_KSIZE = 3  # Step 10 cleanup window size (odd, >=3)
GRID_CLEANUP_ITERS = 1  # Step 10 cleanup iterations (>=1)
GRID_CLEANUP_MAJORITY = 5  # Step 10 majority threshold (1~9 for 3x3)
GRID_CLEANUP_EDGE_BAND = 1  # Step 10 protect edge band (pixels)

COLOR_MODE = "contrast"  # Step 11 style: "smooth"/"contrast"
EDGE_CONTRAST_STRENGTH = 1.6  # Step 11 contrast strength (0~2.5)
EDGE_CONTRAST_BLUR = 3  # Step 11 contrast blur kernel (>=3 and odd)
EDGE_CONTRAST_BAND = 1  # Step 11 contrast band (>=0)

# Stage2 params (ordered to match stage2_map_and_label flow)
MIN_COLOR_PIXELS = 2  # Step 2 merge rare colors threshold (suggest 1~6)
PIXEL_DENOISE_MODE = "off"  # Step 3 pixel denoise: "on"/"off"
REGION_DENOISE_MODE = "on"  # Step 3 region denoise: "on"/"off"
MIN_REGION_PIXELS = 2  # Step 3 min region area (suggest 1~12)
EDGE_MODE = "off"  # Step 4 draw edges: "on"/"off"
EDGE_ADAPTIVE_MODE = "off"  # Step 4 adaptive edge threshold: "on"/"off"
EDGE_ADAPTIVE_PERCENTILE = 85  # Step 4 adaptive percentile (0~100)
EDGE_STRENGTH_THRESH = 60  # Step 4 fixed strength threshold (suggest 0~120)
EDGE_ERODE_KERNEL = 1  # Step 4 edge erode kernel (suggest 1~3)
EDGE_COLOR = np.array(MARD_221["H7"][::-1], dtype=np.uint8)  # Step 4 edge color (BGR), code "H7"

# Plan params (ordered to match render_plan_image flow)
PLAN_CELL_SIZE = 24  # Step 1 cell size (suggest 16~32)
PLAN_REPORT_MODE = "on"  # Step 2 report mode: "on"/"off"

if __name__ == "__main__":
    SRC_DIR = "src"  # input directory
    TARGET_DIR = "target"  # output directory
    input_name = "2_2-removebg.png"  # input image file name (under src/)
    input_path = os.path.join(SRC_DIR, input_name)

    base_name = os.path.splitext(input_name)[0]
    stage1_path = os.path.join(TARGET_DIR, f"{base_name}_downsample.png")
    beads_path = os.path.join(TARGET_DIR, f"{base_name}_beads.png")
    plan_path = os.path.join(TARGET_DIR, f"{base_name}_plan.png")

    os.makedirs(TARGET_DIR, exist_ok=True)


    pixel_img, edges_small, edge_strength_small = stage1_pixelize(
        input_path,
        TARGET_SIZE,
        MAX_COLORS,
        SUPERPIXELS,
        canny_low=CANNY_LOW,
        canny_high=CANNY_HIGH,
        bilateral_d=BILATERAL_D,
        bilateral_sigma_color=BILATERAL_SIGMA_COLOR,
        bilateral_sigma_space=BILATERAL_SIGMA_SPACE,
        pre_enhance_mode=PRE_ENHANCE_MODE,
        clahe_clip_limit=CLAHE_CLIP_LIMIT,
        clahe_tile_grid_size=CLAHE_TILE_GRID_SIZE,
        unsharp_amount=UNSHARP_AMOUNT,
        unsharp_radius=UNSHARP_RADIUS,
        unsharp_threshold=UNSHARP_THRESHOLD,
        color_mode=COLOR_MODE,
        edge_contrast_strength=EDGE_CONTRAST_STRENGTH,
        edge_contrast_blur=EDGE_CONTRAST_BLUR,
        edge_contrast_band=EDGE_CONTRAST_BAND,
        edge_detect_mode=EDGE_DETECT_MODE,
        edge_resize_mode=EDGE_RESIZE_MODE,
        edge_strength_small_thresh=EDGE_STRENGTH_SMALL_THRESH,
        edge_blur_ksize=EDGE_BLUR_KSIZE,
        edge_blur_sigma=EDGE_BLUR_SIGMA,
        edge_dilate_kernel=EDGE_DILATE_KERNEL,
        edge_close_kernel=EDGE_CLOSE_KERNEL,
        edge_min_area=EDGE_MIN_AREA,
        grid_cleanup_mode=GRID_CLEANUP_MODE,
        grid_cleanup_ksize=GRID_CLEANUP_KSIZE,
        grid_cleanup_iters=GRID_CLEANUP_ITERS,
        grid_cleanup_majority=GRID_CLEANUP_MAJORITY,
        grid_cleanup_edge_band=GRID_CLEANUP_EDGE_BAND,
        direct_palette_mode=DIRECT_PALETTE_MODE,
        resize_mode=RESIZE_MODE,
        bg_color=BG_COLOR,
    )
    
    cv2.imwrite(stage1_path, pixel_img)

    # mapped, idx_map, code_grid, color_counts = stage2_map_and_label(
    #     pixel_img,
    #     edges_small,
    #     MIN_COLOR_PIXELS,
    #     EDGE_COLOR,
    #     edge_strength_small=edge_strength_small,
    #     edge_strength_thresh=EDGE_STRENGTH_THRESH,
    #     edge_erode_kernel=EDGE_ERODE_KERNEL,
    #     edge_mode=EDGE_MODE,
    #     edge_adaptive_mode=EDGE_ADAPTIVE_MODE,
    #     edge_adaptive_percentile=EDGE_ADAPTIVE_PERCENTILE,
    #     pixel_denoise_mode=PIXEL_DENOISE_MODE,
    #     region_denoise_mode=REGION_DENOISE_MODE,
    #     min_region_pixels=MIN_REGION_PIXELS,
    # )
    # cv2.imwrite(beads_path, mapped)

    # report = color_counts if str(PLAN_REPORT_MODE).lower() != "off" else None
    # plan_img = render_plan_image(mapped, code_grid, PLAN_CELL_SIZE, color_counts=report)
    # cv2.imwrite(plan_path, plan_img)


    print(f"✅ 已生成 {stage1_path}")
    # print(f"✅ 已生成 {beads_path}")
    # print(f"✅ 已生成 {plan_path}")
