import cv2
import numpy as np
from skimage.segmentation import slic
from sklearn.cluster import KMeans
from collections import Counter

def apply_alpha_background(img, bg_color=(255, 255, 255)):
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] != 4:
        return img
    bgr = img[:, :, :3].astype(np.float32)
    alpha = img[:, :, 3:4].astype(np.float32) / 255.0
    bg = np.array(bg_color, dtype=np.float32).reshape(1, 1, 3)
    out = bgr * alpha + bg * (1.0 - alpha)
    return np.clip(out, 0, 255).astype(np.uint8)

def adjust_aspect(img, target_size, mode="stretch", pad_color=(255, 255, 255)):
    if str(mode).lower() == "stretch":
        return img
    h, w = img.shape[:2]
    target_w, target_h = target_size
    target_ratio = target_w / target_h
    img_ratio = w / h
    if str(mode).lower() == "crop":
        if img_ratio > target_ratio:
            new_w = int(h * target_ratio)
            x0 = (w - new_w) // 2
            return img[:, x0:x0+new_w]
        new_h = int(w / target_ratio)
        y0 = (h - new_h) // 2
        return img[y0:y0+new_h, :]
    if str(mode).lower() == "pad":
        pad_color = tuple(int(v) for v in pad_color)
        if img_ratio > target_ratio:
            new_h = int(w / target_ratio)
            pad = new_h - h
            top, bottom = pad // 2, pad - top
            canvas = np.full((new_h, w, 3), pad_color, dtype=np.uint8)
            canvas[top:top+h, :] = img
            return canvas
        new_w = int(h * target_ratio)
        pad = new_w - w
        left, right = pad // 2, pad - left
        canvas = np.full((h, new_w, 3), pad_color, dtype=np.uint8)
        canvas[:, left:left+w] = img
        return canvas
    return img

def clahe_bgr(img, clip_limit=2.0, tile_grid_size=8):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(max(1, int(tile_grid_size)), max(1, int(tile_grid_size))))
    l2 = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)

def unsharp_mask_bgr(img, amount=1.0, radius=1, threshold=0):
    r = max(1, int(radius))
    k = r * 2 + 1
    blurred = cv2.GaussianBlur(img, (k, k), 0)
    diff = img.astype(np.int16) - blurred.astype(np.int16)
    sharp = img.astype(np.int16) + (diff * float(amount)).astype(np.int16)
    sharp = np.clip(sharp, 0, 255).astype(np.uint8)
    if int(threshold) > 0:
        mask = (np.abs(diff) > int(threshold)).any(axis=2)
        out = img.copy()
        out[mask] = sharp[mask]
        return out
    return sharp

def enhance_for_pixel_art(img, strength=1.0):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * (1.0 + 0.2 * strength), 0, 255)
    v = hsv[:, :, 2]
    v_mean = v.mean()
    hsv[:, :, 2] = np.clip(v_mean + (v - v_mean) * (1.0 + 0.15 * strength), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

def improve_contrast_lab(img, l_offset=10, l_scale=1.1):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[:, :, 0] = np.clip((lab[:, :, 0] - 50) * l_scale + 50 + l_offset, 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

def clean_edges(edges, close_kernel=3, min_area=0):
    k = max(1, int(close_kernel))
    kernel = np.ones((k, k), np.uint8)
    cleaned = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
    if int(min_area) > 0:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((cleaned > 0).astype(np.uint8))
        keep = np.zeros_like(cleaned)
        for i in range(1, num_labels):
            if stats[i, cv2.CC_STAT_AREA] >= int(min_area):
                keep[labels == i] = 255
        return keep
    return cleaned

def stage1_pixelize_improved(
    path,
    target_size,
    superpixels,
    canny_low=50,
    canny_high=130,
    bilateral_d=5,
    bilateral_sigma_color=40,
    bilateral_sigma_space=40,
    pre_enhance_mode="off",
    clahe_clip_limit=2.0,
    clahe_tile_grid_size=8,
    unsharp_amount=1.2,
    unsharp_radius=1,
    unsharp_threshold=2,
    edge_detect_mode="on",
    edge_resize_mode="nearest",
    edge_strength_small_thresh=55,
    edge_blur_ksize=3,
    edge_blur_sigma=0,
    edge_dilate_kernel=2,
    edge_close_kernel=3,
    edge_min_area=0,
    resize_mode="stretch",
    bg_color=(255, 255, 255),
    brightness_boost=10,
):
    """
    Stage 1: 专注于高质量下采样和边缘提取
    不再进行颜色量化，保留原图色彩信息供 Stage 2 处理
    """
    # 1. 读取
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot read {path}")

    # 2. 预处理
    img = apply_alpha_background(img, bg_color=bg_color)
    img = adjust_aspect(img, target_size, mode=resize_mode, pad_color=bg_color)
    
    # 3. 增强
    img = enhance_for_pixel_art(img, strength=1.0)
    img = improve_contrast_lab(img, l_offset=brightness_boost, l_scale=1.05)

    pem = str(pre_enhance_mode).lower()
    if pem in ("clahe", "on"):
        img = clahe_bgr(img, clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid_size)
    elif pem == "unsharp":
        img = unsharp_mask_bgr(img, amount=unsharp_amount, radius=unsharp_radius, threshold=unsharp_threshold)
    elif pem == "both":
        img = clahe_bgr(img, clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid_size)
        img = unsharp_mask_bgr(img, amount=unsharp_amount, radius=unsharp_radius, threshold=unsharp_threshold)

    # 4. 边缘检测 (在大图上做)
    gray_raw = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edge_strength = np.zeros(gray_raw.shape, dtype=np.uint8)
    edges = np.zeros(gray_raw.shape, dtype=np.uint8)
    
    if str(edge_detect_mode).lower() != "off":
        k = max(3, int(edge_blur_ksize))
        if k % 2 == 0: k += 1
        gray_blur = cv2.GaussianBlur(gray_raw, (k, k), float(edge_blur_sigma))
        
        sobel_x = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(sobel_x, sobel_y)
        edge_strength = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        
        if str(edge_resize_mode).lower() == "nearest":
            edges = cv2.Canny(gray_blur, int(canny_low), int(canny_high))

    # 5. 双边滤波
    if int(bilateral_d) > 0:
        img = cv2.bilateralFilter(img, int(bilateral_d), int(bilateral_sigma_color), int(bilateral_sigma_space))

    # 6. SLIC 超像素 (平滑色块)
    segments = slic(img, n_segments=int(superpixels), compactness=15, start_label=0, sigma=1.0)
    sp_img = img.copy()
    for seg_id in np.unique(segments):
        mask = segments == seg_id
        sp_img[mask] = img[mask].mean(axis=0)

    # 7. 下采样 (使用 INTER_AREA 抗锯齿)
    pixel_img = cv2.resize(sp_img, target_size, interpolation=cv2.INTER_AREA)

    # 8. 处理边缘
    edge_strength_small = cv2.resize(edge_strength, target_size, interpolation=cv2.INTER_AREA)
    
    if str(edge_detect_mode).lower() != "off":
        erm = str(edge_resize_mode).lower()
        if erm == "strength":
            edges_small = (edge_strength_small >= int(edge_strength_small_thresh)).astype(np.uint8) * 255
        else:
            edges_small = cv2.resize(edges, target_size, interpolation=cv2.INTER_NEAREST)

        if int(edge_dilate_kernel) > 1:
            kernel = np.ones((int(edge_dilate_kernel), int(edge_dilate_kernel)), np.uint8)
            edges_small = cv2.dilate(edges_small, kernel, iterations=1)
        edges_small = clean_edges(edges_small, edge_close_kernel, edge_min_area)
    else:
        edges_small = np.zeros(edge_strength_small.shape, dtype=np.uint8)

    return pixel_img, edges_small, edge_strength_small