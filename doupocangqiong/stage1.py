import cv2
import numpy as np
from skimage.segmentation import slic
from sklearn.cluster import KMeans


def quantize_colors_bgr(img, k):
    """
    将图像颜色数量量化到 k 种 (在 Lab 空间做 KMeans, 更贴近人眼感知).

    参数:
        img: BGR 格式图像 (np.uint8, H x W x 3).
        k: 目标颜色数 (int).

    返回:
        量化后的 BGR 图像 (np.uint8, H x W x 3).
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    pixels = lab.reshape(-1, 3)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(pixels)
    centers = kmeans.cluster_centers_

    quantized = centers[labels].reshape(lab.shape).astype(np.uint8)
    return cv2.cvtColor(quantized, cv2.COLOR_LAB2BGR)


def enhance_edge_contrast(img, edges, strength=1.0, blur_ksize=3, band=0):
    """
    在轮廓区域增强局部对比度, 让边缘色差更明显.

    参数:
        img: BGR 图像 (np.uint8, H x W x 3).
        edges: 轮廓掩码 (np.uint8, H x W, 非 0 表示轮廓).
        strength: 锐化强度 (0~2 左右).
        blur_ksize: 高斯模糊核尺寸 (>=3 且为奇数).
        band: 额外扩展的边缘带宽 (像素, >=0).

    返回:
        增强后的 BGR 图像 (np.uint8, H x W x 3).
    """
    k = int(blur_ksize)
    if k < 3:
        k = 3
    if k % 2 == 0:
        k += 1

    blurred = cv2.GaussianBlur(img, (k, k), 0)
    sharpened = cv2.addWeighted(img, 1.0 + float(strength), blurred, -float(strength), 0)

    mask = edges > 0
    if int(band) > 0:
        ks = int(band) * 2 + 1
        kernel = np.ones((ks, ks), np.uint8)
        mask = cv2.dilate(mask.astype(np.uint8) * 255, kernel, iterations=1) > 0

    out = img.copy()
    out[mask] = sharpened[mask]
    return out


def clean_edges(edges, close_kernel=3, min_area=0):
    """
    清理边缘掩码: 闭运算连通细碎边缘, 并可选去除过小连通域.

    参数:
        edges: 轮廓掩码 (np.uint8, H x W, 非 0 表示轮廓).
        close_kernel: 闭运算核大小 (>=1).
        min_area: 最小保留连通域面积 (<=0 表示不做过滤).

    返回:
        清理后的边缘掩码 (np.uint8, H x W).
    """
    k = int(close_kernel)
    if k < 1:
        k = 1
    kernel = np.ones((k, k), np.uint8)
    cleaned = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    if int(min_area) <= 0:
        return cleaned

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats((cleaned > 0).astype(np.uint8))
    keep = np.zeros_like(cleaned)
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= int(min_area):
            keep[labels == i] = 255
    return keep


def apply_alpha_background(img, bg_color=(255, 255, 255)):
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
            return img[:, x0 : x0 + new_w]
        new_h = int(w / target_ratio)
        y0 = (h - new_h) // 2
        return img[y0 : y0 + new_h, :]

    if str(mode).lower() == "pad":
        pad_color = tuple(int(v) for v in pad_color)
        if img_ratio > target_ratio:
            new_h = int(w / target_ratio)
            pad = new_h - h
            top = pad // 2
            bottom = pad - top
            canvas = np.full((new_h, w, 3), pad_color, dtype=np.uint8)
            canvas[top : top + h, :] = img
            return canvas
        new_w = int(h * target_ratio)
        pad = new_w - w
        left = pad // 2
        right = pad - left
        canvas = np.full((h, new_w, 3), pad_color, dtype=np.uint8)
        canvas[:, left : left + w] = img
        return canvas

    return img


def clahe_bgr(img, clip_limit=2.0, tile_grid_size=8):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    t = int(tile_grid_size)
    if t < 1:
        t = 1
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(t, t))
    l2 = clahe.apply(l)
    out = cv2.merge([l2, a, b])
    return cv2.cvtColor(out, cv2.COLOR_LAB2BGR)


def unsharp_mask_bgr(img, amount=1.0, radius=1, threshold=0):
    r = int(radius)
    if r < 1:
        r = 1
    k = r * 2 + 1
    blurred = cv2.GaussianBlur(img, (k, k), 0)

    img_i16 = img.astype(np.int16)
    blur_i16 = blurred.astype(np.int16)
    diff = img_i16 - blur_i16

    sharp = img_i16 + (diff.astype(np.float32) * float(amount)).astype(np.int16)
    sharp = np.clip(sharp, 0, 255).astype(np.uint8)

    th = int(threshold)
    if th <= 0:
        return sharp

    mask = (np.abs(diff) > th).any(axis=2)
    out = img.copy()
    out[mask] = sharp[mask]
    return out


def grid_majority_cleanup_bgr(
    img_bgr,
    protect_mask=None,
    ksize=3,
    iterations=1,
    majority=5,
    unique_max=512,
):
    h, w, _ = img_bgr.shape
    k = int(ksize)
    if k < 3:
        k = 3
    if k % 2 == 0:
        k += 1
    r = k // 2

    iters = int(iterations)
    if iters < 1:
        return img_bgr

    flat = img_bgr.reshape(-1, 3)
    colors, inv = np.unique(flat, axis=0, return_inverse=True)
    if colors.shape[0] > int(unique_max):
        return img_bgr

    idx = inv.reshape(h, w).astype(np.int32)
    if protect_mask is None:
        protect = np.zeros((h, w), dtype=bool)
    else:
        protect = protect_mask.astype(bool)

    maj = int(majority)
    if maj < 1:
        maj = 1

    for _ in range(iters):
        new_idx = idx.copy()
        for y in range(h):
            y0 = max(0, y - r)
            y1 = min(h - 1, y + r)
            for x in range(w):
                if protect[y, x]:
                    continue
                x0 = max(0, x - r)
                x1 = min(w - 1, x + r)
                window = idx[y0 : y1 + 1, x0 : x1 + 1].ravel()
                counts = np.bincount(window, minlength=colors.shape[0])
                m = int(np.argmax(counts))
                if m != int(idx[y, x]) and int(counts[m]) >= maj:
                    new_idx[y, x] = m
        idx = new_idx

    out = colors[idx].reshape(h, w, 3).astype(np.uint8)
    return out


def stage1_pixelize(
    path,
    target_size,
    max_colors,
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
    grid_cleanup_mode="off",
    grid_cleanup_ksize=3,
    grid_cleanup_iters=1,
    grid_cleanup_majority=5,
    grid_cleanup_edge_band=1,
    color_mode="smooth",
    edge_contrast_strength=1.0,
    edge_contrast_blur=3,
    edge_contrast_band=1,
    direct_palette_mode="off",
    resize_mode="stretch",
    bg_color=(255, 255, 255),
):
    """
    阶段一: 下采样 + 颜色数量控制 + 像素化, 并同时输出轮廓线掩码.

    处理流程 (从输入图到像素图):
    1) 读取原图 (BGR/带透明通道).
    2) 透明合成 + 尺寸策略 (stretch/crop/pad), 得到 "对齐后的大图".
    3) 可选: 在大图上做预增强 (CLAHE/Unsharp), 让 48x48 下采样后仍保有结构差异.
    4) 在大图分辨率上提取边缘强度 (Sobel) 与可选边缘二值 (Canny).
    5) 可选: 双边滤波保边去噪 (让后续超像素更稳定).
    6) SLIC 超像素区域均值化 (让颜色在局部更一致, 减少碎块).
    7) resize 到 target_size (INTER_AREA), 得到最终像素尺寸.
    8) 将边缘强度 resize 到 target_size, 并据此生成/缩放边缘掩码, 再做形态学清理.
    9) 可选: KMeans 限制颜色数 (max_colors).
    10) 可选: 网格级多数投票清理 (专为 48x48 抑制小色块; 可保护边缘带).
    11) 可选: 边缘邻域对比增强 (contrast 模式, 让边界更 "读得出来").

    参数:
        path: 输入图片路径.
        target_size: 输出像素尺寸 (w, h).
        max_colors: 颜色上限 (None 或 <=0 表示不做量化).
        superpixels: SLIC 超像素数量 (越大越保细节, 越小越平滑).
        canny_low/canny_high: Canny 阈值.
        bilateral_*: 双边滤波参数.
        pre_enhance_mode: 预增强模式 ("off"/"clahe"/"unsharp"/"both").
        clahe_clip_limit/clahe_tile_grid_size: CLAHE 参数.
        unsharp_amount/unsharp_radius/unsharp_threshold: Unsharp 参数.
        edge_detect_mode: 是否启用边缘检测 ("on" / "off").
        edge_resize_mode: 边缘缩放策略 ("nearest" 使用 Canny 缩放 / "strength" 使用强度阈值生成).
        edge_strength_small_thresh: strength 模式下, 生成边缘的阈值 (0~255).
        edge_blur_ksize: Canny 前的高斯模糊核大小 (>=3 且为奇数).
        edge_blur_sigma: Canny 前高斯模糊 sigma (0 表示自动).
        edge_dilate_kernel: 轮廓线膨胀核大小 (>=1).
        edge_close_kernel: 轮廓闭运算核大小 (>=1).
        edge_min_area: 过滤过小轮廓连通域面积 (<=0 不过滤).
        grid_cleanup_mode: 网格级清理开关 ("on"/"off").
        grid_cleanup_ksize/iters/majority: 多数投票窗口/迭代/阈值.
        grid_cleanup_edge_band: 保护边缘带宽 (像素).
        color_mode: 颜色风格 ("smooth" 更平滑 / "contrast" 强化边缘色差).
        edge_contrast_strength: 边缘对比度增强强度.
        edge_contrast_blur: 边缘增强用高斯模糊核大小 (>=3 且为奇数).
        edge_contrast_band: 边缘对比度增强的扩展带宽 (像素).
        direct_palette_mode: 是否直接约束到调色板 ("on" 时跳过 KMeans 量化).
        resize_mode: 尺寸控制 ("stretch" 拉伸 / "crop" 居中裁剪 / "pad" 居中填充).
        bg_color: 透明背景或填充背景色 (BGR).

    返回:
        pixel_img: 像素化后的 BGR 图 (np.uint8, h x w x 3).
        edges_small: 对齐到 pixel_img 尺寸的轮廓掩码 (np.uint8, h x w, 非 0 表示轮廓).
        edge_strength_small: 对齐到 pixel_img 尺寸的边缘强度图 (np.uint8, h x w, 0~255).
    """
    # 1) 读取输入
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"无法读取图片 '{path}', 请检查路径是否正确, 文件是否存在.")

    # 2) 透明合成 + 尺寸策略 (先把 "输入大图" 固定下来, 后续所有处理都以此为基准)
    img = apply_alpha_background(img, bg_color=bg_color)
    img = adjust_aspect(img, target_size, mode=resize_mode, pad_color=bg_color)

    # 3) 可选: 预增强 (只影响 stage1 downsample 的结构清晰度)
    pem = str(pre_enhance_mode).lower()
    if pem in ("clahe", "on"):
        img = clahe_bgr(img, clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid_size)
    elif pem == "unsharp":
        img = unsharp_mask_bgr(
            img,
            amount=unsharp_amount,
            radius=unsharp_radius,
            threshold=unsharp_threshold,
        )
    elif pem == "both":
        img = clahe_bgr(img, clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid_size)
        img = unsharp_mask_bgr(
            img,
            amount=unsharp_amount,
            radius=unsharp_radius,
            threshold=unsharp_threshold,
        )

    # 4) 边缘强度 + 可选 Canny
    gray_raw = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if str(edge_detect_mode).lower() != "off":
        k = int(edge_blur_ksize)
        if k < 3:
            k = 3
        if k % 2 == 0:
            k += 1

        gray_for_edges = gray_raw
        if k >= 3:
            gray_for_edges = cv2.GaussianBlur(gray_raw, (k, k), float(edge_blur_sigma))

        sobel_x = cv2.Sobel(gray_for_edges, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray_for_edges, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.magnitude(sobel_x, sobel_y)
        edge_strength = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        erm = str(edge_resize_mode).lower()
        if erm == "nearest":
            edges = cv2.Canny(gray_for_edges, int(canny_low), int(canny_high))
        else:
            edges = np.zeros(gray_raw.shape, dtype=np.uint8)
    else:
        edges = np.zeros(gray_raw.shape, dtype=np.uint8)
        edge_strength = np.zeros(gray_raw.shape, dtype=np.uint8)

    # 5) 可选: 双边滤波保边去噪 (bilateral_d<=0 可视为关闭)
    if int(bilateral_d) > 0 and (int(bilateral_sigma_color) > 0 or int(bilateral_sigma_space) > 0):
        img = cv2.bilateralFilter(
            img, int(bilateral_d), int(bilateral_sigma_color), int(bilateral_sigma_space)
        )

    # 6) SLIC 超像素均值化 (主要用来减少碎色块)
    segments = slic(img, n_segments=int(superpixels), compactness=20, start_label=0)
    sp_img = img.copy()
    for seg_id in np.unique(segments):
        mask = segments == seg_id
        mean_color = img[mask].mean(axis=0)
        sp_img[mask] = mean_color

    # 7) 缩放到目标像素尺寸 (像素画最终网格)
    pixel_img = cv2.resize(sp_img, target_size, interpolation=cv2.INTER_AREA)

    # 8) 缩放边缘强度与边缘掩码, 并做形态学清理
    edge_strength_small = cv2.resize(edge_strength, target_size, interpolation=cv2.INTER_AREA)
    if str(edge_detect_mode).lower() != "off":
        erm = str(edge_resize_mode).lower()
        if erm == "strength":
            thresh = int(edge_strength_small_thresh)
            edges_small = (edge_strength_small >= thresh).astype(np.uint8) * 255
        else:
            edges_small = cv2.resize(edges, target_size, interpolation=cv2.INTER_NEAREST)

        k_dilate = int(edge_dilate_kernel)
        if k_dilate > 1:
            kernel = np.ones((k_dilate, k_dilate), np.uint8)
            edges_small = cv2.dilate(edges_small, kernel, iterations=1)
        edges_small = clean_edges(edges_small, edge_close_kernel, edge_min_area)
    else:
        edges_small = np.zeros(edge_strength_small.shape, dtype=np.uint8)

    # 9) 颜色数量控制 (KMeans 量化)
    if str(direct_palette_mode).lower() != "on" and max_colors is not None and int(max_colors) > 0:
        pixel_img = quantize_colors_bgr(pixel_img, int(max_colors))

    # 10) 网格级清理 (针对 48x48 抑制碎块; 默认保护边缘附近)
    if str(grid_cleanup_mode).lower() == "on":
        protect = edges_small > 0
        band = int(grid_cleanup_edge_band)
        if band > 0:
            ks = band * 2 + 1
            kernel = np.ones((ks, ks), np.uint8)
            protect = cv2.dilate(protect.astype(np.uint8) * 255, kernel, iterations=1) > 0
        pixel_img = grid_majority_cleanup_bgr(
            pixel_img,
            protect_mask=protect,
            ksize=grid_cleanup_ksize,
            iterations=grid_cleanup_iters,
            majority=grid_cleanup_majority,
        )

    # 11) 可选: 在边缘附近增强色差 (contrast 模式)
    if str(color_mode).lower() == "contrast":
        pixel_img = enhance_edge_contrast(
            pixel_img,
            edges_small,
            strength=edge_contrast_strength,
            blur_ksize=edge_contrast_blur,
            band=edge_contrast_band,
        )

    return pixel_img, edges_small, edge_strength_small
