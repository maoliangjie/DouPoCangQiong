import cv2
import numpy as np
from collections import Counter
from sklearn.cluster import KMeans
from mard_221_palette import MARD_221

def render_plan_image(mapped_bgr, code_grid, cell_size, color_counts=None):
    h, w, _ = mapped_bgr.shape
    H, W = h * cell_size, w * cell_size
    canvas = np.zeros((H, W, 3), dtype=np.uint8)

    for y in range(h):
        for x in range(w):
            color = tuple(int(v) for v in mapped_bgr[y, x])
            x0, y0 = x * cell_size, y * cell_size
            x1, y1 = x0 + cell_size - 1, y0 + cell_size - 1
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, -1)

            brightness = sum(color) // 3
            text_color = (0, 0, 0) if brightness >= 140 else (255, 255, 255)
            
            code = str(code_grid[y][x])
            font_scale = 0.35 if cell_size >= 18 else 0.3
            (tw, th), _ = cv2.getTextSize(code, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            tx = x0 + (cell_size - tw) // 2
            ty = y0 + (cell_size + th) // 2
            cv2.putText(canvas, code, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 1, cv2.LINE_AA)
            cv2.rectangle(canvas, (x0, y0), (x1, y1), (80, 80, 80), 1)

    if not color_counts: return canvas

    # 底部统计
    report_cols = 6
    padding, swatch = 8, 14
    row_h = 22
    rows = (len(color_counts) + report_cols - 1) // report_cols
    report_h = padding * 2 + rows * row_h
    out = np.full((H + report_h, W, 3), (255, 255, 255), dtype=np.uint8)
    out[:H, :W] = canvas
    
    col_w = W // report_cols
    for i, (code, count) in enumerate(color_counts):
        r, c = i // report_cols, i % report_cols
        px, py = padding + c * col_w, H + padding + r * row_h + 16
        
        rgb = MARD_221.get(code, (200, 200, 200))
        bgr_swatch = tuple(int(v) for v in rgb[::-1])
        cv2.rectangle(out, (px, py-10), (px+swatch-1, py+swatch-10-1), bgr_swatch, -1)
        cv2.rectangle(out, (px, py-10), (px+swatch-1, py+swatch-10-1), (0,0,0), 1)
        cv2.putText(out, f"{code}: {count}", (px+swatch+6, py), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 1, cv2.LINE_AA)
        
    return out

def select_palette_by_clustering(img_bgr, full_palette_rgb, max_colors=16):
    """
    【核心修复】使用 KMeans 聚类来决定哪 16 种颜色入选。
    
    为什么这样做？
    1. 原图渐变区域的像素会有微小差异(比如深绿, 次深绿, 中深绿)。
    2. 如果直接统计，这三种绿票数分散，可能都选不上。
    3. 用 KMeans 先把它们归为一个"深绿类"。
    4. 这个"深绿类"的权重就很大，一定能入选。
    """
    h, w, _ = img_bgr.shape
    pixels = img_bgr.reshape(-1, 3).astype(np.float32)
    
    # 1. 在 Lab 空间进行聚类 (符合人眼感知)
    pixels_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    
    # 设置聚类数比目标颜色稍多一点，以便更好地捕捉细节
    n_clusters = min(max_colors + 4, 30) 
    
    # 运行 KMeans
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10, max_iter=300)
    labels = kmeans.fit_predict(pixels_lab)
    centers_lab = kmeans.cluster_centers_ # (N, 3) Lab
    
    # 2. 找出每个聚类中心对应的"最佳珠子色"
    palette_bgr = full_palette_rgb[:, ::-1].reshape(-1, 1, 3).astype(np.uint8)
    palette_lab = cv2.cvtColor(palette_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    
    cluster_to_bead_index = []
    
    # 权重：强调亮度 L，防止灰色匹配到彩色
    l_weight = 1.2 
    
    for c_lab in centers_lab:
        # 计算聚类中心到所有珠子的距离
        diff = palette_lab - c_lab
        # 手动计算加权距离
        # diff[:, 0] 是 L 差, diff[:, 1] 是 a 差, diff[:, 2] 是 b 差
        dist = np.sqrt( (diff[:, 0]**2 * l_weight) + (diff[:, 1]**2) + (diff[:, 2]**2) )
        nearest_idx = np.argmin(dist)
        cluster_to_bead_index.append(nearest_idx)
        
    # 3. 按权重选出最重要的 max_colors 种珠子
    # 统计每个聚类包含的像素数
    label_counts = Counter(labels)
    
    # 统计每个珠子对应的总像素数 (合并映射到同一个珠子的聚类)
    bead_total_counts = Counter()
    for label_idx, bead_idx in enumerate(cluster_to_bead_index):
        bead_total_counts[bead_idx] += label_counts[label_idx]
        
    # 选出像素数最多的前 N 种珠子
    most_common = bead_total_counts.most_common(max_colors)
    selected_indices = [idx for idx, cnt in most_common]
    
    return selected_indices

def map_to_palette_subset(img_bgr, palette_rgb, allowed_indices):
    """将图像映射到指定的珠子色子集"""
    h, w, _ = img_bgr.shape
    
    # 准备子调色板
    subset_rgb = palette_rgb[allowed_indices]
    subset_bgr = subset_rgb[:, ::-1].reshape(-1, 1, 3).astype(np.uint8)
    subset_lab = cv2.cvtColor(subset_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    
    # 原图 Lab
    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    
    # 加权距离映射
    l_weight = 1.2
    diff = img_lab[:, None, :] - subset_lab[None, :, :]
    # 手动应用权重: diff[:, :, 0] 是 L
    weighted_sq_dist = (diff[:, :, 0]**2 * l_weight) + diff[:, :, 1]**2 + diff[:, :, 2]**2
    local_indices = np.argmin(weighted_sq_dist, axis=1)
    
    # 重建图像
    mapped_bgr = subset_bgr.reshape(-1, 3)[local_indices].reshape(h, w, 3)
    return mapped_bgr

def stage2_map_and_label_improved(
    pixel_img_bgr,
    edges_small,
    edge_color,
    full_palette_rgb,
    codes,
    max_colors=16,
    edge_strength_small=None,
    edge_strength_thresh=100, 
    edge_mode="on",
    denoise_strength=1,
):
    """
    Stage 2 终极修正版
    """
    
    # ---------------------------------------------------------
    # 1. 颜色选择 (聚类 -> 选中 -> 映射)
    # ---------------------------------------------------------
    best_indices = select_palette_by_clustering(pixel_img_bgr, full_palette_rgb, max_colors)
    mapped = map_to_palette_subset(pixel_img_bgr, full_palette_rgb, best_indices)
    
    # ---------------------------------------------------------
    # 2. 强力去噪 (修复杂色像素)
    # ---------------------------------------------------------
    # 使用中值滤波去除孤立的杂色像素，这对于保持色块纯净至关重要
    if denoise_strength > 0:
        # ksize=3 是最温和的去噪，ksize=5 会稍微模糊但去噪更强
        mapped = cv2.medianBlur(mapped, 3) 
        
    # ---------------------------------------------------------
    # 3. 边缘处理
    # ---------------------------------------------------------
    final_edge_mask = np.zeros((mapped.shape[0], mapped.shape[1]), dtype=bool)
    
    if str(edge_mode).lower() != "off":
        base_mask = edges_small > 0
        
        if edge_strength_small is not None:
            strength_mask = edge_strength_small >= int(edge_strength_thresh)
            final_edge_mask = base_mask & strength_mask
        else:
            final_edge_mask = base_mask
            
        # 细化边缘
        kernel_thin = np.ones((2, 2), np.uint8)
        final_edge_mask = cv2.erode(final_edge_mask.astype(np.uint8), kernel_thin, iterations=1) > 0

        mapped[final_edge_mask] = edge_color

    # ---------------------------------------------------------
    # 4. 生成色号网格
    # ---------------------------------------------------------
    palette_bgr = full_palette_rgb[:, ::-1]
    color_to_code = {tuple(int(v) for v in palette_bgr[i]): codes[i] for i in range(len(codes))}
    
    h, w, _ = mapped.shape
    code_grid = []
    final_counts = Counter()
    
    for y in range(h):
        row = []
        for x in range(w):
            c = tuple(int(v) for v in mapped[y, x])
            code = color_to_code.get(c, "??")
            row.append(code)
            final_counts[code] += 1
        code_grid.append(row)
        
    color_counts = final_counts.most_common()
    
    return mapped, code_grid, color_counts