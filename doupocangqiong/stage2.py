import cv2
import numpy as np
from collections import Counter
from mard_221_palette import MARD_221


def map_to_mard_palette_with_indices(img_bgr, palette_rgb):
    """
    将图像像素映射到给定调色板中“最近”的颜色，并输出索引图。

    - 距离度量在 Lab 空间里计算（更符合视觉感知）。
    - palette_rgb 使用 RGB 顺序传入；函数内部会转换为 BGR/Lab。

    参数:
        img_bgr: 输入图像（BGR，np.uint8，H×W×3）。
        palette_rgb: 调色板颜色（RGB，np.uint8，N×3）。

    返回:
        mapped: 映射后的图像（BGR，np.uint8，H×W×3）。
        idx_map: 每个像素对应的调色板索引（np.int32，H×W）。
    """
    h, w, _ = img_bgr.shape

    img_lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    pixels = img_lab.reshape(-1, 3).astype(np.int16)

    palette_rgb = palette_rgb.astype(np.uint8)
    palette_bgr = palette_rgb[:, ::-1].reshape(-1, 1, 3)
    palette_lab = cv2.cvtColor(palette_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.int16)

    diff = pixels[:, None, :].astype(np.int32) - palette_lab[None, :, :].astype(np.int32)
    dist = np.sum(diff * diff, axis=2, dtype=np.int32)
    nearest_idx = np.argmin(dist, axis=1).astype(np.int32)

    palette_bgr_flat = palette_bgr.reshape(-1, 3)
    mapped = palette_bgr_flat[nearest_idx].astype(np.uint8).reshape(h, w, 3)
    idx_map = nearest_idx.reshape(h, w)
    return mapped, idx_map


def merge_rare_colors(img, min_pixels):
    """
    合并稀有颜色：将像素数少于 min_pixels 的颜色替换为最近的“常见颜色”。

    目的:
        避免输出中出现极少量的杂色点，降低拼豆颜色种类的噪声。

    参数:
        img: 输入图像（BGR，np.uint8，H×W×3）。
        min_pixels: 颜色出现的最小像素数阈值。

    返回:
        合并后的图像（BGR，np.uint8，H×W×3）。
    """
    pixels = img.reshape(-1, 3).astype(np.int16)
    colors, counts = np.unique(pixels, axis=0, return_counts=True)

    valid_colors = colors[counts >= min_pixels]

    def nearest_color(c):
        dists = np.linalg.norm(valid_colors - c.astype(np.int16), axis=1)
        return valid_colors[np.argmin(dists)]

    new_pixels = []
    for p in pixels:
        if any((p == valid_colors).all(1)):
            new_pixels.append(p)
        else:
            new_pixels.append(nearest_color(p))

    return np.array(new_pixels, dtype=np.int16).reshape(img.shape).astype(np.uint8)


def remove_isolated_pixels(img):
    """
    去除孤立点：若某像素颜色在 8 邻域中完全没有同色邻居，则用邻域最常见颜色替换。

    目的:
        进一步减少单点噪声，使拼豆图更“块状”。

    参数:
        img: 输入图像（BGR，np.uint8，H×W×3）。

    返回:
        处理后的图像（BGR，np.uint8，H×W×3）。
    """
    h, w, _ = img.shape
    result = img.copy()

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            center = tuple(img[y, x])
            neighbors = []

            for dy in [-1, 0, 1]:
                for dx in [-1, 0, 1]:
                    if dy == 0 and dx == 0:
                        continue
                    neighbors.append(tuple(img[y + dy, x + dx]))

            if neighbors.count(center) == 0:
                most_common = Counter(neighbors).most_common(1)[0][0]
                result[y, x] = most_common

    return result


def merge_small_regions(img, min_region_pixels):
    """
    区域级去噪：将面积小于阈值的同色连通区域合并到相邻的主颜色。

    参数:
        img: 输入图像（BGR，np.uint8，H×W×3）。
        min_region_pixels: 最小保留连通区域像素数。

    返回:
        处理后的图像（BGR，np.uint8，H×W×3）。
    """
    h, w, _ = img.shape
    result = img.copy()
    colors = np.unique(img.reshape(-1, 3), axis=0)

    for color in colors:
        mask = np.all(result == color, axis=2).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area >= int(min_region_pixels):
                continue
            region = labels == i
            dilated = cv2.dilate(region.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool)
            boundary = dilated & (~region)
            neighbor_colors = result[boundary]
            if neighbor_colors.size == 0:
                continue
            neighbor_tuples = [tuple(v) for v in neighbor_colors.reshape(-1, 3)]
            new_color = Counter(neighbor_tuples).most_common(1)[0][0]
            result[region] = new_color

    return result


def render_plan_image(mapped_bgr, code_grid, cell_size, color_counts=None):
    """
    渲染标注图（plan）：每个像素放大为一个方格，填充对应颜色并绘制色号文字。

    参数:
        mapped_bgr: 拼豆颜色图（BGR，np.uint8，h×w×3）。
        code_grid: 色号网格（h×w 的二维 list[str]）。
        cell_size: 每个方格的边长（像素）。
        color_counts: 颜色使用统计列表（list[(code, count)]）。

    返回:
        标注图（BGR，np.uint8，(h*cell_size)×(w*cell_size)×3）。
    """
    h, w, _ = mapped_bgr.shape
    H = h * cell_size
    W = w * cell_size
    canvas = np.zeros((H, W, 3), dtype=np.uint8)

    for y in range(h):
        for x in range(w):
            color = tuple(int(v) for v in mapped_bgr[y, x])
            x0 = x * cell_size
            y0 = y * cell_size
            x1 = x0 + cell_size - 1
            y1 = y0 + cell_size - 1
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, thickness=-1)

            brightness = int((int(color[0]) + int(color[1]) + int(color[2])) / 3)
            text_color = (0, 0, 0) if brightness >= 140 else (255, 255, 255)

            code = str(code_grid[y][x])
            font_scale = 0.35 if cell_size >= 18 else 0.3
            thickness = 1
            (tw, th), _ = cv2.getTextSize(code, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            tx = x0 + max(1, (cell_size - tw) // 2)
            ty = y0 + max(th + 1, (cell_size + th) // 2)
            cv2.putText(canvas, code, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, thickness, cv2.LINE_AA)

            cv2.rectangle(canvas, (x0, y0), (x1, y1), (80, 80, 80), thickness=1)

    if not color_counts:
        return canvas

    report_cols = 6
    report_row_h = 22
    padding = 8
    swatch = 14
    rows = (len(color_counts) + report_cols - 1) // report_cols
    report_h = padding * 2 + rows * report_row_h
    out = np.full((H + report_h, W, 3), (255, 255, 255), dtype=np.uint8)
    out[:H, :W] = canvas

    col_width = W // report_cols
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    thickness = 1

    for i, (code, count) in enumerate(color_counts):
        row = i // report_cols
        col = i % report_cols
        x = padding + col * col_width
        y = H + padding + row * report_row_h + 16

        label = f"{code}: {count}"
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)

        rgb = MARD_221.get(code)
        swatch_color = (200, 200, 200) if rgb is None else tuple(int(v) for v in rgb[::-1])
        swatch_y = y - th + max(0, (th - swatch) // 2)
        cv2.rectangle(out, (x, swatch_y), (x + swatch - 1, swatch_y + swatch - 1), swatch_color, thickness=-1)
        cv2.rectangle(out, (x, swatch_y), (x + swatch - 1, swatch_y + swatch - 1), (0, 0, 0), thickness=1)

        text_x = x + swatch + 6
        cv2.putText(out, label, (text_x, y), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)

    return out


def stage2_map_and_label(
    pixel_img_bgr,
    edges_small,
    min_color_pixels,
    edge_color,
    edge_strength_small=None,
    edge_strength_thresh=0,
    edge_erode_kernel=1,
    edge_mode="on",
    edge_adaptive_mode="off",
    edge_adaptive_percentile=85,
    pixel_denoise_mode="on",
    region_denoise_mode="off",
    min_region_pixels=4,
):
    """
    阶段二：把阶段一输出的像素图映射到 MARD_221 调色板，并生成每格的色号标注。

    处理流程:
    1) 将 pixel_img 映射到 MARD_221 最近色（Lab 距离）。
    2) 合并稀有色（减少偶发杂色）。
    3) 去除孤立点（减少单像素噪声）。
    4) 最后覆盖轮廓线颜色（可选按边缘强度阈值过滤），确保轮廓色不被上一步改掉。
    5) 通过颜色反查调色板索引，生成 idx_map_final 和 code_grid（plan/csv 用）。

    参数:
        pixel_img_bgr: 阶段一输出的像素图（BGR，np.uint8，h×w×3）。
        edges_small: 阶段一输出的轮廓掩码（np.uint8，h×w，非 0 表示轮廓）。
        min_color_pixels: 稀有色合并阈值。
        edge_color: 轮廓线使用的 BGR 颜色（你当前设置为 H7）。
        edge_strength_small: 边缘强度图（np.uint8，h×w，0~255）。
        edge_strength_thresh: 边缘强度阈值（>0 时才生效）。
        edge_erode_kernel: 轮廓掩码腐蚀核大小（>=1，减小边缘覆盖范围）。
        edge_mode: "on" 强制绘制边缘 / "off" 不绘制边缘。
        edge_adaptive_mode: "on" 使用自适应强度阈值 / "off" 关闭。
        edge_adaptive_percentile: 自适应阈值百分位（0~100）。
        pixel_denoise_mode: 像素级去噪开关（"on" / "off"）。
        region_denoise_mode: 区域级去噪开关（"on" / "off"）。
        min_region_pixels: 区域级去噪最小保留面积。

    返回:
        mapped: 映射并清理后的拼豆图（BGR，np.uint8，h×w×3）。
        idx_map_final: 每个格子对应的 MARD_221 索引（np.int32，h×w；轮廓线同样会有索引）。
        code_grid: 每个格子的色号字符串（二维 list[str]）。
        color_counts: 颜色使用统计列表（list[(code, count)]）。
    """
    # 准备调色板与色号顺序
    codes = list(MARD_221.keys())
    palette_rgb = np.array(list(MARD_221.values()), dtype=np.uint8)
    mapped, idx_map = map_to_mard_palette_with_indices(
        pixel_img_bgr, palette_rgb
    )

    # 像素级去噪：合并稀有色、去孤立点
    mapped = merge_rare_colors(mapped, min_color_pixels)

    if str(pixel_denoise_mode).lower() != "off":
        mapped = remove_isolated_pixels(mapped)

    # 区域级去噪：合并小连通区域
    if str(region_denoise_mode).lower() == "on" and int(min_region_pixels) > 0:
        mapped = merge_small_regions(mapped, int(min_region_pixels))

    # 构建边缘掩码（可按强度阈值和腐蚀收缩）
    edge_mask = None
    if str(edge_mode).lower() != "off":
        edge_mask = edges_small > 0
        adaptive_thresh = 0
        if edge_strength_small is not None and str(edge_adaptive_mode).lower() == "on":
            adaptive_thresh = int(np.percentile(edge_strength_small, float(edge_adaptive_percentile)))
        if edge_strength_small is not None:
            thresh = int(edge_strength_thresh) if int(edge_strength_thresh) > 0 else adaptive_thresh
            if adaptive_thresh > 0 and int(edge_strength_thresh) > 0:
                thresh = max(int(edge_strength_thresh), adaptive_thresh)
            if thresh > 0:
                edge_mask = edge_mask & (edge_strength_small >= int(thresh))
        if int(edge_erode_kernel) > 1:
            k = int(edge_erode_kernel)
            kernel = np.ones((k, k), np.uint8)
            edge_mask = cv2.erode(edge_mask.astype(np.uint8) * 255, kernel, iterations=1) > 0

    # 最后覆盖轮廓颜色，确保边缘色不被前面的去噪覆盖
    if edge_mask is not None:
        mapped[edge_mask] = edge_color

    # 颜色反查色号，生成 plan 所用网格
    palette_bgr = palette_rgb[:, ::-1]
    color_to_index = {tuple(int(v) for v in palette_bgr[i]): i for i in range(len(codes))}

    h, w, _ = mapped.shape
    idx_map_final = np.full((h, w), -1, dtype=np.int32)
    code_grid = []
    for y in range(h):
        row = []
        for x in range(w):
            color = tuple(int(v) for v in mapped[y, x])
            idx = color_to_index.get(color, -1)
            idx_map_final[y, x] = idx
            row.append(codes[idx] if idx >= 0 else "")
        code_grid.append(row)

    unique_idx, counts = np.unique(idx_map_final[idx_map_final >= 0], return_counts=True)
    color_counts = [(codes[int(i)], int(c)) for i, c in zip(unique_idx, counts)]
    color_counts.sort(key=lambda x: x[1], reverse=True)

    return mapped, idx_map_final, code_grid, color_counts
