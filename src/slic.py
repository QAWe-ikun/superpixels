"""
SLIC (Simple Linear Iterative Clustering) 超像素分割算法实现
纯 NumPy 从零实现，不依赖任何分割库函数

原理:
1. 将图像从 RGB 转换到 Lab 颜色空间
2. 在 5D 特征空间 [L, a, b, x, y] 上进行 K-Means 聚类
3. 每个像素分配给最近的聚类中心
4. 迭代更新聚类中心，直到收敛或达到最大迭代次数
"""

import numpy as np
from PIL import Image


def rgb_to_lab(image):
    """
    RGB 到 Lab 颜色空间转换（纯 NumPy 实现）
    """
    rgb = image.astype(np.float64) / 255.0
    
    # 去除 gamma
    mask = rgb > 0.04045
    linear_rgb = np.where(mask, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    
    # RGB → XYZ
    M = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ])
    xyz = np.dot(linear_rgb.reshape(-1, 3), M.T).reshape(image.shape)
    
    # 归一化
    ref_white = np.array([0.95047, 1.0, 1.08883])
    xyz = xyz / ref_white
    
    # XYZ → Lab
    epsilon = 0.008856
    kappa = 903.3
    mask = xyz > epsilon
    xyz[mask] = xyz[mask] ** (1.0 / 3.0)
    xyz[~mask] = (kappa * xyz[~mask] + 16.0) / 116.0
    
    L = 116.0 * xyz[:, :, 1] - 16.0
    a = 500.0 * (xyz[:, :, 0] - xyz[:, :, 1])
    b = 200.0 * (xyz[:, :, 1] - xyz[:, :, 2])
    
    return np.stack([L, a, b], axis=2)


def initialize_centers(lab_image, num_superpixels):
    """均匀初始化超像素中心"""
    H, W, _ = lab_image.shape
    step = int(np.sqrt(H * W / num_superpixels))
    
    centers_y = np.arange(step // 2, H, step)
    centers_x = np.arange(step // 2, W, step)
    
    # 网格采样
    yy, xx = np.meshgrid(centers_y, centers_x, indexing='ij')
    centers = np.stack([yy.ravel(), xx.ravel()], axis=1)
    
    return centers


def slic_segmentation(image, num_superpixels, max_iter=10, compactness=10.0):
    """
    SLIC 超像素分割算法
    
    参数:
        image: (H, W, 3) RGB 图像，uint8
        num_superpixels: 目标超像素数量
        max_iter: 最大迭代次数
        compactness: 紧凑度参数
    
    返回:
        labels: (H, W) 标签数组
        iterations: 实际迭代次数
    """
    H, W, _ = image.shape
    
    # 步骤1: 转换到 Lab
    lab = rgb_to_lab(image)
    
    # 步骤2: 初始化中心
    center_positions = initialize_centers(lab, num_superpixels)
    num_centers = len(center_positions)
    
    # 中心数据: [L, a, b, x, y]
    center_data = np.zeros((num_centers, 5), dtype=np.float64)
    for i in range(num_centers):
        cy, cx = center_positions[i]
        center_data[i, :3] = lab[cy, cx]
        center_data[i, 3] = cx
        center_data[i, 4] = cy
    
    # 紧凑度相关参数
    S = np.sqrt(H * W / num_superpixels)
    m = compactness
    
    # 搜索范围
    search_range = int(2 * S)
    
    labels = np.zeros((H, W), dtype=np.int32) - 1
    distances = np.full((H, W), np.inf, dtype=np.float64)
    
    actual_iter = 0
    
    for iteration in range(max_iter):
        actual_iter = iteration + 1
        distances.fill(np.inf)
        labels.fill(-1)
        
        # 步骤3: 为每个中心，在其搜索窗口内分配像素
        for i in range(num_centers):
            cy, cx = int(center_data[i, 4]), int(center_data[i, 3])
            center_lab = center_data[i, :3]
            
            y_min = max(0, cy - search_range)
            y_max = min(H, cy + search_range + 1)
            x_min = max(0, cx - search_range)
            x_max = min(W, cx + search_range + 1)
            
            # 提取窗口内的像素
            window_lab = lab[y_min:y_max, x_min:x_max]
            window_h, window_w, _ = window_lab.shape
            
            # 计算颜色距离
            color_diff = window_lab - center_lab[np.newaxis, np.newaxis, :]
            color_dist = np.sqrt(np.sum(color_diff ** 2, axis=2))
            
            # 计算空间距离
            ys, xs = np.ogrid[y_min:y_max, x_min:x_max]
            spatial_dist = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
            
            # 组合距离
            D = color_dist + (spatial_dist / S) * m
            
            # 更新更近的像素
            mask = D < distances[y_min:y_max, x_min:x_max]
            distances[y_min:y_max, x_min:x_max][mask] = D[mask]
            labels[y_min:y_max, x_min:x_max][mask] = i
        
        # 步骤4: 更新中心
        new_center_data = np.zeros_like(center_data)
        for i in range(num_centers):
            mask = (labels == i)
            if np.any(mask):
                new_center_data[i, :3] = np.mean(lab[mask], axis=0)
                pixels = np.argwhere(mask)
                new_center_data[i, 3] = np.mean(pixels[:, 1])
                new_center_data[i, 4] = np.mean(pixels[:, 0])
            else:
                new_center_data[i] = center_data[i]
        
        # 检查收敛
        shift = np.sqrt(np.sum((new_center_data[:, 3:5] - center_data[:, 3:5]) ** 2))
        center_data = new_center_data
        
        if shift < 0.1:
            break
    
    # 步骤5: 后处理 - 连通性
    labels = enforce_connectivity(labels, H, W)
    
    return labels, actual_iter


def enforce_connectivity(labels, H, W):
    """确保每个超像素区域是连通的"""
    unique_labels = np.unique(labels)
    
    for label in unique_labels:
        mask = (labels == label)
        if not np.any(mask):
            continue
        
        pixels = np.argwhere(mask)
        if len(pixels) <= 1:
            continue
        
        # BFS 检查连通性
        visited = np.zeros_like(mask, dtype=bool)
        start = tuple(pixels[0])
        queue = [start]
        visited[start] = True
        component_size = 1
        
        head = 0
        while head < len(queue):
            y, x = queue[head]
            head += 1
            for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    queue.append((ny, nx))
                    component_size += 1
        
        # 如果有未访问的像素，说明不连通
        if component_size < len(pixels):
            # 将不连通的像素重新分配给相邻标签
            for y, x in pixels:
                if not visited[y, x]:
                    neighbors = {}
                    for dy, dx in [(-1,0),(1,0),(0,-1),(0,1)]:
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < H and 0 <= nx < W:
                            n_label = labels[ny, nx]
                            if n_label != label:
                                neighbors[n_label] = neighbors.get(n_label, 0) + 1
                    if neighbors:
                        labels[y, x] = max(neighbors, key=neighbors.get)
    
    return labels


def visualize_segmentation(image, labels):
    """可视化分割结果"""
    H, W = labels.shape
    result = image.copy().astype(np.float64)
    
    boundary = np.zeros((H, W), dtype=bool)
    boundary[:, :-1] |= (labels[:, :-1] != labels[:, 1:])
    boundary[1:, :] |= (labels[:-1, :] != labels[1:, :])
    
    result[boundary] = [255, 0, 0]
    return result.astype(np.uint8)


def colorize_segmentation(labels):
    """为每个超像素区域分配不同颜色"""
    n_labels = labels.max() + 1
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(n_labels, 3), dtype=np.uint8)
    return colors[labels]


def run_slic(image_path, output_path, num_superpixels=200, max_iter=10):
    """运行 SLIC 算法并保存结果"""
    image = np.array(Image.open(image_path).convert('RGB'))
    
    print(f"  输入图像尺寸: {image.shape}")
    print(f"  参数: num_superpixels={num_superpixels}, max_iter={max_iter}")
    
    labels, iterations = slic_segmentation(image, num_superpixels, max_iter=max_iter)
    
    n_segments = labels.max() + 1
    print(f"  实际超像素数量: {n_segments}")
    print(f"  迭代次数: {iterations}")
    
    colored = colorize_segmentation(labels)
    Image.fromarray(colored).save(output_path)
    
    boundary_output = output_path.replace('.jpg', '_boundary.jpg')
    boundary_vis = visualize_segmentation(image, labels)
    Image.fromarray(boundary_vis).save(boundary_output)
    
    return labels, n_segments, iterations
