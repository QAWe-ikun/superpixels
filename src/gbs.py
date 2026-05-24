"""
Graph Based Segmentation (GBS) 算法实现
基于 Felzenszwalb & Huttenlocher 的 Efficient Graph-Based Image Segmentation
纯 NumPy 从零实现，不依赖任何分割库函数
"""

import numpy as np
from PIL import Image


def gaussian_filter_fast(image, sigma):
    """
    使用可分离高斯核的快速滤波（先水平后垂直）
    利用 numpy 的 sliding_window_view 向量化实现
    """
    if sigma <= 0:
        return image.astype(np.float64)
    
    kernel_size = int(6 * sigma + 1)
    if kernel_size < 1:
        kernel_size = 1
    if kernel_size % 2 == 0:
        kernel_size += 1
    
    ax = np.arange(kernel_size)
    ax = ax - (kernel_size - 1) / 2.0
    kernel_1d = np.exp(-0.5 * (ax / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel_2d = kernel_1d[:, np.newaxis] * kernel_1d[np.newaxis, :]
    
    H, W, C = image.shape
    result = np.zeros_like(image, dtype=np.float64)
    pad = kernel_size // 2
    
    from numpy.lib.stride_tricks import sliding_window_view
    
    for c in range(C):
        channel = image[:, :, c].astype(np.float64)
        padded = np.pad(channel, pad, mode='edge')
        windows = sliding_window_view(padded, (kernel_size, kernel_size))
        result[:, :, c] = np.tensordot(windows, kernel_2d, axes=([2, 3], [0, 1]))
    
    return result


class UnionFind:
    """并查集数据结构"""
    def __init__(self, n):
        self.parent = np.arange(n, dtype=np.int32)
        self.rank = np.zeros(n, dtype=np.int32)
        self.size = np.ones(n, dtype=np.int32)
    
    def find(self, x):
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        # 路径压缩
        while self.parent[x] != root:
            nxt = self.parent[x]
            self.parent[x] = root
            x = nxt
        return root
    
    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return False
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        self.size[rx] += self.size[ry]
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1
        return True


def graph_based_segmentation(image, sigma, k, min_size):
    """
    Graph Based Segmentation 算法
    
    参数:
        image: (H, W, 3) RGB 图像，uint8
        sigma: 高斯平滑参数
        k: 尺度参数，控制分割粒度（越大越粗糙）
        min_size: 最小区域大小，小于此值的区域将被合并
    
    返回:
        标签数组 (H, W)，每个像素所属的组件 ID
    """
    # 步骤1: 高斯平滑
    image_float = image.astype(np.float64)
    smoothed = gaussian_filter_fast(image_float, sigma)
    
    H, W, C = smoothed.shape
    n_pixels = H * W
    
    # 步骤2: 向量化构建所有边
    # 水平边 (右邻居)
    diff_right = np.sqrt(np.sum((smoothed[:, :-1] - smoothed[:, 1:]) ** 2, axis=2))
    # 垂直边 (下邻居)
    diff_down = np.sqrt(np.sum((smoothed[:-1, :] - smoothed[1:, :]) ** 2, axis=2))
    # 对角线 (右下)
    diff_diag_rd = np.sqrt(np.sum((smoothed[:-1, :-1] - smoothed[1:, 1:]) ** 2, axis=2))
    # 对角线 (左下)
    diff_diag_ld = np.sqrt(np.sum((smoothed[:-1, 1:] - smoothed[1:, :-1]) ** 2, axis=2))
    
    # 构建边的索引
    # 水平边
    y_h, x_h = np.indices((H, W - 1))
    idx_h1 = y_h * W + x_h
    idx_h2 = idx_h1 + 1
    
    # 垂直边
    y_v, x_v = np.indices((H - 1, W))
    idx_v1 = y_v * W + x_v
    idx_v2 = idx_v1 + W
    
    # 对角线右下
    y_d1, x_d1 = np.indices((H - 1, W - 1))
    idx_d1a = y_d1 * W + x_d1
    idx_d1b = idx_d1a + W + 1
    
    # 对角线左下
    y_d2, x_d2 = np.indices((H - 1, W - 1))
    idx_d2a = y_d2 * W + (x_d2 + 1)
    idx_d2b = idx_d2a + W - 1
    
    # 拼接所有边
    weights = np.concatenate([
        diff_right.ravel(),
        diff_down.ravel(),
        diff_diag_rd.ravel(),
        diff_diag_ld.ravel()
    ])
    edges_a = np.concatenate([
        idx_h1.ravel(),
        idx_v1.ravel(),
        idx_d1a.ravel(),
        idx_d2a.ravel()
    ])
    edges_b = np.concatenate([
        idx_h2.ravel(),
        idx_v2.ravel(),
        idx_d1b.ravel(),
        idx_d2b.ravel()
    ])
    
    # 步骤3: 按权重排序
    sort_idx = np.argsort(weights)
    weights_sorted = weights[sort_idx]
    edges_a_sorted = edges_a[sort_idx]
    edges_b_sorted = edges_b[sort_idx]
    
    # 步骤4: 并查集初始化
    uf = UnionFind(n_pixels)
    
    # 步骤5: 贪心合并 (必须用 Python 循环，因为依赖前一步结果)
    n_edges = len(weights_sorted)
    for idx in range(n_edges):
        weight = weights_sorted[idx]
        i, j = edges_a_sorted[idx], edges_b_sorted[idx]
        
        ri, rj = uf.find(i), uf.find(j)
        if ri != rj:
            threshold_i = k / uf.size[ri]
            threshold_j = k / uf.size[rj]
            threshold = min(threshold_i, threshold_j)
            
            if weight <= threshold:
                uf.union(ri, rj)
    
    # 步骤6: 后处理 - 合并小于 min_size 的组件
    labels = np.array([uf.find(i) for i in range(n_pixels)], dtype=np.int32)
    
    unique_labels, counts = np.unique(labels, return_counts=True)
    small_components = unique_labels[counts < min_size]
    
    if len(small_components) > 0:
        small_set = set(small_components.tolist())
        
        for small_label in small_components:
            mask = (labels == small_label)
            pixel_indices = np.where(mask)[0]
            if len(pixel_indices) == 0:
                continue
            
            neighbor_counts = {}
            for pi in pixel_indices:
                py, px = divmod(pi, W)
                for dy, dx in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
                    ny, nx = py + dy, px + dx
                    if 0 <= ny < H and 0 <= nx < W:
                        n_label = uf.find(ny * W + nx)
                        if n_label != small_label:
                            neighbor_counts[n_label] = neighbor_counts.get(n_label, 0) + 1
            
            if neighbor_counts:
                best_neighbor = max(neighbor_counts, key=neighbor_counts.get)
                old_root = uf.find(pixel_indices[0])
                bn_indices = np.where(labels == best_neighbor)[0]
                if len(bn_indices) > 0:
                    new_root = uf.find(bn_indices[0])
                    if old_root != new_root:
                        uf.union(old_root, new_root)
    
    # 步骤7: 重新生成紧凑的标签
    final_labels = np.array([uf.find(i) for i in range(n_pixels)], dtype=np.int32)
    unique_final, new_labels = np.unique(final_labels, return_inverse=True)
    final_labels = new_labels.reshape(H, W)
    
    return final_labels


def visualize_segmentation(image, labels):
    """可视化分割结果：在原图上绘制超像素边界"""
    H, W = labels.shape
    result = image.copy().astype(np.float64)
    
    boundary = np.zeros((H, W), dtype=bool)
    boundary[:, :-1] |= (labels[:, :-1] != labels[:, 1:])
    boundary[1:, :] |= (labels[:-1, :] != labels[1:, :])
    
    result[boundary, :] = [255, 0, 0]
    return result.astype(np.uint8)


def colorize_segmentation(labels):
    """为每个超像素区域分配不同颜色"""
    n_labels = labels.max() + 1
    np.random.seed(42)
    colors = np.random.randint(0, 255, size=(n_labels, 3), dtype=np.uint8)
    return colors[labels]


def run_gbs(image_path, output_path, sigma, k, min_size):
    """运行 GBS 算法并保存结果"""
    image = np.array(Image.open(image_path).convert('RGB'))
    
    print(f"  输入图像尺寸: {image.shape}")
    print(f"  参数: sigma={sigma}, k={k}, min_size={min_size}")
    
    labels = graph_based_segmentation(image, sigma, k, min_size)
    
    n_segments = labels.max() + 1
    print(f"  分割结果: {n_segments} 个超像素")
    
    colored = colorize_segmentation(labels)
    Image.fromarray(colored).save(output_path)
    
    boundary_output = output_path.replace('.jpg', '_boundary.jpg')
    boundary_vis = visualize_segmentation(image, labels)
    Image.fromarray(boundary_vis).save(boundary_output)
    
    return labels, n_segments
