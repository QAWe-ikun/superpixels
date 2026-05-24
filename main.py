"""
超像素分割实验主入口
运行 GBS 和 SLIC 算法的所有参数组合实验

目录结构:
    results/
    ── superpixels/
        ├── GBS/          (GBS 结果)
        └── SLIC/         (SLIC 结果)
"""

import os
import sys
import time
import numpy as np
from PIL import Image

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from gbs import run_gbs
from slic import run_slic

# 配置路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RESULTS_DIR = os.path.join(BASE_DIR, 'results', 'superpixels')


def ensure_dirs():
    """确保输出目录存在"""
    os.makedirs(os.path.join(RESULTS_DIR, 'GBS'), exist_ok=True)
    os.makedirs(os.path.join(RESULTS_DIR, 'SLIC'), exist_ok=True)


def run_gbs_experiments():
    """
    运行 GBS 算法的所有参数组合实验
    
    参数组合:
        sigma  ∈ {0.3, 0.5, 0.8}
        k      ∈ {200, 500, 1000}
        min_size ∈ {50, 100}
    共 3×3×2 = 18 种组合
    """
    print("=" * 60)
    print("Graph Based Segmentation (GBS) 实验")
    print("=" * 60)
    
    image_path = os.path.join(DATA_DIR, 'train.png')
    if not os.path.exists(image_path):
        print(f"  错误: 找不到图像 {image_path}")
        return
    
    sigmas = [0.3, 0.5, 0.8]
    ks = [200, 500, 1000]
    min_sizes = [50, 100]
    
    total = len(sigmas) * len(ks) * len(min_sizes)
    count = 0
    
    for sigma in sigmas:
        for k in ks:
            for min_size in min_sizes:
                count += 1
                output_path = os.path.join(
                    RESULTS_DIR, 'GBS',
                    f'train_{sigma}_{k}_{min_size}.jpg'
                )
                print(f"\n  [{count}/{total}] sigma={sigma}, k={k}, min_size={min_size}")
                start = time.time()
                run_gbs(image_path, output_path, sigma, k, min_size)
                elapsed = time.time() - start
                print(f"  耗时: {elapsed:.1f} 秒")
    
    print("\n  GBS 实验完成!")


def run_slic_experiments():
    """
    运行 SLIC 算法的实验
    
    实验1: 不同迭代次数 (5, 10, 20)，固定超像素数量 200
    实验2: 不同超像素数量，固定迭代次数 10
    """
    print("\n" + "=" * 60)
    print("SLIC (Simple Linear Iterative Clustering) 实验")
    print("=" * 60)
    
    image_path = os.path.join(DATA_DIR, 'woman.png')
    if not os.path.exists(image_path):
        print(f"  错误: 找不到图像 {image_path}")
        return
    
    # 实验1: 不同迭代次数
    print("\n  --- 实验1: 不同迭代次数 ---")
    for max_iter in [5, 10, 20]:
        output_path = os.path.join(
            RESULTS_DIR, 'SLIC',
            f'woman_iter{max_iter}.jpg'
        )
        print(f"\n  迭代次数: {max_iter}")
        start = time.time()
        run_slic(image_path, output_path, num_superpixels=200, max_iter=max_iter)
        elapsed = time.time() - start
        print(f"  耗时: {elapsed:.1f} 秒")
    
    # 实验2: 不同超像素数量
    print("\n  --- 实验2: 不同超像素数量 ---")
    for num_sp in [50, 100, 200, 400, 800]:
        output_path = os.path.join(
            RESULTS_DIR, 'SLIC',
            f'woman_num_{num_sp}.jpg'
        )
        print(f"\n  超像素数量: {num_sp}")
        start = time.time()
        run_slic(image_path, output_path, num_superpixels=num_sp, max_iter=10)
        elapsed = time.time() - start
        print(f"  耗时: {elapsed:.1f} 秒")
    
    print("\n  SLIC 实验完成!")


def main():
    """主函数"""
    print("超像素分割实验")
    print(f"基目录: {BASE_DIR}")
    
    ensure_dirs()
    
    # 运行 GBS 实验
    run_gbs_experiments()
    
    # 运行 SLIC 实验
    run_slic_experiments()
    
    print("\n" + "=" * 60)
    print("所有实验完成!")
    print(f"结果保存在: {RESULTS_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    main()
