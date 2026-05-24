# 模式识别作业二：超像素分割

## 项目说明

本作业实现了两种超像素分割算法：

1. **Graph Based Segmentation (GBS)** — Felzenszwalb & Huttenlocher 提出的基于图的分割算法
2. **SLIC (Simple Linear Iterative Clustering)** — 基于 K-Means 的超像素分割算法

## 目录结构

```
Task2/
├── .gitignore
├── README.md
├── requirements.txt           # Python 依赖
├── main.py                    # 实验入口
├── src/
│   ├── gbs.py                 # GBS 算法实现
│   └── slic.py                # SLIC 算法实现
├── docs/
│   ── Homework2.pdf          # 作业要求
├── data/
│   ├── train.png              # GBS 测试图像（火车）
│   ── woman.png              # SLIC 测试图像（人像）
├── report/
│   ├── 实验报告.md            # 实验报告（Markdown）
│   ─ 实验报告.pdf           # 实验报告（PDF）
└── results/                   # 实验结果（已忽略）
    └── superpixels/
        ├── GBS/               # GBS 18 组参数结果
        ── SLIC/               # SLIC 迭代次数和数量实验结果
```

## 环境要求

- Python 3.11+
- NumPy >= 1.26.0
- Pillow >= 10.4.0

## 安装依赖

```bash
pip install -r requirements.txt
```

## 运行

```bash
# 运行全部实验（GBS + SLIC）
python main.py
```

## 注意事项

- 所有算法均为纯 NumPy 从零实现，未调用现有分割库函数
- 实验结果保存在 `results/superpixels/` 目录（已加入 `.gitignore`）
- 实验报告位于 `report/` 目录，含 Markdown 和 PDF 两个版本
