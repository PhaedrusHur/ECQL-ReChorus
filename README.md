# ECQL-ReChorus：基于保守证据学习的长期兴趣推荐

> 小组编号：第 5 组　成员：贺康然（24334046）、郭锦泰（24334036）
>
> 代码仓库：https://github.com/PhaedrusHur/ECQL-ReChorus

本项目是《机器学习》期末大作业的代码仓库，复现了 ICLR 2025 论文
**“Looking into User's Long-term Interests through the Lens of Conservative Evidential Learning”**
（ECQL）的核心思想，并在 [ReChorus2.0](https://github.com/THUwangcy/ReChorus) 框架中实现了面向隐式反馈
Top-k 推荐的完整模型、训练与评测流程。

## 1. 方法概述

ECQL 用“证据不确定性”引导推荐探索，并用“保守约束”防止探索偏离用户当前兴趣：

- **序列状态编码器（SSE）**：GRU 聚合滑动窗口内的用户行为，得到状态 `s_t`；
- **动作网络**：由 `s_t` 生成高斯策略 `π(a|s_t)`，训练时重参数化采样；
- **证据网络**：对 `(a_t, item_embedding)` 输出 Dirichlet 证据，得到评分 `r̂` 与 vacuity `U = K/S`；
- **不确定性感知排序**：`score = r̂ + λ·U`，用证据不足程度作为探索奖励；
- **证据损失**：方差感知的 EDL 损失（伪相关性标签）；
- **保守正则**：动作锚定到用户最近交互对应的行为动作 `a_β`，`‖a_t − a_β‖²`。

> 说明：原文的 CEAC 模块依赖可交互环境和显式评分来构造 Q 目标；ReChorus 的 Top-k 基准是静态离线数据，
> 因此本项目保留其“行为策略约束探索”的核心思想，将其实现为动作空间上的保守正则，并用 BPR 承担策略改进。
> 报告第 3.5 节与第 5.4 节对此有详细说明和消融验证。

## 2. 目录结构

```
.
├── ReChorus/                     # ReChorus2.0 框架（含新增模型）
│   ├── data/
│   │   ├── Grocery_and_Gourmet_Food/   # 框架自带数据
│   │   └── MovieLens_1M/               # 由 tools/preprocess_ml1m.py 生成
│   └── src/models/sequential/ECQL.py   # ★ 本文实现的 ECQL 模型
├── tools/
│   ├── preprocess_ml1m.py        # MovieLens-1M 的 5-core + 时间切分 + 99 负样本
│   └── fetch_wheels.py           # 离线环境依赖准备（可选）
├── scripts/
│   ├── run_experiments.py        # 一键运行主实验 / 消融 / 敏感性实验
│   └── make_figures.py           # 生成报告中的图表
├── results/
│   ├── results.csv               # 汇总结果
│   ├── logs/                     # 每次运行的完整日志
│   └── curves/                   # 每轮验证指标
├── report/                       # 报告与图表
└── README.md
```

## 3. 环境配置

实验在 Windows + CPU（8 核）环境下完成，Python 3.13，PyTorch 2.15，无需 GPU。

```bash
pip install -r requirements.txt
```

依赖：`torch`、`numpy`、`pandas`、`scipy`、`scikit-learn`、`tqdm`、`PyYAML`。
ReChorus 的 CTR 模块会导入 `sklearn`，因此即使只跑 Top-k 任务也需要安装 `scikit-learn`。

## 4. 数据准备

- **Grocery_and_Gourmet_Food**：已包含在 `ReChorus/data/` 中，无需处理。
- **MovieLens-1M**：下载 `ml-1m.zip` 并解压到 `data_raw/ml-1m/`，然后运行：

```bash
python tools/preprocess_ml1m.py
```

脚本会保留评分 ≥ 4 的正向交互，做 5-core 过滤，按天 8:1:1 切分，过滤验证/测试中未在训练集出现的
用户与物品，并为每个验证/测试实例采样 99 个未交互负样本，最终写入
`ReChorus/data/MovieLens_1M/{train,dev,test}.csv`。

## 5. 运行实验

在 `ReChorus` 目录下运行单个模型：

```bash
cd ReChorus
python src/main.py --model_name ECQL --dataset Grocery_and_Gourmet_Food \
    --emb_size 64 --hidden_size 64 --lambda_u 0.05 --rating_scale 0.2 \
    --evi_weight 0.05 --cql_alpha 0.05 --num_neg 3 \
    --batch_size 256 --epoch 20 --early_stop 5 --num_workers 0
```

或一键运行全部实验（主对比 + 消融 + λ 敏感性）：

```bash
python scripts/run_experiments.py --stage all
```

可用 `--stage grocery_main / grocery_ablation / ml1m_main / ml1m_ablation` 选择子集，
结果追加到 `results/results.csv`，日志写入 `results/logs/`。

生成图表：

```bash
python scripts/make_figures.py
```

## 6. 主要结果（测试集，种子 0）

NDCG@5 / HR@5：

| 模型 | Grocery_and_Gourmet_Food | MovieLens-1M |
| --- | --- | --- |
| GRU4Rec | 0.2878 / 0.3947 | 0.3588 / 0.4964 |
| Caser | 0.2791 / 0.3891 | —（训练开销较大，未纳入） |
| SASRec | 0.2968 / 0.3951 | 0.3996 / 0.5377 |
| **ECQL（本文）** | **0.2914 / 0.4034** | **0.3970 / 0.5335** |

ECQL 在 Grocery 上的 HR@5 为四种模型最高，NDCG@5 与 SASRec 接近；在 MovieLens-1M 上 NDCG@5 与 HR@5
均与 SASRec 相差不到 1%，相比同骨干的 GRU4Rec 提升约 10%。消融实验（表 3）显示保守行为正则是主要增益来源，
而 vacuity 探索项在静态离线 Top-k 协议下影响有限，详见报告第 5.4–5.7 节。完整指标（NDCG/HR@5/10/20）、
消融与训练曲线见 `results/results.csv` 和 `report/`。

## 7. 复现说明

- 所有实验固定随机种子 `0`、`num_workers=0`，以保证单机可复现；
- 早停依据验证集 `NDCG@5`，默认耐心值 Grocery 为 5、MovieLens-1M 为 3；
- 训练负样本每轮重采样，测试负样本固定为 99 个（与 ReChorus 官方协议一致）；
- CPU 上 Grocery 每轮约 15–20 s，MovieLens-1M 每轮约 90 s。

## 8. 引用

```bibtex
@inproceedings{wang2025ecql,
  title={Looking into User's Long-term Interests through the Lens of Conservative Evidential Learning},
  author={Wang, Dingrong and Neupane, Krishna Prasad and Zheng, Ervine and Yu, Qi},
  booktitle={ICLR},
  year={2025}
}
```

ReChorus2.0：

```bibtex
@inproceedings{li2024rechorus2,
  title={ReChorus2.0: A Modular and Task-Flexible Recommendation Library},
  author={Li, Jiayu and Li, Hanyu and He, Zhiyu and Ma, Weizhi and Sun, Peijie and Zhang, Min and Ma, Shaoping},
  booktitle={RecSys},
  pages={454--464},
  year={2024}
}
```
