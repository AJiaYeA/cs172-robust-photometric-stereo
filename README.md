# 鲁棒光度立体

使用 [DiLiGenT 单视角主包](https://sites.google.com/site/photometricstereodata/single)（[Shi 等，TPAMI 2019](https://doi.org/10.1109/TPAMI.2018.2799222)），比较普通最小二乘、亮度截尾和 Geman–McClure IRLS 对阴影、高光的鲁棒性。

当前项目完成到[计划](plan.md)的阶段六（Demo 之前的全部实验）。

## 项目结构

```
cs172-robust-photometric-stereo/
├── photometric/              # 核心算法包
│   ├── diligent.py           # 数据读取与预处理
│   ├── ls.py                 # 普通最小二乘与失败原因
│   ├── robust.py             # B、C、R、回退与逐灯诊断
│   ├── metrics.py            # 法向评测与角误差
│   ├── plots.py              # 阶段二绘图
│   ├── config.py             # YAML 配置
│   ├── synthetic.py          # 合成球面、遮挡与高光
│   ├── validation.py         # 12 灯单像素算例
│   └── subset_design.py      # 少灯排列、随机保留与 12 灯方向组
│
├── data/
│   ├── pmsData/              # 10 个物体的原始数据
│   └── estNormalNonLambert/  # 官方参考法向
│
├── results/
│   ├── ls/                   # 阶段二 LS 基线与 Ball 图
│   ├── stage3/               # 单像素诊断
│   ├── synthetic/            # 阶段四球面误差、掩膜与图
│   ├── full/                 # 阶段五 96 灯结果与十组对照图
│   ├── subsets/              # 阶段六曲线、方向图和汇总
│   ├── subsets.json          # 10 份排列与 R 抽样灯号
│   └── subsets.csv           # 阶段六逐物体逐试次结果
│
├── tests/
│   ├── test_core.py
│   ├── test_diligent.py
│   ├── test_robust.py
│   └── test_subsets.py
│
├── scripts/                  # 本次新增的实验入口
│   ├── run_stage3.py         # 阶段三：单像素核验
│   ├── run_synthetic.py      # 阶段四：合成球面
│   ├── run_full.py           # 阶段五：96 灯十物体
│   └── run_subsets.py        # 阶段六：少灯、R 与 12 灯方向组
│
├── docs/                     # 本次新增的阶段记录
│   ├── stage4.md
│   ├── stage5.md
│   └── stage6.md
│
├── configs/main.yaml         # 主配置（已由合成样本检验）
├── prepare_data.py           # 数据准备入口
├── run_ls.py                 # 阶段二：LS 基线 / 单像素追溯
├── requirements.txt
├── plan.md
├── stage2.md
├── stage3.md
└── .gitignore
```

## 环境与复现

在项目根目录用 PowerShell 执行。当前环境已在 Python 3.12.7 下验证：

```powershell
# 首次配置（用本机可用的 Python 3.12+；数据已随仓库提供）
# 若 py 启动器未登记 3.12，改用实际 python.exe 路径（本机可用 Anaconda 的 python.exe）
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check

# 阶段二：LS 基线、单像素追溯
.\.venv\Scripts\python.exe run_ls.py
.\.venv\Scripts\python.exe run_ls.py pixel Ball 308 264

# 阶段三：12 灯单像素核验
.\.venv\Scripts\python.exe scripts\run_stage3.py

# 阶段四：合成球面
.\.venv\Scripts\python.exe scripts\run_synthetic.py

# 阶段五：96 灯十物体
.\.venv\Scripts\python.exe scripts\run_full.py

# 阶段六：少灯、等量随机保留、12 灯方向组
.\.venv\Scripts\python.exe scripts\run_subsets.py --workers 10

# 全部单元测试
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

`scripts/run_subsets.py` 在 Windows 上用多进程并行处理十个物体；可改为 `--workers 1` 顺序运行。
在 96 灯这一档，A、B、C 与强截尾结果直接复用阶段五的 `results/full/full.csv` 和
`results/full/<object>/A_96.npz`，只对 R 重复抽样；K<96 的 A/B/C/R 都按当前灯组重算。

像素按左上角起算的零基 `(x, y)` 输入，默认用全部 96 盏灯，可追加
`--lights 44 46 14` 指定灯号（从 1 起）。

## 主要结果

| 实验 | 结果 |
|---|---|
| 阶段二 LS | 十物体等权平均 15.4645°，Ball 4.2895° |
| 阶段四合成球面 | 噪声下无异常时 B(q=0.20) 与 C 仍改善，强截尾 B(q=0.40) 退化；遮挡使 LS 增加 3.36°，高光增加 3.61°，叠加增加 6.92° |
| 阶段五 96 灯 | A 15.4645°，B(q=0.20) 12.5531°，B(q=0.40) 11.2005°，C 12.7951° |
| 阶段五 Bear | 21–96 帧下 A 9.0628°，B 6.6178°，B(q=0.40) 6.2436°，C 6.4930° |
| 阶段六 | B(q=0.20) 的收益从 96 灯的 +2.91° 降到 8 灯的 +1.11°、6 灯的 +0.10°，3 灯持平；随机保留 R 多数情况下不如 A；没有相邻灯数档同时达到预设的 8 次改善/8 次退化阈值 |

详细记录：[阶段二](stage2.md)、[阶段三](stage3.md)、[阶段四](docs/stage4.md)、
[阶段五](docs/stage5.md)、[阶段六](docs/stage6.md)。

数据获取说明见 [prepare_data.py](prepare_data.py)；仓库已包含 `data/`，通常不需要重新下载。
