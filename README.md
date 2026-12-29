# 鲁棒光度立体

使用 [DiLiGenT 单视角主包](https://sites.google.com/site/photometricstereodata/single)（[Shi 等，TPAMI 2019](https://doi.org/10.1109/TPAMI.2018.2799222)），比较普通最小二乘、亮度截尾和 Geman–McClure IRLS 对阴影、高光的鲁棒性。

[项目计划](docs/plan.md) · [LS 基线](docs/stage2.md) · [鲁棒算法](docs/stage3.md) · [合成球面](docs/stage4.md) · [96 灯实验](docs/stage5.md) · [少灯实验](docs/stage6.md)

首次阅读可从[项目贡献与实验分析](docs/contribution.md)开始。下文用 A 表示普通最小二乘（LS），B 表示按亮度两端各截去比例 q 的观测后再做 LS，C 表示 Geman–McClure IRLS，R 表示与 B 保留相同观测数量的随机对照。

## 运行交互演示

按下方说明配置好 Python 环境后，在项目根目录执行

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

选择改善或退化案例后，可逐灯查看所选像素的亮度、残差和权重。预设像素从直接求解成功的结果中选取，突出相对 LS 改善或退化最大的情况。判断整体表现请查看物体的平均角误差。

演示案例保存在 [demo_cases.json](results/demo_cases.json)，可在完成少灯实验后用 [run_demo_cases.py](scripts/run_demo_cases.py) 重新生成。

## 项目结构

| 路径 | 内容 |
|---|---|
| [docs/](docs/) | 项目计划与各阶段实验记录 |
| [configs/main.yaml](configs/main.yaml) | 算法参数与实验配置 |
| [photometric/](photometric/) | 数据读取、法向估计、评测与可视化 |
| [data/](data/) | DiLiGenT 原始数据与官方参考法向 |
| [scripts/](scripts/) | 实验及演示案例生成脚本 |
| [results/](results/) | 评测表格、法向数组、对照图与演示案例 |
| [app.py](app.py) | 阶段七 Streamlit 交互演示 |
| [tests/](tests/) | 核心算法、数据读取、少灯实验与演示测试 |

## 环境与复现

在项目根目录用 PowerShell 执行。当前环境已在 Python 3.12.7 下验证：

```powershell
# 首次配置（用本机可用的 Python 3.12+；数据已随仓库提供）
# 若 py 启动器未登记 3.12，改用实际 python.exe 路径（本机可用 Anaconda 的 python.exe）
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check

# 阶段二：LS 基线、单像素追溯
.\.venv\Scripts\python.exe scripts/run_ls.py
.\.venv\Scripts\python.exe scripts/run_ls.py pixel Ball 308 264

# 阶段三：12 灯单像素核验
.\.venv\Scripts\python.exe scripts\run_stage3.py

# 阶段四：合成球面
.\.venv\Scripts\python.exe scripts\run_synthetic.py

# 阶段五：96 灯十物体
.\.venv\Scripts\python.exe scripts\run_full.py

# 阶段六：少灯、等量随机保留、12 灯方向组
.\.venv\Scripts\python.exe scripts\run_subsets.py --workers 10

# 重新生成交互演示案例
.\.venv\Scripts\python.exe scripts\run_demo_cases.py

# 全部单元测试
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

`scripts/run_subsets.py` 在 Windows 上用多进程并行处理十个物体；可改为 `--workers 1` 顺序运行。
在 96 灯这一档，A、B、C 与强截尾结果直接复用阶段五的 `results/full/full.csv` 和
`results/full/<object>/A_96.npz`，只对 R 重复抽样；K<96 的 A/B/C/R 都按当前灯组重算。

像素按左上角起算的零基 `(x, y)` 输入，默认用全部 96 盏灯，可追加
`--lights 44 46 14` 指定灯号（从 1 起）。

## 主要结果

平均角误差越小越好。收益按 LS 误差减去对照方法误差计算，正值表示改善。原始结果见[合成球面](results/synthetic/errors.csv)、[96 灯实验](results/full/full.csv)、[Bear 分帧实验](results/full/full_bear_sensitivity.csv)和[少灯汇总](results/subsets/subsets_summary.csv)。

| 实验 | 结果 |
|---|---|
| 阶段二 LS | 十物体等权平均 15.4645°，Ball 4.2895° |
| 阶段四合成球面 | 噪声下无异常时 B(q=0.20) 与 C 仍改善，强截尾 B(q=0.40) 退化；遮挡使 LS 增加 3.36°，高光增加 3.61°，叠加增加 6.92° |
| 阶段五 96 灯 | A 15.4645°，B(q=0.20) 12.5531°，B(q=0.40) 11.2005°，C 12.7951° |
| 阶段五 Bear | 21–96 帧下 A 9.0628°，B 6.6178°，B(q=0.40) 6.2436°，C 6.4930° |
| 阶段六 | B(q=0.20) 的收益从 96 灯的 +2.91° 降到 8 灯的 +1.11°、6 灯的 +0.10°，3 灯持平；随机保留 R 多数情况下不如 A；没有相邻灯数档同时达到预设的 8 次改善/8 次退化阈值 |

数据获取说明见 [prepare_data.py](scripts/prepare_data.py)；仓库已包含 `data/`，通常不需要重新下载。
