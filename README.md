# 鲁棒光度立体

使用 [DiLiGenT 单视角主包](https://sites.google.com/site/photometricstereodata/single)（[Shi 等，TPAMI 2019](https://doi.org/10.1109/TPAMI.2018.2799222)）。

当前项目架构

```
cs172-robust-photometric-stereo/
├── photometric/              # 核心算法包
│   ├── __init__.py
│   ├── diligent.py           # 数据读取与预处理
│   ├── ls.py                 # 普通最小二乘求解
│   ├── metrics.py            # 法向评测与角误差
│   └── plots.py              # 可视化
│
├── data/                     # 实验数据
│   ├── pmsData/              # 10 个物体的原始数据
│   └── estNormalNonLambert/  # 官方参考法向
│
├── results/                  # 实验结果
│   └── ls/
│       ├── metrics.csv       # 十物体评测结果
│       └── ball/
│           ├── input.png     # 输入图
│           ├── truth.png     # 真值法向图
│           ├── ls.png        # 预测法向图
│           ├── error.png     # 角误差图
│           └── overview.png  # 综合对照图
│
├── tests/                    # 自动化测试
│   ├── test_core.py          # 算法与数学测试
│   └── test_diligent.py      # 数据集与官方结果验证
│
├── prepare_data.py           # 数据准备入口
├── run_ls.py                 # 实验运行入口
├── requirements.txt          # 依赖版本
├── README.md                 # 使用说明
├── plan.md                   # 八阶段实施计划
├── stage2.md                 # 阶段二工作记录
└── .gitignore
```

在 `FinalProject` 目录下用 PowerShell 执行。已有环境和数据时可直接运行实验。

```powershell
# 首次配置
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
# 仓库已包含 data/。仅在数据缺失时运行下行，可在命令后加已有 DiLiGenT.zip 路径。
# .\.venv\Scripts\python.exe prepare_data.py

# 运行实验、追溯像素、验证结果
.\.venv\Scripts\python.exe run_ls.py
.\.venv\Scripts\python.exe run_ls.py pixel Ball 308 264
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

像素按左上角起算的零基 `(x, y)` 输入，默认用全部 96 盏灯，可追加 `--lights 44 46 14` 指定灯号（从 1 起）。

[阶段二记录](stage2.md)
