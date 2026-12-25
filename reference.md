# 阴影和高光怎样影响光度立体？鲁棒估计能挽回多少精度？

CS172 Computer Vision I · Final Project　

**研究对象**　固定相机和物体，已知各次照明的方向及 RGB 强度。从同一像素在不同光照下的亮度估计单位表面法向。比较普通最小二乘、按亮度剔除两端观测、按残差迭代加权三种方法。主结果是逐物体的法向角误差、误差图及随灯数变化的收益。

**值得先读的结论**　DiLiGenT 作者已观察到，只保留亮度排序中间约 20% 的观测，在随机 72 灯时表现很好，在 12 灯时误差明显上升。[期刊版 §4.3，图 3](https://idm.pku.edu.cn/__local/7/51/4C/D0E6C9A6028427962FBBD253309_82B88488_A66D87.pdf?e=.pdf#page=9) 给出了原实验。团队可以复核这一趋势，再追问 **软加权能否推迟收益消失的时刻？效果变化来自剔除了异常、剩下的灯方向太接近，还是仅仅因为观测变少？** 不同材质未必有同一个临界灯数。

**快速导航**　[项目要求](#brief) · [课件页码](#course) · [数据及公开基线](#data) · [三个求解器](#methods) · [对照实验与演示](#study) · [论文导读](#reading) · [源码入口](#code)

<a id="brief"></a>
## 1　项目要求和选题边界

[CS172_Final_Project.pdf，第 1 页](./CS172_Final_Project.pdf#page=1) 是本目录的课程说明。截图 `6b7bf9c4fcb9cf10e448e1bb8f95950c.png` 第 ① 项是团队选题依据。以下区分课程明文要求、截图方案和建议，避免把建议当成提交条件。

| 阶段 | 课程说明写明的事项 |
|---|---|
| 选题登记，第 13 周 | 每组一名代表在组队 Excel 登记商定题目。**2026 年 12 月 9 日（周三）之前**交简短摘要给助教审核。需要额外算力时，随摘要附一名成员的邮箱、学号和姓名。 |
| 中期检查，第 15 周前期 | 向几位助教展示 slides，说明计划实现的基础功能、创意和 demo 构想，提交一份存档。该环节按是否提交计分。 |
| 最终展示，第 16 周后期 | 向教师和助教展示项目与 demo，提交最终 slides 存档。推荐做项目网站。 |
| 分值 | 课程项目占总评 30%。其中**自选题部分为 15 分**，基础功能、创意、最终展示各 5 分。 |

文档鼓励自选计算机视觉题目。Visual Anagrams 和 LookingGlass 是灵感示例。说明未给出第 15、16 周的具体日期，也未列出独立报告篇幅、固定模型或精度门槛。

**按截图收束范围**　自己实现三种估计方法，在原版单视角 DiLiGenT 有真值的物体上评估。完成法向估计、误差可视化和少光源对照就能讲清问题。深度积分、完整三维重建、自采标定和训练神经网络均可留作扩展。PS-FCN 只作可选外部对照。

| 评分项 | 建议在现场展示的证据 |
|---|---|
| 基础功能 | 用同一物体、同一组灯，从输入图切换到 LS、截尾、IRLS 的法向图和角误差图。给出全 10 个物体的数值。 |
| 创意 | 在原论文的截尾实验上加同数量随机删灯、残差软加权和失败诊断。点一个像素，看各盏灯的亮度、拟合值、权重以及删灯后失去的方向信息。 |
| 最终展示 | 切换 72、12、3 灯，展示一例改善和一例退化。把复现的现象与本组新增对照分开讲。 |

<a id="course"></a>
## 2　课件阅读地图

[课件清单](../output/pdf/课件清单.md) 共 22 份、1,261 页。已按主题浏览各讲并核看下列相关页面。链接相对 `FinalProject/reference.md`，页码从 PDF 第 1 页起算。若阅读器忽略 `#page=`，直接输入表内页码。右栏为本项目的用法。

### 必读的三讲

| 本地课件与 PDF 页码 | 课堂内容 | 迁移到本项目 |
|---|---|---|
| [09.22，第 6–12 页](../output/pdf/2026.09.22_课件还原.pdf#page=6) | 场景辐亮度、传感器辐照度、曝光及相机响应 | 像素值同时受光源、材料、朝向和相机影响。同一像素的固定增益可以并入反照率，逐张变化的光强需要校正。 |
| [09.22，第 14–21 页](../output/pdf/2026.09.22_课件还原.pdf#page=14) | 漫反射、镜面反射、BRDF、余弦缩短因子和 Lambert 余弦律 | 理想漫反射时亮度与法向和光向的正点积成正比。最亮的图也可能恰好是正面受光。 |
| [09.22，第 22–27 页](../output/pdf/2026.09.22_课件还原.pdf#page=22) | 镜面反射模型、直接与间接照明、互反射、透射和次表面散射 | 高光随光向与视向改变。凹处的间接光可填亮阴影，复杂材质可能破坏大量观测。 |
| [09.22，第 30–33 页](../output/pdf/2026.09.22_课件还原.pdf#page=30) · [第 34–39 页](../output/pdf/2026.09.22_课件还原.pdf#page=34) | 相机响应、ISP、从单图明暗到固定视点换光。第 37 页列假设，第 39 页得到线性内积 | 说明为什么各图同一像素可以堆叠，为什么必须检查线性响应、配准和已知光向。 |
| **[09.24，第 31–38 页](../output/pdf/2026.09.24_课件还原.pdf#page=31)** | 第 36 页写出成像式，[第 37 页](../output/pdf/2026.09.24_课件还原.pdf#page=37)将多灯堆成线性方程，第 38 页展示合成球 | 最适合复现基线。先解反照率缩放的法向 `g`，再求长度与单位方向。用球面检验方向和符号。 |
| [09.24，第 39–44 页](../output/pdf/2026.09.24_课件还原.pdf#page=39) | 第 39–41 页由法向积分高度，[第 42 页](../output/pdf/2026.09.24_课件还原.pdf#page=42)按相机、光照、材料、几何列出局限，第 44 页是阅读单 | 重点看第 42 页。若加积分演示，注意法向 z 分量接近零和梯度不可积会放大误差。主评测停在法向。 |
| [10.20，第 7–14 页](../output/pdf/2026.10.20_课件还原.pdf#page=7) · [第 15–21 页](../output/pdf/2026.10.20_课件还原.pdf#page=15) | 噪声、异常点、缺失数据，残差定义、正规方程、总体最小二乘及似然 | 已知光向时先最小化亮度方向的误差。按第 14 页建议用 `lstsq`。光向也有误差时属于另一种问题。 |
| **[10.20，第 22–29 页](../output/pdf/2026.10.20_课件还原.pdf#page=22)** | 单个异常值对平方损失的影响。[第 25 页](../output/pdf/2026.10.20_课件还原.pdf#page=25)给出饱和型鲁棒损失，第 26–28 页对比尺度，第 29 页讲初始化和中位数 | 第 4 节把该损失推为 Geman–McClure 的 IRLS 权重。权重推导、数值下限和停止条件是项目设计。 |
| [10.20，第 30–47 页](../output/pdf/2026.10.20_课件还原.pdf#page=30) | RANSAC 的最小样本、内点阈值、迭代次数、再拟合与局限 | 可选对照。每次至少选三条线性独立的光向，排除近退化组合，按亮度残差找内点再拟合。 |

### 辅助知识与可选扩展

| 课件 | 关联 |
|---|---|
| [09.17，第 10–12 页](../output/pdf/2026.09.17_课件还原.pdf#page=10) · [11.12，第 11–15、37–41 页](../output/pdf/2026.11.12_课件还原.pdf#page=37) · [11.26，第 8–10 页](../output/pdf/2026.11.26_课件还原.pdf#page=8) | 投影、坐标变换、双目对应。多视几何换视角求位置，光度立体固定几何换光求法向。对向量统一旋转坐标系，不加平移。 |
| [09.24，第 84–85 页](../output/pdf/2026.09.24_课件还原.pdf#page=84) · [09.29，第 6–10、13–18 页](../output/pdf/2026.09.29_课件还原.pdf#page=13) | 白平衡、颜色空间、去马赛克、伽马。先校正 RGB 再线性合成亮度，显示用的色调映射与拟合用数据分离。 |
| [09.29，第 61–68 页](../output/pdf/2026.09.29_课件还原.pdf#page=61) | 中值对极端值的稳定性。此处沿同一像素的光源维度统计，空间中值滤波会改变相邻法向边界。 |
| [10.13，第 10–16 页](../output/pdf/2026.10.13_课件还原.pdf#page=10) · [11.12，第 48–51 页](../output/pdf/2026.11.12_课件还原.pdf#page=48) | 可借角点二阶矩阵的特征值理解方向约束。这里检查光照矩阵的奇异值。相机 DLT 讲的是齐次约束，光度系统有已知亮度右端项。 |
| [10.15，第 39–48 页](../output/pdf/2026.10.15_课件还原.pdf#page=39) · [10.22，第 23–30 页](../output/pdf/2026.10.22_课件还原.pdf#page=23) | 从拟合到模型选择。阈值、尺度等应预先固定，或在独立物体上选择。同一物体拆像素会泄漏材质和几何信息。 |
| [11.03，第 5–7、27–32 页](../output/pdf/2026.11.03_课件还原.pdf#page=27) · [12.01，第 85–86 页](../output/pdf/2026.12.01_课件还原.pdf#page=85) · [12.03，第 6–9 页](../output/pdf/2026.12.03_课件还原.pdf#page=6) | 可选 PS-FCN 的背景。卷积共享参数、感受野、池化与稠密输出。PS-FCN 还跨多张输入的特征做对称聚合，每个像素回归三维单位向量。 |

<a id="data"></a>
## 3　用哪份数据，怎样知道读对了

### 3.1　先取原版单视角主包

- [DiLiGenT 官方说明](https://sites.google.com/site/photometricstereodata/single) · [主包 DiLiGenT.zip，官网标注 850 MB](https://drive.google.com/open?id=1EgC3x8daOWL4uQmc6c4nXVe4mdAMJVfg) · [官方基准表](https://sites.google.com/site/photometricstereodata/single/summary-of-benchmarking-results) · [数据集论文](https://doi.org/10.1109/TPAMI.2018.2799222)。官网要求使用数据或评测结果时引用期刊版。
- 主包 `pmsData/` 含 **10 个物体，每个 96 张 16 位 PNG，宽 612、高 512**。论文 §3 描述原始采集分辨率 2448 × 2048，线性响应相机、每个光向多曝光合成 HDR。实现以发布的 PNG 尺寸为准。不要因后缀是 PNG 就再次作伽马逆变换。
- `DiLiGenT_Test.zip` 是另一个视角的 9 个物体，未公开真值法向。另有[多视角版](https://sites.google.com/site/photometricstereodata/mv)和 [DiLiGenT10²、DiLiGenT-Π 等系列](https://photometricstereo.github.io/)，不能混入同一张原版基准表。若未来要分别控制形状和材质，可看 10 种形状 × 10 种材质的 DiLiGenT10²。
- 官方说明还列出 `sampleCodeBaseline/`（载入和简单 LS）、`sampleCodeEvalNormal/`（角度统计和箱线图）及已有估计 `estNormalNonLambert/`、`estNormalUncalib/`。先对照前两项确认口径。下述包内结构来自官网，未下载整包执行 MATLAB。

### 3.2　每个物体的读取顺序

| 文件或环节 | 要做的检查 |
|---|---|
| `filenames.txt` | 按清单逐行读图，验证文件数和唯一性。避免枚举所有 PNG 时把掩膜和真值可视化也读进来。抽样、排序、删行时保留图像、光向和光强的一一对应。 |
| `light_directions.txt` | 每盏灯一个单位向量，组成 `L ∈ ℝ^(K×3)`。官网同时写了 3×96 和每行三元组，按实际形状核对，仅在需要时转置。检查行范数、秩和奇异值。 |
| `light_intensities.txt` | 每盏灯三个 RGB 强度，确认有限且为正。用 [OpenCV 保留原位深](https://github.com/opencv/opencv/blob/4.x/modules/imgcodecs/include/opencv2/imgcodecs.hpp#L65-L76)（`IMREAD_UNCHANGED`），检查 `uint16`，BGR 转 RGB 后转浮点。对灯 i、通道 c 计算 `Jᵢ,c = (PNGᵢ,c / 65535) / Eᵢ,c`，然后才按固定规则合成亮度。 |
| 灰度、曝光与裁剪 | 可先取线性 RGB 的算术平均，记录系数。若要精确复现官方 LS，先查其示例的通道处理。避免各图独立拉伸、直方图均衡或校正后强制裁到 [0,1]。真正的传感器截断需在原始值域判断。公共尺度只改变 `g` 长度，逐灯缩放会改变方向。 |
| `mask.png` | 用前景掩膜限定求解和评测。预先固定评测域，并统一剔除非有限或零长度的无效真值，记录数量。避免让失败多的方法通过少评像素获益。 |
| `Normal_gt.mat` | 用 [SciPy loadmat](https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.loadmat.html) 查看键。公开加载器使用 `Normal_gt`，检查为 `H×W×3`。`Normal_gt.png` 是颜色参考图。评测物体的真值只用于评估与事后分析。 |
| 坐标系 | [公开加载器的坐标说明](https://github.com/junxuan-li/Neural-Reflectance-PS/blob/a0e389657c80e61eb0348bc72e09ad01d16bab78/load_diligent.py#L7-L83)记录原生 x 向右、y 向上、z 向屏幕外。保留原生光向和法向。图像行号向下递增不意味着只翻转一个向量分量。用 Ball 中心与四周的方向先做检查。 |

**数据版本陷阱**　[CNN-PS 作者的说明](https://github.com/satoshi-ikehata/CNN-PS-ECCV2018#important-notice-about-diligent-datasets) 报告 `bearPNG` 的前 20 张存在问题。建议主表保留原始 96 灯，附表单独给出 Bear 的第 21–96 张（零基 `[20:96]`，76 灯），同时切图像、光向和光强。该说明另提到 Harvest 的 `normal.txt` 上下翻转，不能据此翻转本项目的 `Normal_gt.mat`。记录实际包版本与排除规则。

### 3.3　公开 LS 数值只作复核

下表取自[官网 Main dataset 的 BASELINE](https://sites.google.com/site/photometricstereodata/single/summary-of-benchmarking-results)，并与 [PS-FCN 表 2 的 L2 行](https://openaccess.thecvf.com/content_ECCV_2018/papers/Guanying_Chen_PS-FCN_A_Flexible_ECCV_2018_paper.pdf#page=12)核对。第二列是**文献平均角误差**，第三列结合 [Shi 等，图 1、§4.1](https://idm.pku.edu.cn/__local/7/51/4C/D0E6C9A6028427962FBBD253309_82B88488_A66D87.pdf?e=.pdf#page=6) 提出观察重点。没有在此填入团队实测成绩。

| 物体 | LS（°） | 最值得观察的区域或现象 |
|---|---:|---|
| Ball | 4.10 | 球面方向容易检查，有局部尖锐高光。先验证符号、坐标轴和掩膜。 |
| Cat | 8.41 | 以漫反射为主，检查截尾会不会丢掉本来可靠的观测。 |
| Pot1 | 8.89 | 粗糙表面和局部细节，可与 Pot2 对读。 |
| Bear | 8.39 | 宽而柔和的反射，另做前 20 帧敏感性检查。 |
| Pot2 | 14.65 | 材质变化和宽高光，简单删最亮几张可能不够。 |
| Buddha | 14.92 | 复杂形状及柔和高光，检查褶皱和遮挡边界。 |
| Goblet | 18.50 | 空间变化的材质，比较逐像素排序与全局阈值。 |
| Reading | 19.80 | 局部尖峰高光、复杂几何。适合展示遮挡导致的误差。 |
| Cow | 25.60 | 金属漆反射，检查大量观测偏离漫反射时的失效。 |
| Harvest | 30.62 | 凹陷、遮挡、互反射与多种材料共存。适合展示局限。 |
| **物体等权平均** | **15.39** | 以上已舍入的十个值平均为 15.388°。不要混用像素加权均值。 |

若整体偏差很大，依次核查图像与光向行号、RGB 光强顺序、位深、真值坐标、掩膜、角度单位。若差异集中在少数物体，再核对图像版本、删灯和通道处理。不要通过搜索真值误差最小的轴翻转来选择坐标系。

<a id="methods"></a>
## 4　从成像模型到三个可比较的求解器

### 4.1　先区分物理原因和可观察的信号

以下省略像素位置。令 `ℓᵢ` 为从表面指向灯的单位向量，`n` 为朝外单位法向，`ρ` 为有效漫反射系数，`vᵢ` 表示通往光源的路径可见性。在校正光强后，可用下式解释偏离理想模型的来源。

```text
yᵢ ≈ vᵢ ρ max(0, ℓᵢᵀ n) + 镜面项ᵢ + 间接光ᵢ + 噪声ᵢ
```

| 现象 | 形成机制 | 为什么只看明暗会误判 |
|---|---|---|
| 附着阴影（自阴影） | 表面背向灯，`ℓᵢᵀ n ≤ 0`，直接漫反射被截为零。 | 线性预测此时可能为负。实测零相对负预测会出现**正残差**。 |
| 投射阴影 | 即使正对灯，通路也可能被别处挡住，`vᵢ = 0`。 | 深色材质、掠射角和低信噪比同样会暗。间接光可能把阴影填亮。 |
| 镜面高光 | 入射方向、视向、粗糙度和反射性质共同决定。 | 正对灯的漫反射也很亮。宽反射瓣可能影响许多帧，高光无需达到饱和。 |
| 其它失配 | 互反射、非线性相机响应、不同曝光、配准和光向误差。 | 鲁棒回归只降低与当前模型不一致的样本影响，无法保证找出物理原因。 |

### 4.2　A · 逐像素普通最小二乘（LS / L2）

把理想、可见且正面受光的模型延伸到全部选定观测，作为比较基线。`L` 的每行是 `ℓᵢᵀ`，`y` 长度为 K。求 `g = ρn`。

```text
ĝ = argmin_g ‖Lg − y‖₂²
ρ̂ = ‖ĝ‖₂               n̂ = ĝ / ρ̂
rᵢ = yᵢ − ℓᵢᵀ ĝ
```

用 [numpy.linalg.lstsq](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html) 求解并取返回的秩和奇异值，避免显式求逆。相同灯组的所有像素可一次求解，右端矩阵形状为 `K×前景像素数`。残差要自己算，`lstsq` 返回的残差统计在恰定或秩亏时可能为空。拟合过程中保留 `g` 的幅值，最后才归一化。

**误差从何而来**　满列秩且 `y = Lg + e` 时有 `ĝ − g = L⁺e`。大偏差会拉动平方损失，较小的最小奇异值会进一步放大某些方向的扰动。法向一阶误差约为 `(I − nnᵀ)L⁺e / ρ`。这解释了为什么相同强度误差对暗材料和方向集中的光照更危险，也说明亮度残差小未必意味着角误差小。

### 4.3　B · 逐像素亮度截尾后再做 LS

对每个像素在**当前 K 盏灯内**按校正亮度升序排序，去掉两端观测，并同步选择 `L` 的对应行。建议用稳定排序，并列亮度用原灯号决胜。不要先用完整 96 帧决定少灯实验的保留集合。

- 以 `q = 0、0.10、0.20、0.30、0.40` 控制每端删去的比例。建议明确取整为 `b = floor(qK)`，保留零基有序位置 `[b, K−b)`，共 `K−2b` 条。q 为零应在数值精度内复现 A。这是团队可复现的取整约定。
- 论文的 (20%, 80%)、(40%, 60%) 是**排序位置**。例如 q 为 0.40 时，96 灯留 20，12 灯留 4，8 灯仅留 2。少灯时取整会改变实际保留比例，需同时画出保留数。
- 分别只删暗端、只删亮端、两端都删，有助于解释收益来源。另设同数量随机删除的对照。若用绝对值过滤饱和或极暗值，另报阈值所在值域和删除率。

### 4.4　C · 逐像素迭代重加权最小二乘（IRLS）

**与课件直接对应的版本**　10 月 20 日第 25 页使用 `φ(r) = r² / (σ² + r²)`。按 `w ∝ φ′(r)/r` 推导，并将零残差权重归一为 1，可得 Geman–McClure 权重 `w = [1 + (r/σ)²]⁻²`。残差的绝对值越大，权重越小。该损失非凸，尺度过小或初值很差时可能收敛到差解。

以下是一组可复现的初始设置，未用真实图像调优。对每个像素从 A 开始，用初始残差估计尺度，固定尺度更便于区分权重与尺度更新的作用。

```text
g ← LS(L, y)
r ← y − Lg
s ← max(1.4826 × median(abs(r − median(r))), s_min)
σ ← 2.5 × s
重复至多 10 次
    r ← y − Lg
    w ← (1 + (r / σ)²)⁻²
    B_w ← sqrt(w)[:, None] × L        # 按行缩放
    b ← sqrt(w) × y
    检查加权矩阵 B_w 的秩和条件数，若失败则记录并回退
    g_new ← LS(B_w, b)
    change ← ‖g_new − g‖₂ / max(‖g‖₂, ε)
    g ← g_new
    若 change < 10⁻⁴ 则停止
输出单位法向、迭代次数、权重和失败标记
```

- 加权目标是 `Σ wᵢ rᵢ²`。应给方程两边乘 **√w**。直接乘 w 会把目标中的权重平方。近似正态噪声下的尺度换算见 [SciPy MAD](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.median_abs_deviation.html)。`s_min` 应与校正后亮度同量纲，可由合成噪声或开发样本确定，并报告其数值。`ε` 仅处理数值除零。
- 可选更保守的 [Huber 权重](https://www.statsmodels.org/stable/generated/statsmodels.robust.norms.HuberT.weights.html) 为 `u = r/s`，当 `abs(u) ≤ c` 取 1，否则取 `c/abs(u)`，可从 `c = 1.345` 开始。Geman–McClure、Huber、L1 都可用 IRLS，损失各异。建议先做与课件一致的版本。
- **公平的失败处理**　若截尾或加权后有效行少于 3、秩不足 3、条件数超出预先声明的界限或求得近零向量，回退到当前 K 灯的 A，并标明回退。若 A 也无法求解，保留失败标记。主表说明统一的失败处理口径，并单列直接求解成功的比例。

**三灯是边界检验。** K = 3 且 L 可逆时，任意 y 都有唯一零残差解。各行权重均为正时，加权最小二乘仍给同一个解，删除一条就欠定。此时能求出法向，却没有多余方程来鉴别错误观测。若程序报告同组满秩三灯上纯 IRLS 大幅提升，应优先检查实现和评测掩膜。

<a id="study"></a>
## 5　能区分原因的实验

### 5.1　先检查光向，再处理图像

**光向条件数自检**　从 [PS-FCN 的 96 行光向](https://github.com/guanyingc/PS-FCN/blob/00cc18f222ed88cbf0df0a6935c66c60f5ddbf03/datasets/util.py#L25-L127) 读取数值，逐行单位化，用 NumPy 2.5.4 的 float64 计算 [二范数条件数](https://numpy.org/doc/stable/reference/generated/numpy.linalg.cond.html) `κ₂(L) = σ_max / σ_min`。下面只描述该表中的方向几何，未使用任何物体的照片或真值。实际实验请用主包内的光向文件复核顺序。

| K | 按该表顺序取前 K 行 | 随机 K 行的中位数 | 随机第 10–90 百分位 |
|---:|---:|---:|---:|
| 3 | 126288.51 | 10.27 | 4.06–48.40 |
| 8 | 45558.32 | 4.04 | 3.18–5.89 |
| 12 | 17.19 | 3.70 | 3.12–4.77 |
| 36 | 6.08 | 3.36 | 3.11–3.67 |
| 72 | 3.32 | 3.29 | 3.18–3.41 |
| 96 | 3.27 | 3.27 | 3.27–3.27 |

前 8 行的 x 分量只从约 −0.061 变到 −0.033，方向几乎在同一过原点的平面内。直接取文件前 K 张会把顺序引起的病态误当作少灯效应。条件数反映最坏方向上的敏感性，无法单独预测照片上的角误差。以下几行可复核表中随机统计，`L` 使用上方链接中的原始 96×3 数值。

```python
import numpy as np

L = np.asarray(L, dtype=np.float64)
L = L / np.linalg.norm(L, axis=1, keepdims=True)
rng = np.random.default_rng(172)
perms = np.stack([rng.permutation(96) for _ in range(1000)])
for k in (3, 8, 12, 36, 72, 96):
    conds = np.linalg.cond(L[perms[:, :k]])
    print(k, np.linalg.cond(L[:k]), np.percentile(conds, [10, 50, 90]))
```

### 5.2　一个可复算的单像素例子

以下是**本次构造并计算的合成自检**，用来验证公式、角度和排序索引。只用一个法向和一组灯，不能据此给算法排名或预报真实数据上的收益。

1. 取上面第一次随机排列的前 12 行。以 1 起算，行号依次为 `44, 46, 14, 83, 18, 70, 85, 13, 34, 68, 71, 20`。记相应矩阵为 S。设 `n=(0,0,1)`、`ρ=1`。
2. 令 `yⱼ = Sⱼ·n + 0.005 sin(j)`，j 从 1 到 12，弧度制。以第 1 个观测置 0 模拟遮挡，以第 2 个观测加 0.7 模拟正向尖峰，不截断。每行重新从干净的 y 开始。
3. B 每端删 `floor(0.2×12)=2` 条。C 采用第 4.4 节的固定初始尺度和停止条件，`s_min=0.001`、`ε=10⁻¹²`。用 float64 求解。下表为相对已知法向的角误差，单位为度。

| 输入 | A · LS | B · 截尾 | C · GM-IRLS |
|---|---:|---:|---:|
| 只有小扰动 | 0.42 | 0.05 | 0.45 |
| 只置零第 1 条 | 13.18 | 0.05 | 0.31 |
| 只给第 2 条加尖峰 | 24.11 | 0.24 | 1.34 |
| 两种异常同时出现 | 21.32 | 0.24 | 0.86 |

两种异常同时出现时，LS 的角误差反而小于只有尖峰时的角误差。不同灯对法向的扰动有方向，可能部分抵消。若只取最后一行的前三条观测，在这组灯上三种方法都是约 95.00°，即使此时亮度残差几乎为零。

### 5.3　推荐主实验与消融

下列灯数、重复次数和参数是建议，课程没有指定。先固定方案再查看主结果。

| 要回答的问题 | 控制变量与比较 | 建议输出 |
|---|---|---|
| 96 灯时鲁棒估计挽回多少精度？ | 全 10 物体，A、B、C 共用全部光向、强度校正和掩膜。B 主设置 q=0.2，另报 q=0.4。 | 逐物体 MAE、相对 A 的绝对改善度数、物体等权平均及失败率。 |
| 灯变少时，收益是否消失？ | K 取 96、72、36、24、12、8、6、3。每次随机排列 96 个编号，取同一排列的前 K 个形成嵌套子集。建议先做 10 次，算力允许扩到 30 次，保存种子和实际编号。96 灯只算一次。 | 每个 K 的配对收益曲线，标出零线、重复间离散程度和回退比例。12、36、72 与原论文对齐。 |
| 筛掉异常的价值能否补偿丢掉观测？ | 同一 K 下，增加一个从 K 灯中随机保留与 B **相同数量**的 LS 对照 R，独立于强度。R 和 B 使用相同的退化与回退规则。 | 同时报告 `E_A−E_R` 和 `E_R−E_B`。两项相加正好是 `E_A−E_B`。前者衡量随机缩减的代价或意外收益，后者衡量有选择地删除相对随机删除的增益。 |
| 灯的分布和数量各起什么作用？ | 固定 K=12，对照方向集中、随机、分散三个子集。分散组可从同一随机起点逐步选距已选集合最小夹角最大的灯。完整记录编号。 | 光向散点图，原矩阵与保留后矩阵的最小奇异值、秩、条件数和角误差。 |
| 阴影和高光各自有什么影响？ | 合成球面用已知法向与相同灯组，先做理想漫反射，再分别打开背光截断、外部遮挡、镜面项，最后叠加。真实数据补做只删暗端、只删亮端、两端同删。 | 合成图可按已知异常位置统计。真实图展示典型像素与错误案例，标为暗端、亮端或残差异常的代理分析。 |

**怎样避免误读结果**

- 固定光照子集和前景掩膜，预先声明每种方法的参数。同一像素异常判断只能用当前 K 张图。除非是单独标出的理想上界，不使用真值或未选帧决定剔除对象。
- 把 **掩膜内覆盖率**、**回退到 LS 的比例** 和 **独立求解成功率** 分开。主结果可用带回退的完整流程，另列共同成功像素上的配对 MAE。若连 A 都失败，应报失败数并统一评测域，不可把空向量当成 0°。整组秩亏要记录为失败试次。
- 对 C 记录加权矩阵 `diag(√w)L` 的秩和条件数，并以 `K_eff = (Σw)² / Σ(w²)` 描述权重集中程度。它衡量的是权重分布，不能替代秩检查。对 B 来说全盘回退时与 A 打平不代表成功识别了异常。
- 材质与几何在真实十个物体上同时变化。若没有额外标签，低亮度和大残差都不能当作真实阴影或高光标注。[Shi 等 §4.4，图 4–5](https://idm.pku.edu.cn/__local/7/51/4C/D0E6C9A6028427962FBBD253309_82B88488_A66D87.pdf?e=.pdf#page=10) 使用匹配场景的渲染来分析阴影和互反射。仅凭局部法向和光向点积无法判别远处遮挡物造成的投射阴影。
- 为避免把偶然波动解释为转折，只有当相邻灯数的配对收益稳定变号时才报告转折区间。若波动跨零或不同物体方向相反，直接报告不确定性和差异，避免硬给一个阈值。
- 若用 DiLiGenT 选参，按物体划分开发与评估，保留名单。也可在合成数据固定参数后一次性评估全部物体。用全体真值反复选参数的表应注明探索性分析。

### 5.4　统一误差与汇报口径

令 M 为预先确定的有效前景域。先把预测与真值都归一化，再算每个像素的夹角，最后作算术平均。不要对点积取绝对值，也不要先平均点积再取反余弦。

```text
θ(p) = (180/π) × arccos(clip(n̂(p) · n_gt(p), −1, 1))
E(object, subset, method) = mean_{p∈M} θ(p)
Δ(method) = E(LS) − E(method)           # 同一个物体、同一个灯组，正值表示改善
```

每次先对 10 个物体各自的 Δ 等权平均，再汇总多次抽样的均值和标准差。若展示第 10–90 百分位，图注写明是**抽灯波动**，不代表新物体上的置信区间。可补充逐物体中位数及第 90 百分位角误差，观察均值是否掩盖局部失败。不能把同一灯组的几十万像素视为独立实验次数。

**建议的四张图和一次交互**　第一张并排放原图、真值、三种法向图（显示色 `(n+1)/2`）。第二张用同一色标比较误差热图，并用以零为中心的色标画 `θ_LS−θ_method`。第三张画横轴 K、纵轴 Δ 的曲线。第四张把每个 K 的回退率、条件数或有效观测数放在相邻面板。点击像素可切换原图中的灯，联动显示保留的灯号、亮度、残差和权重。展示色标可以封顶，统计误差保留完整 0–180°。

<a id="reading"></a>
## 6　公开资料与论文导读

### 6.1　最接近项目的已有工作

1. **首读**　Boxin Shi, Zhipeng Mo, Zhe Wu, Dinglong Duan, Sai-Kit Yeung, Ping Tan. *A Benchmark Dataset and Evaluation for Non-Lambertian and Uncalibrated Photometric Stereo*. IEEE TPAMI 41(2), 271–284, 2019。[DOI](https://doi.org/10.1109/TPAMI.2018.2799222) · [北大作者版全文](https://idm.pku.edu.cn/__local/7/51/4C/D0E6C9A6028427962FBBD253309_82B88488_A66D87.pdf?e=.pdf) · [题录](https://pubmed.ncbi.nlm.nih.gov/29993473/)。使用 DiLiGenT 时优先引用此版。
    - §3 和图 1 解释物体反射特性、采集、光强校正和扫描真值。§4.1 图 2 第二排比较亮度排序截尾，区间收窄在许多物体上有益。
    - [§4.3 第 9 页](https://idm.pku.edu.cn/__local/7/51/4C/D0E6C9A6028427962FBBD253309_82B88488_A66D87.pdf?e=.pdf#page=9)和[图 3 第 10 页](https://idm.pku.edu.cn/__local/7/51/4C/D0E6C9A6028427962FBBD253309_82B88488_A66D87.pdf?e=.pdf#page=10)中，A–C 固定 12 灯、增大角跨度，D–F 取偏向一侧的 36 灯，G/H/I 随机取 12/36/72 灯。比较 BASELINE、IW12、GC10 以及两种截尾区间等。角跨度太小、光照偏侧均会增误。最窄截尾在 G 较差，在 I 表现最好。图中每个分布总结的是 **10 个物体各自的平均角误差**。
    - §4.4 图 4–5 分析附着阴影、投射阴影、互反射、法向仰角和最小半角。作者渲染得到的区域标签与本项目在真实照片上的亮度代理应分开说明。
    - [CVPR 2016 早期版](https://openaccess.thecvf.com/content_cvpr_2016/papers/Shi_A_Benchmark_Dataset_CVPR_2016_paper.pdf) 的 §4.1 *A position threshold method* 和图 3 讨论截尾。这两版属于同一研究脉络，图号和作者次序不同。
2. **鲁棒损失与阴影建模**　Yvain Quéau 等，[A Non-Convex Variational Approach to Photometric Stereo under Inaccurate Lighting](https://openaccess.thecvf.com/content_cvpr_2017/papers/Queau_A_Non-Convex_Variational_CVPR_2017_paper.pdf)，CVPR 2017。图 2 对比 Ball 用 10/96 张时剔除极暗灰度的效果。式 (20) 列出多种鲁棒损失。论文单独处理自阴影，用鲁棒估计抵御投射阴影与镜面反射。其完整模型还涉及深度、反照率和光照细化，不能将结果归给单一的 IRLS 权重。
3. **少灯与可见性**　Luca Magri 等，[A Matrix Decomposition Perspective on Calibrated Photometric Stereo](https://fusiello.github.io/papers/iciap17c.pdf)，ICIAP 2017，DOI `10.1007/978-3-319-68560-1_45`。§4 用最小中位数平方估计筛选后再做 IRLS。§5、表 1 和图 4 用 9 灯、10 次试验，图 7 在 Ball 比较随机、分散、密集方向。适合参考如何拆开灯数与分布。
4. **亮度排序的替代方案**　Kevin H. M. Cheng 与 Ajay Kumar，[Revisiting Outlier Rejection Approach for Non-Lambertian Photometric Stereo](https://www4.comp.polyu.edu.hk/~csajaykr/myhome/papers/TIP19b.pdf)，[IEEE TIP 28(3), 1544–1555, 2019](https://doi.org/10.1109/TIP.2018.2875531)。从强度之间的关系判断可靠性，并研究按光度比值方程残差剔除异常。可用于讨论为什么极端排序未必等于异常。

### 6.2　课程原典、综述及传统鲁棒方法

| 资料 | 读它能解决的问题 |
|---|---|
| Robert J. Woodham，[Photometric Method for Determining Surface Orientation from Multiple Images](https://www.cs.ubc.ca/~woodham/papers/Woodham80c.pdf)，[Optical Engineering 19(1), 139–144, 1980](https://doi.org/10.1117/12.7972479) | 原始动机。固定成像几何使图像位置已对应，利用不同入射光下的亮度恢复朝向。注意早期文献的坐标约定。 |
| 9 月 24 日第 44 页推荐的 [Forsyth & Ponce, Computer Vision: A Modern Approach, 2e，目录](https://www.pearson.de/media/muster/toc/toc_9781292014081.pdf#page=4)、[Szeliski, Computer Vision: Algorithms and Applications, 2e，作者站](https://szeliski.org/Book/)、[Berkeley CS180/280A 课程表](https://cal-cs180.github.io/fa24/) | 前者读 §2.1 与 §2.2.4 *Photometric Stereo: Shape from Multiple Shaded Images*，后者读第 2 章成像。Berkeley 课程表检索 *Capturing Light*。 |
| Jens Ackermann 与 Michael Goesele，[A Survey of Photometric Stereo Techniques](http://mesh.brown.edu/3DP-2018/refs/Ackermann-now2015.pdf)，Foundations and Trends in Computer Graphics and Vision，2015 | §2.2–2.4 查朗伯解、误差来源及基线质量，§5 查未知反射，§6 查显式异常处理和一般偏差。适合定位本项目所属的已标定方法。 |
| Lun Wu 等，[Robust Photometric Stereo via Low-Rank Matrix Completion and Recovery](https://people.eecs.berkeley.edu/~yima/matrix-rank/Files/robust_stereo.pdf)，ACCV 2010 | 把各像素亮度列合并后，理想模型 `Y=LG` 的秩至多为 3。低秩补全和稀疏污染分解能利用跨像素信息，代价是附加假设及计算量。 |
| 吴仑、王涌天、刘越，[《一种鲁棒的基于光度立体视觉的表面重建方法》](https://www.aas.net.cn/fileZDHXB/journal/article/zdhxb/2013/8/PDF/2013-8-1339.pdf)，《自动化学报》39(8)，1339–1348，2013 | 中文阅读。对照 RPCA 的低秩与稀疏项、缺失数据修复和后续表面恢复，区分法向估计误差和积分误差。 |
| Satoshi Ikehata 等，[Robust Photometric Stereo Using Sparse Regression](https://satoshi-ikehata.github.io/SBLPS_cvpr2012.pdf)，CVPR 2012 | 显式建模稀疏污染。实验 3-1、表 1 比较图像数量变化，后续实验分开讨论高光、阴影、噪声。适合解释为什么宽高光破坏稀疏假设。 |

### 6.3　少光源、选灯与学习方法

- **选灯会改变结果。** Ashish Tiwari、Mihirkumar Sutariya、Shanmuganathan Raman，[LIPIDS: Learning-based Illumination Planning in Discretized (Light) Space for Photometric Stereo](https://openaccess.thecvf.com/content/WACV2025/papers/Tiwari_LIPIDS_Learning-Based_Illumination_Planning_in_Discretized_Light_Space_for_Photometric_WACV_2025_paper.pdf)，WACV 2025，[§4.1 表 1](https://arxiv.org/html/2409.02716v1#S4.T1)。同为 DiLiGenT、10 盏灯和 LS，DC、TK、ReLeaPS、LIPIDS 四种选灯方式分别为 15.74°、15.28°、16.08°、15.13°，相差可达 0.95°。该表全灯 LS 为 14.67°，与官网 15.39° 有差异。只作论文内比较，差异原因未核定。
- **联合选灯和法向预测。** Junxuan Li 等，[Learning to Minify Photometric Stereo](https://openaccess.thecvf.com/content_CVPR_2019/papers/Li_Learning_to_Minify_Photometric_Stereo_CVPR_2019_paper.pdf)，CVPR 2019。图 2 与 §6.3 可用于区分阴影类型和少图像实验。若同时更换灯组与估计器，不能把全部提升算到估计器上。
- **连续照明规划。** Jun Hoong Chan 等，[COIL-PS: Continuous and Online Illumination Planning for Photometric Stereo](https://opg.optica.org/oe/fulltext.cfm?uri=oe-34-6-9906)，Optics Express 34，9906–9924，2026。[北大中文摘要](https://idm.pku.edu.cn/papers/2026_chenjunhongbiyelunwenzhaiyao.pdf)也讨论有限预算下的主动选灯。注意论文式 (8) 和 §4，连续方向通过软插值构造半真实评测，与直接选取原始帧不同。
- **截图指定的可选对照。** Guanying Chen、Kai Han、Kwan-Yee K. Wong，[PS-FCN: A Flexible Learning Framework for Photometric Stereo](https://openaccess.thecvf.com/content_ECCV_2018/papers/Guanying_Chen_PS-FCN_A_Flexible_ECCV_2018_paper.pdf)，ECCV 2018。图像及光向经共享特征提取，再跨灯聚合并回归法向。第 12 页表 2 的 B+S+32 模型在原版主集用 96 张得到 8.39°，16 张为 100 次随机试验的均值 9.37°。单次运行不能复现后者的统计口径。
- **另一种输入表示。** Satoshi Ikehata，[CNN-PS: CNN-Based Photometric Stereo for General Non-Convex Surfaces](https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Ikehata_CNN-PS_CNN-based_Photometric_ECCV_2018_paper.pdf)，ECCV 2018。把一个像素的观测按光向投到二维图上，可借用这种表示可视化哪些方向被删除。
- **学习方法综述。** Yakun Ju 等，[Deep Learning Methods for Calibrated Photometric Stereo and Beyond](https://arxiv.org/pdf/2212.08414)，[IEEE TPAMI 46(11), 7154–7172, 2024](https://pubmed.ncbi.nlm.nih.gov/38607717/)。图 2 及 §3–5 从输入组织、监督和网络结构梳理方法，可用来说明传统逐像素估计和学习空间先验的区别。

<a id="code"></a>
## 7　开源项目读哪些文件

优先看前两项的求解器，再看 PS-FCN 的数据和评测。核心源码链接固定到检查时的提交，便于按行复核。数据和模型权重的使用条件要单独核对。

### 7.1　[RobustPhotometricStereo](https://github.com/yasumat/RobustPhotometricStereo) · Python · 传统方法

- [rps.py，第 131–166 行](https://github.com/yasumat/RobustPhotometricStereo/blob/f03aa95b57e746a7d31df76b1c0fa0a83584a3c1/rps.py#L131-L166) 对照 L2 批量求解与逐像素 L1。[rpsnumerics.py，第 24–42 行](https://github.com/yasumat/RobustPhotometricStereo/blob/f03aa95b57e746a7d31df76b1c0fa0a83584a3c1/rpsnumerics.py#L24-L42) 展示 L1 迭代加权，两边左乘的因子约为 `1/√abs(r)`，与本项目的 GM 权重不同。仓库还实现稀疏贝叶斯回归和 RPCA。
- [psutil.py，第 53–76 行](https://github.com/yasumat/RobustPhotometricStereo/blob/f03aa95b57e746a7d31df76b1c0fa0a83584a3c1/psutil.py#L53-L76) 按扩展名枚举，默认读图并取通道均值。用于原始主包时需另写数据适配。README 声明 GNU GPL。

### 7.2　[robust_ps](https://github.com/yqueau/robust_ps) · MATLAB · 鲁棒损失与阴影

- [robust_ps_V2.m，第 497–525 行](https://github.com/yqueau/robust_ps/blob/47b31ae1c2c292ff1420da7e21ba90c07f014f42/Toolbox/robust_ps_V2.m#L497-L525) 把损失函数与权重成对给出。查 `GM` 分支可直接核对第 4.4 节，另有 Cauchy、Tukey 等和 `max(0,x)` 自阴影处理。
- [set_parameters.m，第 15–21 行](https://github.com/yqueau/robust_ps/blob/47b31ae1c2c292ff1420da7e21ba90c07f014f42/set_parameters.m#L15-L21) 中按全局最大值乘 0.01、0.99 的设定是注释示例，和逐像素百分位以及论文图 2 的暗部规则都不同。完整方法是变分优化。[GPLv3 许可](https://github.com/yqueau/robust_ps/blob/47b31ae1c2c292ff1420da7e21ba90c07f014f42/LICENSE)。

### 7.3　[PS-FCN 作者主页](https://guanyingc.github.io/PS-FCN/) · [PyTorch 实现](https://github.com/guanyingc/PS-FCN) · 可选外部参照

- [README 的测试设置](https://github.com/guanyingc/PS-FCN/blob/00cc18f222ed88cbf0df0a6935c66c60f5ddbf03/README.md#L28-L53) 使用已标定的 `PS-FCN_B_S_32.pth.tar`。训练输入数 32 与测试灯数是两个概念。`UPS-FCN` 面向未知光向。记录实际权重和预处理设置。[代码许可 MIT](https://github.com/guanyingc/PS-FCN/blob/00cc18f222ed88cbf0df0a6935c66c60f5ddbf03/LICENSE.txt)。
- [DiLiGenT_main.py，第 20–76 行](https://github.com/guanyingc/PS-FCN/blob/00cc18f222ed88cbf0df0a6935c66c60f5ddbf03/datasets/DiLiGenT_main.py#L20-L76) 按物体编号设随机种子再抽帧，读取 `Normal_gt` 并做 RGB 光强校正。核对其数据组织和 `/255` 所对应的实际解码位深。若加入本组对照，要显式传入同一份灯号，再按模型的输入要求缩放。
- [模型融合](https://github.com/guanyingc/PS-FCN/blob/00cc18f222ed88cbf0df0a6935c66c60f5ddbf03/models/PS_FCN_run.py#L71-L93)可用于解释跨输入特征的最大池化。[eval_utils.py，第 4–15 行](https://github.com/guanyingc/PS-FCN/blob/00cc18f222ed88cbf0df0a6935c66c60f5ddbf03/utils/eval_utils.py#L4-L15)可用于核对点积裁剪、反余弦、度数和掩膜。学习方法使用外部训练数据和空间上下文，和逐像素算法分栏报告。

### 7.4　进一步查阅

- [CNN-PS-ECCV2018](https://github.com/satoshi-ikehata/CNN-PS-ECCV2018) 可参考光向观测图和 Bear、Harvest 的版本提示。[Neural-Reflectance-PS 数据加载器](https://github.com/junxuan-li/Neural-Reflectance-PS/blob/a0e389657c80e61eb0348bc72e09ad01d16bab78/load_diligent.py#L7-L83) 展示另一套坐标系怎样同时变换法向和光向。
- [LIPIDS](https://github.com/MihirSutariya/LIPIDS) 提供训练和选择离散方向的实现。`get_configs.py` 依赖训练后的模型。若只想隔离选灯因素，先做第 5.3 节的固定几何策略即可。

---

**资料和实验的边界**　按“光度立体 / 阴影 / 高光 / 非朗伯 / 鲁棒估计 / 少光源”及 *calibrated photometric stereo, outlier rejection, position threshold, IRLS, lighting distribution, illumination planning* 等中英文组合检索。优先核对课程原页、作者和数据集网站、正式论文及公开源码，题录用 Crossref、PubMed 和论文索引交叉检查。部分出版页可能触发访问验证，可优先使用作者全文或对应中文资料。文中的条件数与单像素例子为本次独立数值检查。未运行外部仓库、下载预训练权重或实测 DiLiGenT 图像。后续报告请把自测结果、复现实验和他人论文数值明确分栏。
