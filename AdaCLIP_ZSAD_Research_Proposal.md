# 基于 AdaCLIP 的零样本视觉异常检测（ZSAD）小论文研究方案与实验执行指南

> **文档定位与范围**：面向已跑通 `AdaCLIP` 训练与测试流程、具备双卡 NVIDIA A10（2 × 24 GB）算力、准备开展方法改进与小论文验证的研究者。本文档不做泛泛的文献综述，而是按「文献与代码核验 → 真实病灶定位 → 候选路线比选 → 主推方案 `PeerCal-AdaCLIP` 完整设计 → 最小可证伪实验与代码改法」的闭环组织，确保看完即可直接修改代码并启动首轮验证。
>
> **材料与证据口径（整理日期：`2026-11-28`）**：
> - **【论文事实】**：源自本次上传 `paper.7z` 内全部 22 篇 PDF 原文核对结果，以及 `2026-11-28` 联网补充检索的 2025–2026 年相关论文原文/公开页。
> - **【代码实际行为】**：源自 `caoyunkang/AdaCLIP` 官方仓库（`main` 分支，`2026-11-28` 获取）全部源文件的逐行核查；凡论文叙述与官方代码不一致处，均在 §1.2 单独列出。
> - **【数值推演】**：基于真实张量维度（$518 \times 518$ 分辨率、$37 \times 37 = 1369$ 个补丁、FP16 半精度）给出的可复算数学示例，不冒充实测指标。
> - **【研究假设】**：本文提出的新机制预期行为与待验证推断，成败以 §5 的 Go / No-Go 实验判据为准。
>
> **重点阅读建议**：动手改代码前请先精读 **§1.2（AdaCLIP 论文与官方代码的 6 处关键分叉及隐患）**、**§4（主推方案 `PeerCal-AdaCLIP` 数据流、公式与代码定位）** 和 **§5（两阶段最小可证伪验证实验）**。

---

## 目录

- **A. 材料清点与代码底账**
  - §1 材料清点、原文年份纠偏与 AdaCLIP 代码核查底账
- **B. 文献机会与方向比选（对应第一步、第二步）**
  - §2 研究机会梳理：22 篇附件方法对照与真实研究空位
  - §3 三个实质不同的候选研究方向对比（均跳出门控与局部复检路线）
- **C. 主推方案完整技术设计（对应第三步）**
  - §4 主推方案展开：`PeerCal-AdaCLIP`（图内非局部同伴残差校准与免聚类可微聚焦）
- **D. 实验验证与落地执行（对应第四步）**
  - §5 最小可证伪验证实验设计（含零重训探针、无泄漏划分、消融对照与测速规范）
  - §6 动手前待确认的三个问题与最终执行建议

---

## §1 材料清点、原文年份纠偏与 AdaCLIP 代码核查底账

### 1.1 已读取、无法读取与缺失材料清单

1. **已成功读取的附件论文（共 22 篇 PDF，0 篇读取失败）**：
   附件中多篇 PDF 的文献管理软件导出文件名年份与原文真实发表年份/会议存在偏差，经逐篇核对原文页眉、页脚与版权声明后，准确清单如下：
   - **核心 CLIP-ZSAD / 少样本 VLM-AD 方法（13 篇）**：
     1. `WinCLIP`：Jeong et al., *WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation*, **CVPR 2023** (`arXiv:2303.14814`)。
     2. `AnomalyCLIP`：Zhou et al., *AnomalyCLIP: Object-agnostic Prompt Learning for Zero-shot Anomaly Detection*（文件名标 `2026`，原文页眉确认为 **ICLR 2024**, `arXiv:2310.18961`）。
     3. `MVFA-AD`：Huang et al., *Adapting Visual-Language Models for Generalizable Anomaly Detection in Medical Images*, **CVPR 2024** (`arXiv:2403.12570`)。
     4. `VCP-CLIP`：Qu et al., *VCP-CLIP: A visual context prompting model for zero-shot anomaly segmentation*, **ECCV 2024** (`arXiv:2407.12276`)。
     5. `AdaCLIP`：Cao et al., *AdaCLIP: Adapting CLIP with Hybrid Learnable Prompts for Zero-Shot Anomaly Detection*（文件名标 `2025`，系 LNCS 出版卷年份，实际发表于 **ECCV 2024**, `arXiv:2407.15795`，含正文与附录共 41 页）。
     6. `AA-CLIP`：Ma et al., *AA-CLIP: Enhancing Zero-Shot Anomaly Detection via Anomaly-Aware CLIP*, **CVPR 2025** (`arXiv:2503.06661`)。
     7. `FAPrompt`：Zhu et al., *Fine-grained Abnormality Prompt Learning for Zero-shot Anomaly Detection*, **ICCV 2025** (`arXiv:2410.10289`)。
     8. `GenCLIP`：Kim et al., *GenCLIP: Generalizing CLIP Prompts for Zero-shot Anomaly Detection*, 预印本 **2025-04** (`arXiv:2504.14919`)。
     9. `StackCLIP`：Hou et al., *StackCLIP: Clustering-Driven Stacked Prompt in Zero-Shot Industrial Anomaly Detection*, 预印本 **2025-07** (`arXiv:2506.23577`)。
     10. `PromptMoE`：Shao et al., *PromptMoE: Generalizable Zero-Shot Anomaly Detection via Visually-Guided Prompt Mixtures*（文件名标 `2025`，原文版权页确认为 **AAAI 2026**, `arXiv:2511.18116`）。
     11. `HiPL`：Wei et al., *Exploring High-order-aware Prompt Learning for Zero-shot Anomaly Detection*, **AAAI 2026**（原文页脚 `AAAI-26`, pp. 10566–10574）。
     12. `CoPS`：Chen et al., *CoPS: Conditional Prompt Synthesis for Zero-Shot Anomaly Detection*（文件名标 `2025`，原文为 **2026-04** 更新预印本 `arXiv:2508.03447v2`）。
     13. `MoECLIP`：Park et al., *MoECLIP: Patch-Specialized Experts for Zero-shot Anomaly Detection*, 预印本 **2026-03** (`arXiv:2603.03101v2`)。
   - **跨范式或外围相关论文（9 篇）**：
     14. `RAID`：Cai et al., *RAID: Retrieval-Augmented Anomaly Detection*, 预印本 **2026-02** (`arXiv:2602.19611`)，面向需正常模板库的全样本/少样本/多数据集 UAD。
     15. `Anomagic`：Jiang et al., *Anomagic: Crossmodal Prompt-driven Zero-shot Anomaly Generation*（文件名标 `2025`，原文版权页确认为 **AAAI 2026**, `arXiv:2511.10020`），面向异常样本合成。
     16. `GLLS`：Deng et al., *Global Logic and Local Search: Dual-Stream Multimodal In-Context Learning for Verifiable Industrial Anomaly Detection*, 预印本 **2026-07** (`arXiv:2607.03817`)。
     17. `IndusAgent`：Tan et al., *IndusAgent: Reinforcing Open-Vocabulary Industrial Anomaly Detection with Agentic Tools*, 预印本 **2026-05** (`arXiv:2605.20682`)。
     18. `MMR-AD / Anomaly-R1`：Yao et al., *MMR-AD: A Large-Scale Multimodal Dataset for Benchmarking General Anomaly Detection with MLLMs*, 预印本 **2026-04** (`arXiv:2604.10971`)。
     19. `RadZero`：Park et al., *RadZero: Similarity-Based Cross-Attention for Explainable Vision-Language Alignment in Chest X-ray*, **NeurIPS 2025** (`arXiv:2504.07416`)。
     20. `Zhao et al.`：*Retrieval-augmented Few-shot Medical Image Segmentation with Foundation Models*, 预印本 **2025-04** (`arXiv:2408.08813v2`)。
     21. `OAIMS`：Xu et al., *You Point, I Learn: Online Adaptation of Interactive Segmentation Models for Handling Distribution Shifts in Medical Imaging*, **ICLR 2026** (`arXiv:2503.06717v4`)。
     22. `MK-UNet`：Rahman & Marculescu, *MK-UNet: Multi-kernel Lightweight CNN for Medical Image Segmentation*, 预印本 **2025-09** (`arXiv:2509.18493`)。

2. **已完整核查的官方代码**：
   `caoyunkang/AdaCLIP` 官方 GitHub 仓库（检索日期 `2026-11-28`），逐文件核对了 `train.py`、`test.py`、`loss.py`、`method/adaclip.py`、`method/trainer.py`、`method/transformer.py`、`method/custom_clip.py`、`dataset/base_dataset.py`、`dataset/mvtec.py` 与 `tools/metrics.py`。

3. **联网补充查重的外部相关工作（检索日期：`2026-11-28`）**：
   - `Bayes-PFL`（Qu et al., **CVPR 2025**, `arXiv:2503.10080`，贝叶斯提示流学习）；
   - `MultiADS`（Sadikaj et al., **ICCV 2025**, `arXiv:2504.06740`，多缺陷类型零样本检测分割）；
   - `AdaptCLIP`（Gao et al., **AAAI 2026**, `arXiv:2505.09926` 及官方仓库 `gaobb/AdaptCLIP`，视觉/文本交替适配与残差上下文）；
   - `DA-CLIP`（Liu et al., **CVPR Findings 2026** Open Access，多文本编码器解耦全局分类与局部分割粒度冲突）；
   - `FB-CLIP`（Hu et al., **CVPR 2026** Open Access，前景-背景软分离与多策略文本特征融合）；
   - `VisualAD`（**CVPR 2026**, `arXiv:2603.07952`，无语言分支纯视觉双 Token ZSAD）；
   - `SCRA-CLIP`（Chen et al., `arXiv:2611.29545`, **2026-11**，vMF 球面原型提示 + 局部 $3\times 3 / 5\times 5$ 邻域均值偏差视觉适配）；
   - `BSR-CLIP`（**ICMR 2026**, DOI `10.1145/3805622.3810675`，推理期低响应分位数标量背景减除）与 `FreqPrompt-AD`（**2026**, 频域引导与全局物体方向投影消除）；
   - 跨测试样本互评分（转导式/批级）路线：`FiSeCLIP`（Bai et al., **ICCVW 2025**）、`PA-CLIP`（`arXiv:2503.01292`）、`ReMem`（Yi et al., **CVPR Findings 2026**）、`DNPR`（*Expert Systems with Applications* **2026**）。

4. **缺失材料与查重未尽边界说明**：
   - 未提供你本地已修改过的实验代码草稿、历史运行日志及此前“门控和局部复检”的具体实现细节；
   - `SCRA-CLIP`（`2026-11` 新预印本）尚未开源代码，仅核对了论文正文公式；个别付费期刊论文（如 `DNPR`）仅核对了公开摘要，未访问闭源实现。因此本文严格基于具体计算过程差异界定创新，绝不使用“首次提出”等绝对化表述。

---

### 1.2 ⚠️ 必看底账：AdaCLIP 论文叙述与官方代码的 6 处关键分叉及隐患

在基于 `AdaCLIP` 做任何改进前，必须先厘清官方代码里真实发生的行为。许多后续论文在复现 `AdaCLIP` 时指标波动大、像素级 `PRO` 异常偏低，根源就在下表这 6 处分叉与隐患中：

| 序号 | 涉及模块 / 环节 | AdaCLIP 论文原文写的（【论文事实】） | 官方仓库实际执行的（【代码实际行为】及精确文件行号） | 对研究与实验的直接影响 |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **目标集选模协议** | 第 5.1 节称仅使用辅助数据集训练，在未见类别上做零样本评估 | `train.py:104-127` 每轮直接在 `args.testing_data`（默认 `visa`）上算 `f1_px` 保存 `_best.pth` | ⚠️ **违背严格 ZSAD 协议**（目标集标签泄漏参与了最优轮次选择），正式实验必须拆出源域内验证集 `Source-Val` |
| **2** | **默认辅助训练集** | 正文第 5.1 节写默认用 `MVTec AD + ClinicDB` 训练 | `README.md:20-22` 勘误与 `train.py:138` 实际默认用 `mvtec + colondb` 训练（且读取的是 `meta_info['test']`，`base_dataset.py:45`） | 与单源域论文（仅用 `MVTec` 或 `VisA` 训练）对比时必须统一训练集口径 |
| **3** | **动态提示前向次数** | 图 2 画为一个独立的冻结提取器接线性层生成动态提示 | `method/adaclip.py:407-416` 先跑满 **1 遍 24 层 ViT-L** 取 `CLS`，`encode_image`（第 419 行）**再跑满第 2 遍 24 层带提示 ViT-L**；每张图还实时重跑 **48 句** 12 层文本编码器（第 151–232 行） | 单图实际执行 **2 次完整 ViT-L + 48 次文本 Transformer**，隐藏计算冗余极大 |
| **4** | **文本提示层第 0 层与覆盖方式** | 第 4.2 节式 (1) 写前 $J$ 层拼接提示 token | `method/adaclip.py:81-88` 在 `indx == 0` 时写 `x = x`，使 `text_prompter.static_prompts[0]` **零梯度死参数**；`1 <= indx < depth` 时用 `suffix = x[1+length:]` **硬覆盖前 $M$ 个真实词 token** | 当调大 `prompting_length > 5` 时直接覆盖类别词甚至 `<EOT>`，导致原文图 5 中增大 $M$ 反而掉点 |
| **5** | **`HSF` 图像级融合模块** | 第 4.6 节写对全图补丁做 KMeans 聚为 $K=20$ 簇，**只选异常分最高的那 1 个簇计算质心** | 原版逻辑在 `adaclip.py:290-332` 被注释掉；实际生效的 `237-288` 行硬取 Top-100 补丁，每张图调 `.detach().cpu().numpy()` 跑 **CPU `sklearn` KMeans**，然后对 **全部 20 个簇质心做等权平均**，再按 `0.2 * clustered + 0.8 * cls` 混合 | **微小缺陷被其余正常簇稀释至约 $1\%$ 权重**；纯正常图仍混入伪高分噪声；每图 CPU 同步阻塞训练推理 |
| **6** | **像素级训练损失与训推聚合** | 第 4.5 节写融合多层异常图后用 `Dice + Focal` 训练 | `trainer.py:108,131-134` 训练令 `aggregation=False` 对 4 层**各自独立 Softmax 算损失**，测试（`adaclip.py:539`）却先平均四层 logit 再 Softmax；且 `loss.py:104` 在正常图（$G=0$）上正通道 `Dice` 梯度趋近 $10^{-8}$ | 训推分布分裂；正常图局部假阳性峰值缺乏有效压制，导致跨数据集像素 **`PRO` 严重崩塌** |

> **一句话记牢**：阅读 `AdaCLIP` 时不能只信论文框图——`HSF` 的等权均值稀释、正常图正通道 `Dice` 梯度消失、以及 `train.py` 的测试集选模逻辑，必须以代码事实为准。

---

## §2 第一步：梳理研究机会

### 2.1 附件中核心 CLIP-ZSAD 方法对照表（13 篇）

| 方法（核实出处） | 解决的核心问题 | 主要改动位置 | 训练监督信号 | 推理额外开销 | 核心局限 | 与 AdaCLIP 的直接关系 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **WinCLIP** (CVPR'23) | 原生 CLIP 缺少异常状态描述与密集对齐能力 | 手工组合提示集成 + 多尺度滑窗视觉提取 | 免训练（`WinCLIP+` 需 $1\sim 4$ 张正常参考图） | 高（多尺度窗口多次前向，约 `389 ms/图`） | 手工模板跨域脆弱，无辅助域特征适配，分割精度低 | AdaCLIP 沿用其正负模板集成与多层级相似度框架 |
| **AnomalyCLIP** (ICLR'24) | 类别词使 CLIP 关注物体语义而非通用异常 | 文本端 `object` 无关提示 + 前 9 层文本深度提示 + 视觉 `V-V` 注意力（DPAM） | 源域图像 `CE` + 像素 `Focal + Dice` | 低（测试期文本嵌入固定可缓存，1 次视觉前向） | 静态单一提示缺乏实例自适应；抹除类别词丢失正常纹理先验 | AdaCLIP 图像级强于它，但在低误报指标 `PRO` 上大幅落后于它 |
| **MVFA-AD** (CVPR'24) | 自然图像 VLM 迁移至医疗多模态存在显著域差距 | 视觉编码器 4 阶段串行瓶颈残差双分支 Adapter | 医疗源域每层独立 `Dice + Focal + BCE` | 低（单遍视觉 + 轻量线性残差，文本缓存） | 依赖固定手工文本锚点，未优化文本空间正负可分性 | 证明多层渐进适配优于孤立线性头，但无实例动态机制 |
| **VCP-CLIP** (ECCV'24) | 手工类别词受隐私限制且跨模态缺乏细粒度交互 | 文本前 `Pre-VCP`（全局 `CLS`）+ `DTP` + 文本后 `Post-VCP`（补丁交叉注意力更新文本） | 双分支像素级 `Focal + Dice`（仅做分割 ZSAS） | 中（每图动态跑文本编码 + 4 层多头交叉注意力，约 `128 ms`） | 无图像级异常分类头；纯正常图仍强行用补丁更新异常文本 | 与 AdaCLIP 同期引入视觉条件提示，但未改视觉主干内部表征 |
| **AdaCLIP** (**基座**, ECCV'24) | 静态提示泛化受限；图像级 `max` 易受局部噪声干扰 | 视觉与文本前 $J=4$ 层静态+全局 `CLS` 动态提示 + 4 层独立投影 + `HSF` | 图像 `Focal` + 4 层各自独立像素 `Focal + 双通道 Dice` | 偏高（2 遍 24 层 ViT + 48 句文本编码 + CPU KMeans） | 绝对打分缺图内正常参照致 `PRO` 低；`HSF` 稀释微小缺陷且锁死 `bs=1` | **本研究基础框架** |
| **AA-CLIP** (CVPR'25) | 原生 CLIP 正负文本高度纠缠，单阶段联调易遗忘类别信息 | 两阶段：先训文本浅层残差 Adapter + 正交损失，再训视觉浅层残差 Adapter | 阶段 1：`BCE+Dice+Focal` + $|\langle T_N,T_A\rangle|^2$；阶段 2：固定文本训视觉 | 低（测试期文本按类缓存，视觉单遍轻量残差） | 完全静态适配，无单图实例上下文自适应能力 | 原文图 7 直接指出 AdaCLIP 一阶段双端联调易致类别信息坍缩 |
| **FAPrompt** (ICCV'25) | 单一粗粒度异常提示难以覆盖多样细粒度缺陷外观 | 共享正常词+多组正交异常后缀（`CAP`）+ 选 Top-$M$ 异常补丁注入先验（`DAP`） | `Focal+Dice` + 正交损失 $\mathcal{L}_{\text{oc}}$ + 正常图先验零化 $\mathcal{L}_{\text{prior}}$ | 中（每图需跑 **2 遍文本编码器**） | 视觉端完全无适配；Top-$M$ 截断不可导 | “正常图异常先验归零”思想值得借鉴，但双遍文本编码限制效率 |
| **GenCLIP** (`arXiv:2504.14919`) | 单靠末层 `CLS` 动态提示易与静态提示纠缠；工业类名含歧义 | 4 层视觉补丁均值生成多层文本提示（`MVP`）+ 双分支推理 + 类名过滤（`CNF`） | 像素级 `Focal + Dice`（推理靠 Top-$N$ 比值算图像分） | 中（每图跑 4 个层专属文本分支 + 1 个通用分支） | `mean(patch)` 抹平空间局部异常，多次文本前向冗余 | 原文表 1 实证复现 AdaCLIP 工业平均 `PRO` 仅 `61.0%`（vs `88.5%`） |
| **StackCLIP** (`arXiv:2506.23577`) | 精确类名易过拟合源类，纯 `object` 丢失材质属性 | 类名聚类堆叠提示（`CSP`）+ 簇专属线性头软路由（`EFA`）+ 堆叠文本正则（`RPL`） | 两阶段：先训簇专属分割线性头，再以 `CE + MSE` 训分类提示 | 中（推理需将测试类名拼入 $n^*$ 个训练簇跑多次文本编码） | 强依赖语义清晰的测试类名，跨模态医疗泛化受限 | 揭示了精确类别模板在训练期的剧烈震荡与过拟合现象 |
| **PromptMoE** (AAAI'26) | 单一静态或单一线性动态提示存在表达瓶颈 | 交叉注意力视觉查询 + 稀疏 MoE 组合正/负专家提示池（`VGMoP`） | `BCE + Dice + Focal` + 负载均衡 $\mathcal{L}_{\text{balance}}$ + 专家解耦 $\mathcal{L}_{\text{decouple}}$ | 中（4 个层级各自做交叉注意力路由并跑文本编码器） | MoE 仅作用于文本端，视觉补丁仍为未校准的绝对余弦匹配 | 原文表 1 复现显示 AdaCLIP 在工业/医疗像素 `PRO` 仅 `38.4% / 9.8%` |
| **HiPL** (AAAI'26) | ViT 自注意力仅建模成对关系，背景冗余干扰提示生成 | 动态超图构建 + 超图语义卷积 + 异构专家提示生成（`MoEPLer`） | 像素 `Focal + Dice` + 图像 `Focal` | 中-高（超图度矩阵传播 + 4 种异构专家网络） | 超图特征最终仍被全局 `mean` 成单向量生成提示，丢失空间位置 | 原文表 1/2/5 直接以 `AdaCLIP + HiPL` 验证替换 DPG，但未改打分与 `HSF` |
| **CoPS** (`arXiv:2508.03447`) | 离散状态词表达不足，稀疏类别标签易子空间过拟合 | 局部交叉注意力提取正/负状态原型（`ESTS`）+ 全局特征 `VAE` 采样类词（`ICTS`）+ 空间掩码（`SAGA`） | 中心损失 $\mathcal{L}_{\text{ESTS}}$ + `VAE ELBO` + `Dice + Focal + BCE` | 偏高（默认采样 $R=10$ 次跑文本编码器，单图 `168 ms`） | **纯正常测试图仍强行提取 $M$ 个“异常原型”注入提示**；采样带来延迟 | 原文图 4 指出 AdaCLIP 异常分数方差大、漏检与前景误报并存 |
| **MoECLIP** (`arXiv:2603.03101`) | 现有视觉 Adapter 对前景、背景、异常所有补丁施加同质变换 | 视觉 `{6,12,18,24}` 层输出接 `LoRA-MoE` + 冻结正交子空间（`FOFS`）+ `ETF` 损失 + 多尺度均值池化（`PAA`） | `Focal + Dice + BCE` + 专家输出等角 `ETF` 损失 + 路由均衡损失 | 低-中（文本可缓存；每层 Top-2 LoRA + 3 尺度窗口） | 局部 `PAA` 均值平滑易模糊极细边缘；未利用同图非局部正常参照校准 | 证明打破补丁同质处理比继续堆叠复杂文本提示生成器更有效 |

### 2.2 附件中外围/跨范式论文协议边界速查（9 篇）

| 论文组别 | 附件具体论文 | 任务与核心依赖 | 为何不能直接套用至本课题（ZSAD 协议与算力红线） | 可吸收的局部启发 |
| :--- | :--- | :--- | :--- | :--- |
| **检索增强模板匹配** | `RAID` (`arXiv:2602.19611`), `Zhao et al.` (`arXiv:2408.08813`) | 检索目标类正常模板（`RAID`）或带掩码支持集（`Zhao` + `SAM 2`）构建匹配代价 | **违反 ZSAD 零目标类参考图/零目标标注协议** | “查询补丁与正常参照求匹配残差”可转化为**单图内部非局部正常同伴参照** |
| **MLLM / Agent 推理** | `GLLS` (`arXiv:2607.03817`), `IndusAgent` (`arXiv:2605.20682`), `MMR-AD / Anomaly-R1` (`arXiv:2604.10971`) | `Qwen2.5/3-VL` (4B–8B) + CoT SFT / GRPO 强化学习 + 工具裁剪或参考正常图对比 | 需 8 卡 4090 级 RL 采样训练，单图推理 `0.8~1.8 s`，且**仅输出文本/粗框，无法生成像素级连续异常图** | 揭示“被动全局感知易把正常反光/商标误判为缺陷，需参照正常基准验证” |
| **上游异常图像合成** | `Anomagic` (AAAI'26) | 基于 `AnomVerse` 微调 `SD v1.5` 修复模型在正常底图上生成缺陷（`1.2 s/图`） | 属于合成数据生成器而非零样本检测器，仍需目标类正常底图 | 提示在源域训练中关注边界精确性与困难样本判别 |
| **跨模态注意力 / 在线交互 / 轻量分割** | `RadZero` (NeurIPS'25), `OAIMS` (ICLR'26), `MK-UNet` (`arXiv:2509.18493`) | `RadZero` 余弦跨模态注意力；`OAIMS` 人工点击在线改权重；`MK-UNet` 纯监督轻量 CNN | `OAIMS` **违反禁止测试时适应（TTA）与人工交互原则**；`MK-UNet` 无零样本能力 | `RadZero` 指出的**“Softmax 注意力在无目标图上仍强制分配总和为 1 的高权重”**直击 `HSF` 在正常图上的痛点 |

### 2.3 研究空位总结

1. **避开高度拥挤的“文本输入端生成器堆叠”赛道**：2025–2026 年围绕文本提示端做 MoE、VAE、贝叶斯流、球面原型、超图的论文已高度密集，继续在文本端加复杂网络不仅易撞车，还会进一步拖慢 `AdaCLIP` 本已偏高的每图文本编码开销。
2. **直击 AdaCLIP 最薄弱的真实短板——“绝对跨模态打分高误报（低 `PRO`）+ 微小缺陷被 `HSF` 稀释”**：`AdaCLIP` 在全阈值 `P-AUROC` 上看似不低（工业 `~90–94%`），但在对低误报率区间（$\mathrm{FPR} \le 0.3$）和细小缺陷等权敏感的 **`P-PRO`**（`PromptMoE` 复现工业 `38.4%`、医疗 `9.8%`；`GenCLIP` 复现工业 `61.0%`）以及微小结构缺陷类（如 `VisA-macaroni2` 像素 `max-F1` `10.2%`、`MPDD-bracket_white` `3.9%`、`MVTec-transistor` 像素 `AUROC` `63.2%`）上显著落后。解决这一对“既要压制正常复杂纹理误报、又要保住微小与大面积异常召回”的矛盾，是最具性价比的小论文切入点。

---

## §3 第二步：三个实质不同的候选方向对比

以下三个候选方向均严格以 `AdaCLIP` 为基座，分别作用于**跨模态相对打分与聚合层**、**多模态混合提示生成计算图**、**多层级视觉注意力与特征融合层**，且**全部跳出了“门控 + 局部裁剪复检”的两阶段思路**。

### 3.1 候选方向一（主推）：图内非局部同伴残差校准与免聚类可微聚焦（`PeerCal-AdaCLIP`）

- **具体问题与证据**：
  1. **绝对打分盲区（【代码实际行为】`method/adaclip.py:515-517`）**：每个补丁仅与图像级文本向量 $[t_N, t_A]$ 做孤立点积 `100.0 * patch_token[layer] @ text_feature`，完全忽略同一张图像内占主导的正常同伴补丁分布。当测试未见类别时，重复性正常结构（如电路板焊盘、螺母边缘、编织纹理、内窥镜黏膜褶皱）易整体落入源域异常半空间，推高背景假阳性率并拉垮 `P-PRO`。
  2. **正常图分割梯度下溢与像素平均稀释（【代码实际行为 + 数值推演】`loss.py:99-106`, `trainer.py:131-134`）**：设分辨率 $518 \times 518 = 268,324$ 像素。当输入正常训练图（真值掩码 $G = \mathbf{0}$）时，`intersection = 0`，正通道 `BinaryDiceLoss(am[:,1], 0)` 恒等于 $1 - \frac{1}{\sum_i p_i + 1}$。即便全图平均预测概率已低至 $\bar{p} = 0.01$（即 $\sum_i p_i \approx 2683$），损失值仍高达 $0.9996$，而对任一像素 $p_i$ 的梯度仅为 $\frac{1}{(2683 + 1)^2} \approx 1.39 \times 10^{-7}$——在 `adaclip.py:570` 的 `@torch.cuda.amp.autocast()`（FP16 最小正规正数 $6.10 \times 10^{-5}$、最小次正规数 $5.96 \times 10^{-8}$）下几乎消失；同时 `FocalLoss` 对全部 $268,324$ 个像素求均匀平均，若正常图上有 $200$ 个高光/边缘像素产生 $0.7$ 的假阳性峰值，其梯度权重被稀释至 $200 / 268324 \approx 0.075\%$。
  3. **`HSF` 微小缺陷稀释与 CPU 阻塞（【代码实际行为 + 数值推演】`adaclip.py:237-288, 520-524`）**：`HSF` 先取硬 Top-100 补丁，每张图在 CPU 上跑 `sklearn.cluster.KMeans(n_clusters=20)`，再对 **20 个簇中心等权平均**，最后按 $\alpha = 0.2$ 与全局 `CLS` 相加。算一笔账：若真实微小缺陷仅占 $4$ 个补丁并聚成 $1$ 个簇，其余 $96$ 个正常边缘/背景补丁聚成 $19$ 个簇，等权平均后真实缺陷簇仅占 `clustered_feature` 的 $1/20 = 5\%$，再乘 $\alpha = 0.2$ 后仅占最终 `cur_image_feature` 约 **$1\%$**！反之对纯正常图，Top-100 仍强行抽出伪高分簇混入全局表征。
- **核心研究假设（【研究假设】）**：
  在单图归纳式零样本设定下，真正的局部异常同时满足“跨模态异常语义倾向”与“图内非局部正常同伴不可解释性”；而未知类别上的重复性正常纹理/部件及整图域偏移虽然会抬高绝对跨模态对数几率，却能在同图**非局部空间位置**找到高相似正常同伴并在正负文本判别轴上相互抵消。
- **最小机制**：
  1. **非局部正常先验同伴残差校准（`NPRC`）**：在每层屏蔽每个补丁周围 $(2r+1)\times(2r+1)$ 局部窗口（防病灶内部自抵消），在非局部范围结合余弦相似度与跨模态正常先验提取同伴参照特征，将正交残差投影至正负文本差轴校准对数几率；
  2. **免聚类可微残差聚焦（`CFRP`）**：移除 CPU `KMeans`，用校准后对数几率引导的全 GPU 可微聚焦与局部 Top-$K_{\text{top}}$ 峰值协同替代 `HSF`，解除 `batch_size=1` 限制；
  3. **训推一致聚合与困难负样本峰值边距损失（$\mathcal{L}_{\text{hnm}}$）**：统一训推跨层融合逻辑，屏蔽正常图无效正通道 `Dice`，直接压制正常图 Top-$1\%$ 假阳性峰值并拉大异常图正负区域边距。
- **最接近的已有工作及计算差异**：
  - 对比 **`SCRA-CLIP`（`arXiv:2611.29545`）**：其 `CGVA` 计算补丁与**局部 $3\times 3 / 5\times 5$ 邻域均值**之差 $\delta_i = p_i - c_i$，在大面积病灶内部会因与相邻病灶相减而空心化漏检，在正常物体边界则因前景背景跳变产生高残差；本方向**恰好挖空局部邻域、在非局部全图结合正常先验匹配同伴**，并投影到正负文本判别轴以保护唯一正常部件。
  - 对比 **`BSR-CLIP`（ICMR 2026）**：后者仅在推理期减去低响应分位数标量均值（无法消除不在低分位数内的重复高响应正常元件误报），不参与训练；本方向做逐位置非局部特征重构并联合峰值边距端到端优化。
  - 对比 **`FiSeCLIP`（ICCVW'25）/ `PA-CLIP`（2025）/ `ReMem`（CVPR'26）**：它们依赖测试集其他图像互作参考（转导式），本方向严格遵守**单图归纳式 ZSAD**。
- **实现难度、计算成本与主要失败风险**：
  - **实现难度**：低-中（约 200 行代码，核心闭式版仅新增 **17 个标量参数**）。
  - **计算成本**：极低（$1369 \times 1369$ 矩阵乘仅 `0.014 GFLOPs`/层；移除 CPU KMeans 并开启 `batch_size=8/16` 后，双卡 A10 训练 10 轮仅需约 15–20 分钟，推理延迟低于原版）。
  - **主要失败风险**：极端满铺异常（面积占比 $>80\%$，全图无正常同伴）时残差项退化为零；无局部外观破损的纯逻辑错位仍受限于零参考边界。

---

### 3.2 候选方向二：单遍浅层触发的正负非对称状态残差提示学习（`SPAR-AdaCLIP`）

- **具体问题与证据**：
  1. **双重 24 层 ViT 前向与 48 句逐图文本重编码（【代码实际行为】`adaclip.py:407-416, 151-232`）**：动态提示生成器需额外预跑完整 24 层 ViT-L，且每张测试图实时重算 48 条文本序列，速度瓶颈突出。
  2. **正负提示同向平移退化与文本第 0 层死参数（【代码实际行为】`adaclip.py:70-71, 81-88`）**：同一个由全局 `CLS` 生成的动态向量被一模一样地加到正常与异常提示上，仅做类别中心平移而无法拉大正负状态边界（`AA-CLIP` 图 7 实证单阶段联调易致类别坍缩）；且 `PromptLayer.forward_text` 第 0 层未注入提示、第 $1\sim 3$ 层硬覆盖模板词。
- **核心研究假设（【研究假设】）**：
  在单遍 ViT 前向的浅中层（如第 6 层）分流提取“全局正常基底上下文”与受正常图零范数约束的“局部异常残差先验”，非对称注入单组复合正负提示并修复文本插入位置，可在削减约 $45\%$ 推理计算量的同时增强正负提示判别角。
- **最小机制**：
  1. 砍掉独立预跑的 24 层 ViT：前 6 层仅用静态视觉提示，在第 6 层出口实时生成第 $7\sim 10$ 层视觉动态提示与文本动态提示；
  2. 将 48 句模板压缩为单组复合模板：正常提示注入 $\Delta P_N$，异常提示注入 $\Delta P_N + \Delta P_A$，对正常训练图施加 $\|\Delta P_A\|_2^2 \to 0$ 与正负锚点正交损失 $|\langle t_N, t_A \rangle|^2$。
- **最接近的已有工作及计算差异**：
  - 对比 **`FAPrompt`（ICCV'25）**：`FAPrompt` 无视觉提示层，且需**跑两遍文本编码器**筛选 Top-$M$ 异常先验；本方向通过视觉第 6 层单遍中继将“2 次 ViT + 48 次 Text”压缩为“1 次 ViT + 2 次 Text”。
  - 对比 **`AA-CLIP`（CVPR'25）**：后者为两阶段纯静态 Adapter，无实例条件动态性。
- **实现难度、计算成本与主要失败风险**：
  - **实现难度**：中（需拆分 ViT 层循环并严谨对齐文本因果注意力掩码偏移）。
  - **计算成本**：极低（单卡 A10 约 10 分钟训完，推理显著提速）。
  - **主要失败风险**：第 6 层特征在跨模态医疗影像（如 CT/MRI）上的语义抽象度弱于第 24 层 `CLS`，可能导致跨模态图像级 AUROC 持平或微降；且单独使用时不解决像素绝对打分误报。

---

### 3.3 候选方向三：主干-旁路双注意力解耦与自顶向下跨层语义调制（`TDMA-AdaCLIP`）

- **具体问题与证据**：
  1. **Q-K 注意力全局平滑与浅层独立监督冲突（【论文事实 + 代码实际行为】AdaCLIP 附录第 25 页，`trainer.py:131-134`）**：为保证视觉提示 token 与全图交互，`AdaCLIP` 全程保留原生 `Q-K` 自注意力，导致深层（18、24 层）异常边界被背景混叠；同时训练强迫毫无异常语义的第 6 层（`VCP-CLIP` 表 3 实证单用第 6 层 MVTec AP 仅 `22.5%`）独立拟合二值 GT 掩码，迫使浅层投影头死记源域局部边缘纹理而产生跨类假阳性。
- **核心研究假设（【研究假设】）**：
  主干保持 `Q-K` 注意力传递混合提示全局信息，导出旁路复用冻结 $V$ 投影计算无参数 `V-V` 对角局部表征，并由深层高语义特征自顶向下逐级调制浅层高分辨率特征后统一监督，可兼顾图像级混合提示增益与像素级边缘锐度。
- **最小机制**：
  1. 在 `{6,12,18,24}` 层旁路复用 `resblock.attn` 的 $V$ 矩阵计算 `V-V` 局部特征（零新增参数），主干保持 `Q-K` 流；
  2. 构建 $24 \to 18 \to 12 \to 6$ 自顶向下轻量通道调制后统一投影与训练监督。
- **最接近的已有工作及计算差异**：
  - 对比 **`AnomalyCLIP`（ICLR'24）**：直接在 `AdaCLIP` 主干换 `V-V` 会切断末尾视觉提示 token 与图像补丁的交互，双路解耦解决了该结构冲突；
  - 对比 **`MVFA-AD`（CVPR'24）/ `MoECLIP`（2026）**：消除了浅层无语义独立硬监督假设。
- **实现难度、计算成本与主要失败风险**：
  - **实现难度**：中（需改 `method/transformer.py` 底层注意力块接口）。
  - **计算成本**：低（双卡 A10 约 20 分钟完成训练）。
  - **主要失败风险**：审稿层面易被视为“`AdaCLIP` + `AnomalyCLIP` DPAM + FPN 门控”的工程嫁接，创新独立性弱于方向一；且深浅门控调制与你此前的门控思路仍有一定相似性。

### 3.4 三方向横向比选汇总

| 评估维度 | 方向一：`PeerCal-AdaCLIP`（**主推**） | 方向二：`SPAR-AdaCLIP`（备选/可正交叠加） | 方向三：`TDMA-AdaCLIP` |
| :--- | :--- | :--- | :--- |
| **切入层级** | 跨模态打分空间 + 免聚类图像聚合 + 峰值边距监督 | 多模态动态提示生成图 + 正负非对称复合提示 | 视觉主干旁路注意力 + 跨层特征金字塔调制 |
| **故事独立性与防撞车度** | **高**（从“绝对匹配 vs 图内非局部同伴相对残差”立意，与文本端堆叠路线错位竞争） | **中高**（主打单遍中继高效化与非对称状态解耦） | **中**（易被看作融合 `AnomalyCLIP` 的 `V-V` 注意力） |
| **对 `PRO`/误报/小缺陷的直接针对性** | **极强**（正面解决重复正常纹理误报、正常图死梯度与 `HSF` 稀释） | **中**（主要改善提示质量与速度，未直接校准像素基线） | **中高**（改善深层边界模糊与浅层过拟合） |
| **新增参数量** | **极小（闭式版仅 17 个标量）** | 小（减少参数或持平） | 小（跨层调制层约 `0.5M`） |

---

## §4 第三步：主推方向 `PeerCal-AdaCLIP` 完整技术方案

### 4.1 题目与核心研究问题

- **暂定中文题目**：基于语义锚定图内非局部同伴残差校准的零样本视觉异常检测
- **暂定英文题目**：*Calibrating Cross-Modal Alignment with Intra-Image Non-Local Peer Residuals for Zero-Shot Anomaly Detection*
- **一句话研究问题**：在无任何目标类正常参考图、且禁止跨测试图互参考的严格单图零样本条件下，如何利用单张测试图像自身的非局部正常同伴统计校准 `AdaCLIP` 的跨模态绝对相似度偏移与图像级聚类稀释，在压制未知类别复杂正常结构误报的同时提升细小缺陷与大面积病灶的检出能力？
- **创新定位说明**：属于针对 `AdaCLIP` 绝对打分盲区、正常图梯度下溢及 `HSF` 等权稀释三项具体病灶而设计的**相对异常表征机制与困难负样本峰值边距训练方法**；核心闭式算子仅含 **17 个可学习标量参数**，无需引入任何额外大模型或重型解码器。

### 4.2 完整数据流图

```mermaid
flowchart LR
    I["输入图像 I<br/>(B, 3, 518, 518)"] --> Base["AdaCLIP 混合提示双编码器<br/>(修复批处理与文本第0层死参数)"]
    C["类别词或 object"] --> Base
    Base --> G["全局投影特征 g<br/>(B, 768)"]
    Base --> F["四层投影补丁特征 F^(l)<br/>4 × (B, 1369, 768)"]
    Base --> T["正/负文本嵌入 [t_N, t_A]<br/>(B, 768, 2)"]
    F & T --> Sem["初始跨模态对数几率差 m_sem^(l)<br/>与正常先验 q_norm^(l) (detach)"]
    F & Sem --> NPRC["模块1: 非局部同伴残差校准 (NPRC)<br/>挖空 (2r+1)² 局部邻域 + 正常先验加权<br/>正交残差投影至判别轴得 m_cal^(l)"]
    NPRC --> Map["训推一致跨层融合异常图 M<br/>(B, 518, 518)"]
    NPRC & F & G & T --> CFRP["模块2: 免聚类可微残差聚焦 (CFRP)<br/>替代 CPU KMeans HSF<br/>全局融合 + Top-K 局部峰值输出 S (B,)"]
    Map & CFRP -.->|"仅训练期执行"| Loss["模块3: Focal + 仅异常图正Dice +<br/>困难负样本峰值与图内边距损失 L_hnm"]
```

### 4.3 模块输入、输出、公式推导与数值验算

设批量大小为 $B$，输入图像 $I \in \mathbb{R}^{B \times 3 \times H \times W}$（默认 $H = W = 518$），骨干网络为冻结的 OpenAI CLIP `ViT-L-14-336`（补丁尺寸 $14$，网格尺寸 $h \times w = 37 \times 37$，补丁总数 $L = hw = 1369$，视觉通道 $1024$，跨模态联合嵌入维度 $C = 768$），抽取特征层集合为 $\{6, 12, 18, 24\}$（对应下标 $l \in \{1, 2, 3, 4\}$）。

#### （1）基础特征与初始跨模态语义对数几率差
- **输入**：图像 $I \in \mathbb{R}^{B \times 3 \times 518 \times 518}$，类别名列表 `cls_name`（长度 $B$）。
- **输出**：单位归一化全局图像特征 $g \in \mathbb{R}^{B \times C}$；四层单位归一化投影补丁特征 $\tilde{F}^{(l)} = [\tilde{f}^{(l)}_1, \dots, \tilde{f}^{(l)}_L]^\top \in \mathbb{R}^{B \times L \times C}$；单位归一化正负文本嵌入 $T = [t_N, t_A] \in \mathbb{R}^{B \times C \times 2}$。
- 记固定温度缩放因子 $\tau_0 = 100.0$（保持与 `adaclip.py:516` 完全一致）。由于二分类 Softmax 异常概率 $\frac{\exp(z_A)}{\exp(z_N) + \exp(z_A)} \equiv \sigma(z_A - z_N)$，可直接定义第 $l$ 层第 $i$ 个补丁在正负文本判别轴 $t_A - t_N$ 上的**初始语义对数几率差**与**初始正常先验置信度**：
  - 语义对数几率差：$m^{(l)}_{\text{sem}, i} = \tau_0 \langle \tilde{f}^{(l)}_i, t_A - t_N \rangle \in \mathbb{R}$
  - 初始正常先验：$q^{(l)}_{\text{norm}, i} = \sigma(-m^{(l)}_{\text{sem}, i}) \in (0, 1)$（送入下一模块时做 `detach()` 阻断自环梯度，确保训练初期稳定）。

#### （2）模块 1：非局部正常先验同伴残差校准（`NPRC`）
- **输入**：$\tilde{F}^{(l)} \in \mathbb{R}^{B \times L \times C}$，$m^{(l)}_{\text{sem}} \in \mathbb{R}^{B \times L}$，脱梯度正常先验 $q^{(l)}_{\text{norm}} \in \mathbb{R}^{B \times L}$。
- **空间局部排斥掩码**：设每个补丁的二维网格坐标为 $(u_i, v_i) \in \{1, \dots, 37\}^2$。预计算固定二值缓冲掩码 $M_{\text{excl}} \in \{0, 1\}^{L \times L}$：当 $\max(|u_i - u_j|, |v_i - v_j|) \le r$ 时 $M_{\text{excl}}(i, j) = 1$，否则为 $0$（默认排斥半径 $r = 2$，即挖空以补丁 $i$ 为中心的 $5 \times 5$ 补丁邻域 $= 70 \times 70$ 像素，禁止局部缺陷用紧邻的自身缺陷像素重构自己）。
- **非局部正常同伴重构**：对每个补丁 $i$，在非局部候选补丁集合上联合特征余弦相似度与正常对数先验计算同伴注意力权重 $A^{(l)}_{i,j}$：
  - 同伴权重：$A^{(l)}_{i,j} = \frac{(1 - M_{\text{excl}}(i,j)) \exp\big(\beta_l \langle \tilde{f}^{(l)}_i, \tilde{f}^{(l)}_j \rangle + \gamma_l \log(q^{(l)}_{\text{norm}, j} + \epsilon)\big)}{\sum_{m=1}^{L} (1 - M_{\text{excl}}(i,m)) \exp\big(\beta_l \langle \tilde{f}^{(l)}_i, \tilde{f}^{(l)}_m \rangle + \gamma_l \log(q^{(l)}_{\text{norm}, m} + \epsilon)\big)}$
  其中 $\beta_l > 0$（可学习标量，通过 `softplus` 约束正值，初始化为 $20.0$）控制同伴特征匹配锐度；$\gamma_l \ge 0$（通过 `softplus` 约束非负，初始化为 $1.0$）抑制大面积异常区域充当同伴模板；$\epsilon = 10^{-6}$。
  由此计算补丁 $i$ 的单位化非局部同伴参照特征 $\hat{f}^{(l)}_{\text{peer}, i} = \mathrm{Norm}\big(\sum_{j=1}^{L} A^{(l)}_{i,j} \tilde{f}^{(l)}_j\big) \in \mathbb{R}^C$，以及非负同伴亲和度 $s^{(l)}_i = \max(0, \langle \tilde{f}^{(l)}_i, \hat{f}^{(l)}_{\text{peer}, i} \rangle) \in [0, 1]$。
- **正交残差判别轴投影校准**：计算补丁特征扣除同伴平行分量后的正交残差 $\Delta \tilde{f}^{(l)}_i = \tilde{f}^{(l)}_i - s^{(l)}_i \hat{f}^{(l)}_{\text{peer}, i}$ 在文本判别方向 $t_A - t_N$ 上的投影。由内积线性性，无需额外矩阵乘法即可化简为标量代数形式：
  - 相对残差对数几率差：$m^{(l)}_{\text{rel}, i} = \tau_0 \langle \tilde{f}^{(l)}_i - s^{(l)}_i \hat{f}^{(l)}_{\text{peer}, i}, t_A - t_N \rangle = m^{(l)}_{\text{sem}, i} - s^{(l)}_i \hat{m}^{(l)}_{\text{peer}, i}$，其中 $\hat{m}^{(l)}_{\text{peer}, i} = \tau_0 \langle \hat{f}^{(l)}_{\text{peer}, i}, t_A - t_N \rangle$。
  - 第 $l$ 层校准对数几率差（凸组合 $(1 - \lambda_l) m^{(l)}_{\text{sem}, i} + \lambda_l m^{(l)}_{\text{rel}, i}$）：$m^{(l)}_{\text{cal}, i} = m^{(l)}_{\text{sem}, i} - \lambda_l s^{(l)}_i \hat{m}^{(l)}_{\text{peer}, i}$，其中 $\lambda_l \in (0, 1)$ 为 Sigmoid 约束的可学习权重（初值 $0.6$）。
- **训推一致跨层融合输出**：设可学习层间权重 $\pi = \mathrm{Softmax}(\eta) \in \Delta^3$（$\eta \in \mathbb{R}^4$ 初值全零，即初始四层等权 $1/4$），融合对数几率图为 $\bar{m}_{\text{cal}} = \sum_{l=1}^{4} \pi_l m^{(l)}_{\text{cal}} \in \mathbb{R}^{B \times L}$，重排为 $B \times 1 \times 37 \times 37$ 后双线性插值至 $518 \times 518$ 并取 Sigmoid，输出像素异常图 $M = \sigma(\mathrm{Up}(\bar{m}_{\text{cal}})) \in (0, 1)^{B \times H \times W}$。

> **💡 四种典型场景的算术验算（取 $\lambda_l = 0.8$，对比校准前 $\sigma(m_{\text{sem}})$ 与校准后 $m_{\text{rel}} / m_{\text{cal}}$）**：
> 1. **未知类重复正常精细结构（误报场景，如正常 PCB 上的 30 个焊盘）**：假设原始文本误判焊盘 $m_{\text{sem}, i} = +1.5$（原始异常概率 $\sigma(1.5) = 81.8\%$ 严重误报）。因非局部位置有其余 29 个同款焊盘，$s_i = 0.95$，$\hat{m}_{\text{peer}, i} = +1.5$，则 $m_{\text{rel}, i} = 1.5 - 0.95 \times 1.5 = +0.075$，仅相对项即消除 $95\%$ 误报偏移；若采用差值主导航或经 $\mathcal{L}_{\text{hnm}}$ 微调投影头使背景均值下移，重复伪响应被直接压平。
> 2. **唯一正常孤立部件（防误杀场景，如瓶身唯一的正常商标）**：图中无第二个商标故同伴匹配度低 $s_i = 0.35$，若直接拿 $1 - s_i = 0.65$ 当异常分必误报；但在本公式下，商标语义正常 $m_{\text{sem}, i} = -2.0$，匹配到的正常瓶身背景 $\hat{m}_{\text{peer}, i} = -2.0$，故 $m_{\text{rel}, i} = -2.0 - 0.35 \times (-2.0) = -1.30 < 0$，$m_{\text{cal}, i} = -2.0 + 0.8 \times (-1.30) = -3.04$（校准后异常概率仅 $4.6\%$，稳居正常区间）。
> 3. **微小真实缺陷（防漏检场景，如 3 个补丁的细划痕）**：划痕处 $m_{\text{sem}, i} = +1.2$，挖空 $5\times 5$ 邻域后匹配到正常表面同伴 $s_i = 0.60$ 且正常表面 $\hat{m}_{\text{peer}, i} = -2.0 < 0$，此时 $-s_i \hat{m}_{\text{peer}, i} = +1.20 > 0$！故 $m_{\text{rel}, i} = 1.2 + 1.2 = +2.4$，$m_{\text{cal}, i} = 1.2 + 0.8 \times 2.4 = +3.12$（异常概率从 $76.9\%$ 增强至 **$95.8\%$**，信噪比显著拉大）。
> 4. **大面积病灶内部（防空心化场景，如占 $30\%$ 面积的息肉）**：病灶中心补丁 $m_{\text{sem}, i} = +1.8$（$q_{\text{norm}} = 0.14$），周围正常黏膜 $m_{\text{sem}, j} = -1.8$（$q_{\text{norm}} = 0.86$）。由于 $\gamma_l \log q_{\text{norm}, j}$ 对病灶候选施加对数惩罚，非局部同伴仍被锚定在正常黏膜区域（$\hat{m}_{\text{peer}, i} < 0$），病灶中心同样获得正向增益而不会像局部 $3\times 3$ 均值减法那样自相抵消归零。

#### （3）模块 2：免聚类可微残差聚焦（`CFRP`，替换 `HSF`）
- **输入**：四层特征 $\{\tilde{F}^{(l)}\}_{l=1}^4$，全局特征 $g \in \mathbb{R}^{B \times C}$，校准对数几率 $\bar{m}_{\text{cal}} \in \mathbb{R}^{B \times L}$ 及补丁概率 $\bar{p}_{\text{cal}} = \sigma(\bar{m}_{\text{cal}}) \in (0, 1)^{B \times L}$，文本嵌入 $T$。
- **计算过程**：彻底删除 `sklearn.cluster.KMeans` 与硬 Top-100 截断。利用校准对数几率计算全图软聚焦分布 $w_i = \frac{\exp(\kappa \bar{m}_{\text{cal}, i})}{\sum_{j=1}^{L} \exp(\kappa \bar{m}_{\text{cal}, j})}$（$\kappa > 0$ 为可学习聚焦温度，初值 $2.0$），聚合多层级残差聚焦向量 $f_{\text{focus}} = \mathrm{Norm}\big(\sum_{l=1}^{4} \pi_l \sum_{i=1}^{L} w_i \tilde{f}^{(l)}_i\big) \in \mathbb{R}^{B \times C}$，并以固定 $\alpha = 0.2$ 与全局特征融合为 $f_{\text{img}} = \mathrm{Norm}((1 - \alpha) g + \alpha f_{\text{focus}})$。为防止仅占 $2\sim 5$ 个补丁的极微小缺陷在全局余弦中仍被 $0.8 g$ 掩盖，融合校准后 Top-$K_{\text{top}}$（默认 $K_{\text{top}} = 10$，约 $0.7\%$ 面积）局部响应均值得到最终**图像级异常概率**：
  - 图像异常分：$S = \frac{1}{2} \sigma\big(\tau_0 \langle f_{\text{img}}, t_A - t_N \rangle\big) + \frac{1}{2 K_{\text{top}}} \sum_{i \in \mathrm{TopK}(\bar{p}_{\text{cal}}, K_{\text{top}})} \bar{p}_{\text{cal}, i} \in (0, 1)$。

#### （4）模块 3：困难负样本峰值与图内正负边距损失（$\mathcal{L}_{\text{hnm}}$）
- **输入**：图像级预测 $S \in (0,1)^B$ 与标签 $y \in \{0,1\}^B$；像素级预测 $M \in (0,1)^{B \times H \times W}$ 与真值掩码 $G \in \{0,1\}^{B \times H \times W}$；补丁级校准对数几率 $\bar{m}_{\text{cal}} \in \mathbb{R}^{B \times L}$、概率 $\bar{p}_{\text{cal}} \in (0,1)^{B \times L}$ 及下采样补丁真值 $G^{\text{p}} = \mathbb{I}(\mathrm{AvgPool}_{14}(G) > 0) \in \{0,1\}^{B \times L}$。
- **修复后的分割损失 $\mathcal{L}_{\text{seg}}$**：令双通道图 $\tilde{M} = [1 - M, M]$，对全体样本计算 `FocalLoss` 与背景负通道 `BinaryDiceLoss(1 - M, 1 - G)`，**仅对 $y_b = 1$（含真实异常像素）的样本计算前景正通道 `BinaryDiceLoss(M_b, G_b)`**；同时以 $0.2$ 权重附加四层单层校准图的同构辅助分割损失。
- **困难负样本峰值与图内边距损失 $\mathcal{L}_{\text{hnm}}$**：对每个样本 $b$，在所有真值为正常的补丁 $\{j : G^{\text{p}}_{b,j} = 0\}$ 中选出预测概率最高的 $K_{\text{hn}} = 14$ 个（前 $1\%$）最难负补丁集合 $\Omega^{-}_b$；若 $y_b = 1$，记真实异常补丁集合为 $\Omega^{+}_b = \{i : G^{\text{p}}_{b,i} = 1\}$。定义：
  - 峰值边距损失：$\mathcal{L}_{\text{hnm}} = \frac{1}{B}\sum_{b=1}^{B} \left[ -\frac{1}{K_{\text{hn}}}\sum_{j \in \Omega^{-}_b} \log(1 - \bar{p}_{\text{cal}, b, j} + \epsilon) + y_b \cdot \max\Big(0, \xi - \frac{1}{|\Omega^{+}_b|}\sum_{i \in \Omega^{+}_b} \bar{m}_{\text{cal}, b, i} + \frac{1}{K_{\text{hn}}}\sum_{j \in \Omega^{-}_b} \bar{m}_{\text{cal}, b, j}\Big) \right]$
  其中默认对数几率边距 $\xi = 2.0$。第一项将正常图上最刺眼的假阳性尖峰梯度从原本的 $1/268324$ 放大约 **一万倍**直接压向 $0$；第二项强迫同一张异常图内真实缺陷的对数几率比最难正常边缘至少高出 $\xi$。
- **总损失**：$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{cls}}([1 - S, S], y) + \mathcal{L}_{\text{seg}} + \mu \mathcal{L}_{\text{hnm}}$（默认 $\mu = 0.5$）。

---

### 4.4 参数冻结与训练划分对比

| 模块名称 | 归属组件 | 参数状态 | 参数规模 | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| `freeze_clip.visual` & `transformer` 等 | OpenAI `ViT-L-14-336` 双主干 | **冻结** | `~890.8 MB` (FP16) | 完全不动预训练权重，保留开放词汇泛化能力 |
| `visual_prompter` & `text_prompter` | 静态深度提示（$J=4, M=5$） | **训练** | 原版固有 | 修复 `text_prompter` 第 0 层未生效问题 |
| `dynamic_*_prompt_generator` | 动态提示线性投影层 | **训练** | 原版固有 | 原版固有，保持不变 |
| `patch_token_layer` & `cls_token_layer` | 4 个 `Linear(1024,768)` + 1 个 `Linear(768,768)` | **训练** | 原版固有（合共 `~40.7 MB` FP32） | 原版固有，保持不变 |
| `NonLocalPeerCalibrator` + `CFRP` | $\{\beta_l, \gamma_l, \lambda_l\}_{l=1}^4$ + $\eta_{1..4}$ + $\kappa$ | **训练** | **仅 `17` 个标量（`< 0.1 KB`）** | 闭式主方案零新增线性层；移除原版不可导 `KMeans` |

---

### 4.5 代码落地改造清单（精确对应 `caoyunkang/AdaCLIP` 源文件）

先对照官方原代码里的三处核心病灶现场，再看精确改法：

```python
# 【原代码现场 1】method/adaclip.py 第 81-88 行：第 0 层静态提示成了死参数
if indx == 0:  # for the first layer
    x = x
else:
    if indx < self.depth:  # replace with learnalbe tokens
        prefix = x[:1, :, :]
        suffix = x[1 + length:, :, :]
        textual_context = textual_context.permute(1, 0, 2).half()
        x = torch.cat([prefix, textual_context, suffix], dim=0)
```

```python
# 【原代码现场 2】method/adaclip.py 第 264-283 行：每张图同步到 CPU 跑 KMeans 且 20 簇等权平均
for b in range(stacked_data.shape[0]):
    cluster_labels = self.cluster_performer.fit_predict(stacked_data[b, :, :].detach().cpu().numpy())
    # ...
    cluster_centers = torch.cat(cluster_centers, dim=0)
    cluster_centers = torch.mean(cluster_centers, dim=0)
```

```python
# 【原代码现场 3】train.py 第 104-127 行：直接在 testing_data 上按 f1_px 挑最优权重（目标集泄漏）
metric_dict = model.evaluation(test_dataloader, test_data_cls_names, save_fig_flag, image_dir)
f1_px = metric_dict['Average']['f1_px']
if f1_px > best_f1:
    ckp_path_best = ckp_path + '_best.pth'
    model.save(ckp_path_best)
    best_f1 = f1_px
```

**具体修改文件与接口对照表**：

| 你要改的功能 | 所在文件与精确位置 | 具体修改动作 | 容易踩的坑（防错注意） |
| :--- | :--- | :--- | :--- |
| **1. 新增非局部同伴校准与免聚类聚焦类** | `method/adaclip.py`（替换第 9 行 `KMeans` 导入与第 237–288 行 `HybridSemanticFusion`） | 实现 `NonLocalPeerCalibrator(num_layers=4, grid_size=37, excl_radius=2)` 与 `ClusterFreeResidualPooling(k_top=10, alpha=0.2)` | 排斥掩码 `excl_mask` 随输入分辨率 $(H/14)^2$ 动态生成或 `register_buffer`；矩阵乘在 `float32` 下算 `softmax` 防 FP16 溢出 |
| **2. 统一跨层校准与训推打分流** | `method/adaclip.py` `AdaCLIP.__init__`（第 401 行）与 `visual_text_similarity`（第 512–549 行） | 将 `self.HSF` 换为上述新模块；无论训练还是推理均输出融合图 $M$（训练时额外返回 4 层单层图供 $0.2$ 权重辅助监督及补丁级 $\bar{m}_{\text{cal}}$） | 注意 `text_feature` 在原代码中的形状是 `(B, C, 2)`，下标 `0` 为正常、`1` 为异常，判别轴为 `text_feature[:, :, 1] - text_feature[:, :, 0]` |
| **3. 注册新增标量参数至优化器** | `method/trainer.py` `AdaCLIP_Trainer.__init__`（第 69–76 行 `learnable_paramter_list`） | 在列表中追加 `'peer_calibrator'` 与 `'cfrp'` | **极易漏改坑**：`AdaCLIP_Trainer.save`（第 90–98 行）同样遍历 `learnable_paramter_list` 保存权重，漏加会导致保存的 `.pth` 丢失这 17 个标量！ |
| **4. 解除 `batch_size=1` 限制与文本第 0 层修复** | `method/adaclip.py` 第 81–88 行、`TextEmbebddingLayer` 第 188–232 行；`train.py` 第 176–179 行 | 修复 `indx == 0` 提示注入（注意保留 `<SOT>` 并不越界覆盖 `<EOT>`）；支持按 batch 并行编码文本后移除 `train.py` 的 `batch_size != 1` 报错 | `PromptLayer.forward_text` 中动态提示 `self.dynamic_prompts` 的 batch 维需与每个样本展开的模板数（28 或 20）用 `repeat_interleave` 对齐 |
| **5. 修正正常图正通道 Dice 与接入 $\mathcal{L}_{\text{hnm}}$** | `loss.py`（末尾新增 `HardNegativeMarginLoss`）与 `method/trainer.py:125-136` | 正通道 `loss_dice(am[:,1], gt)` 仅对 `is_anomaly == 1` 子集索引计算；补丁掩码用 `F.adaptive_max_pool2d(gt.unsqueeze(1).float(), (37, 37))`（保微小缺陷不因下采样丢失！） | ⚠️ **关键细节**：下采样像素掩码 $G$ 到 $37\times 37$ 补丁掩码 $G^{\text{p}}$ 时**必须用 `adaptive_max_pool2d` 而不能用 `nearest` 插值**，否则仅宽 3 像素的细划痕会被近邻采样漏掉变成全零！ |
| **6. 源域内 `Source-Train / Source-Val` 拆分与 `PRO` 指标** | `dataset/mvtec.py`、`dataset/visa.py`、`tools/metrics.py`、`train.py:67-127` | 新增 `clsnames` 子集传参构造 `val_dataloader`（源域留出 3 类）选模；在 `tools/metrics.py` 增加 `aupro_px` 与 `fpr95_im` 计算 | 验证期选模指标统一用 `Source-Val` 上的 `0.5 * aupro_px + 0.5 * auroc_im`，严禁在 `train.py` 中传入待测目标集选权重 |

**核心模块可直接参考的 PyTorch 实现骨架（与 `method/adaclip.py` 接口严格对齐）**：

```python
class NonLocalPeerCalibrator(nn.Module):
    def __init__(self, num_layers: int = 4, excl_radius: int = 2, k_top: int = 10, alpha: float = 0.2):
        super().__init__()
        self.num_layers = num_layers
        self.excl_radius = excl_radius
        self.k_top = k_top
        self.alpha = alpha
        # 17 个可学习标量参数：4层 * (beta, gamma, lambda) + 4层融合权重 eta + 聚焦温度 kappa
        self.raw_beta = nn.Parameter(torch.full((num_layers,), 20.0))
        self.raw_gamma = nn.Parameter(torch.full((num_layers,), 0.5413))  # softplus(0.5413) ≈ 1.0
        self.raw_lambda = nn.Parameter(torch.zeros(num_layers))          # sigmoid(0.0) = 0.5
        self.layer_eta = nn.Parameter(torch.zeros(num_layers))
        self.raw_kappa = nn.Parameter(torch.tensor(1.8546))              # softplus(1.8546) ≈ 2.0
        self._cached_mask = {}

    def _get_excl_mask(self, h: int, device: torch.device) -> torch.Tensor:
        key = (h, device)
        if key not in self._cached_mask:
            coords = torch.stack(torch.meshgrid(
                torch.arange(h, device=device), torch.arange(h, device=device), indexing='ij'
            ), dim=-1).view(-1, 2)  # (L, 2)
            chebyshev = (coords.unsqueeze(1) - coords.unsqueeze(0)).abs().amax(dim=-1)  # (L, L)
            self._cached_mask[key] = (chebyshev <= self.excl_radius)
        return self._cached_mask[key]

    def forward(self, image_feature: torch.Tensor, patch_tokens: list, text_feature: torch.Tensor):
        # image_feature: (B, C), patch_tokens: list of 4 × (B, L, C), text_feature: (B, C, 2)
        orig_dtype = image_feature.dtype
        d_text = (text_feature[:, :, 1] - text_feature[:, :, 0]).float()  # (B, C), t_A - t_N
        B, L, C = patch_tokens[0].shape
        H = int(L ** 0.5)
        excl_mask = self._get_excl_mask(H, image_feature.device).unsqueeze(0)  # (1, L, L)

        cal_margins = []
        for l, f_l_raw in enumerate(patch_tokens):
            f_l = f_l_raw.float()  # (B, L, C), 已 L2 归一化
            m_sem = 100.0 * torch.einsum('blc,bc->bl', f_l, d_text)  # (B, L)
            q_norm = torch.sigmoid(-m_sem.detach()).clamp(min=1e-6)  # (B, L)

            beta = F.softplus(self.raw_beta[l])
            gamma = F.softplus(self.raw_gamma[l])
            lam = torch.sigmoid(self.raw_lambda[l])

            sim_mat = torch.bmm(f_l, f_l.transpose(1, 2))  # (B, L, L)
            attn_logits = beta * sim_mat + gamma * q_norm.log().unsqueeze(1)
            attn_logits = attn_logits.masked_fill(excl_mask, float('-inf'))
            attn_weights = torch.softmax(attn_logits, dim=-1)  # (B, L, L)

            f_peer = F.normalize(torch.bmm(attn_weights, f_l), dim=-1)  # (B, L, C)
            s_peer = (f_l * f_peer).sum(dim=-1).clamp(min=0.0)          # (B, L)
            m_peer = 100.0 * torch.einsum('blc,bc->bl', f_peer, d_text) # (B, L)

            m_cal = (1.0 + lam) * m_sem - lam * s_peer * m_peer         # (B, L)
            cal_margins.append(m_cal)

        pi = torch.softmax(self.layer_eta.float(), dim=0)               # (4,)
        m_bar = sum(pi[l] * cal_margins[l] for l in range(self.num_layers))  # (B, L)

        # 模块 2：免聚类可微残差聚焦 (CFRP)
        kappa = F.softplus(self.raw_kappa)
        focus_w = torch.softmax(kappa * m_bar, dim=-1).unsqueeze(-1)    # (B, L, 1)
        f_focus = sum(pi[l] * (focus_w * patch_tokens[l].float()).sum(dim=1)
                      for l in range(self.num_layers))
        f_focus = F.normalize(f_focus, dim=-1)
        f_img = F.normalize((1.0 - self.alpha) * image_feature.float() + self.alpha * f_focus, dim=-1)

        s_global = torch.sigmoid(100.0 * (f_img * d_text).sum(dim=-1))  # (B,)
        p_bar = torch.sigmoid(m_bar)                                    # (B, L)
        k = min(self.k_top, L)
        s_local = torch.topk(p_bar, k=k, dim=-1).values.mean(dim=-1)    # (B,)
        anomaly_score = 0.5 * (s_global + s_local)                      # (B,)

        return m_bar.to(orig_dtype), [m.to(orig_dtype) for m in cal_margins], anomaly_score.to(orig_dtype)
```

---

## §5 第四步：最小可证伪验证实验设计

### 5.1 硬件预算说明（双卡 A10 完全够用，无需升级 4 卡）

- `ViT-L-14-336` 在 $518 \times 518$ 分辨率、FP16 混合精度下，仅训练轻量提示与线性投影层时单张图激活显存约 `3.2~4.0 GB`，新增 $1369 \times 1369$ 同伴矩阵单样本仅占 `7.5 MB` 显存。
- **双卡 NVIDIA A10（2 × 24 GB）** 可轻松开启总批量 `batch_size = 16`（每卡 `8`），单轮训练 MVTec 12 类约需 `1.5` 分钟，**10 轮完整训练仅需 `15~20` 分钟**。因此完全不需要申请升级到 4 卡。

### 5.2 两阶段验证路线：先跑 5 分钟免重训探针，再跑 7 组受控消融

#### 阶段 0：5 分钟免重训几何探针（Step 0，最快证伪入口）
- **验证目的**：在花时间改训练脚本之前，直接检验“非局部同伴残差投影能否立刻压低现有 `AdaCLIP` 正常区域的假阳性底噪”。
- **操作**：保持你现有的 `AdaCLIP` 预训练权重不变，在推理接口中临时挂载固定初值（$\beta=20, \gamma=1, \lambda=0.5, r=2$）的 `NonLocalPeerCalibrator`，仅在源域留出的 3 个验证类别（`carpet`, `metal_nut`, `pill`）上跑一次评估。
- **观察信号**：对比校准前后的 `P-PRO`、`P-AP` 以及正常样本最高异常分分布均值。只要 `P-PRO` 在零重训下已有正向抬升（哪怕 $+1.5\% \sim +3.0\%$），即证明几何方向完全正确，立刻进入阶段 1 训练。

#### 阶段 1：严格无泄漏 ZSAD 源域划分与 7 组受控对比实验
- **严格 ZSAD 训练/验证/盲测划分**：
  1. **主设定（源域 = `MVTec AD`）**：固定拆分 12 类为 `Source-Train`（`bottle, cable, capsule, grid, hazelnut, leather, screw, tile, toothbrush, transistor, wood, zipper`），固定留出 3 类代表性子集为 `Source-Val`（`carpet` 代表周期纹理、`metal_nut` 代表复杂几何与翻转、`pill` 代表细小斑点划痕）。**所有超参数微调与 `_best.pth` 选模仅允许使用 `Source-Val`**。
  2. **反向设定（测试 `MVTec AD` 全集时）**：固定以 `VisA` 9 类作 `Source-Train`、留出 3 类（`candle, pcb1, cashew`）作 `Source-Val` 选模，再一次性在 `MVTec AD` 15 类上测试。
  3. **探索集与盲测集隔离**：若你此前已在 `VisA` 上做过多轮观察，方法定型期间仅看 `Source-Val` 与 `VisA`、`ColonDB` 两个开发目标集；超参完全冻结后，一次性在其余独立工业集（`MPDD, BTAD, DAGM, DTD-Synthetic, KSDD`）与医疗集（`ISIC, ClinicDB, TN3K, HeadCT, BrainMRI, Br35H`）上盲测，跑 3 个随机种子（`111, 222, 333`）汇报均值与标准差。

- **第一轮必跑的 7 组对照与消融表（严格控制变量）**：

| 组号 | 实验配置 | 新增可训参数 | 回答的核心科学问题 |
| :--- | :--- | :--- | :--- |
| **B0** | **原版 AdaCLIP（仅将选模改为 `Source-Val`，其余不变）** | `0` | 剥离测试集选模泄漏后的真实基线水平是多少？ |
| **B1** | **B0 + 训推聚合统一 + 屏蔽正常图无效正通道 `Dice`** | `0` | 单纯修补原版工程/损失 bug 能带来多少基准提升？（防止把修 bug 算成新机制功劳） |
| **M1** | **B1 + 闭式 `NPRC`（保留原版 `HSF`）** | `16` 个标量 | 非局部同伴残差校准本身对像素级 `P-PRO / P-AP` 和误报压制的独立净增益是多少？ |
| **M2** | **M1 + `CFRP`（移除 CPU KMeans `HSF`）** | `17` 个标量 | 免聚类聚焦能否在提速的同时解决微小缺陷在图像级被 20 簇均值稀释的问题？ |
| **M3** | **M2 + 困难负样本峰值与图内边距损失 $\mathcal{L}_{\text{hnm}}$（完整方案）** | `17` 个标量 | 显式压制正常图 Top-$1\%$ 假阳性尖峰并拉大图内正负边距后，综合性能提升多少？ |
| **C1** | **局部邻域均值偏差对照（复现 `SCRA-CLIP CGVA` 风格：$3\times 3 + 5\times 5$ 局部邻域减法替代非局部 `NPRC`）** | 同等标量 | **机制证伪对照 1**：“挖空局部邻域看非局部同伴”在大面积医疗病灶与物体边缘误报上是否显著优于局部窗口减法？ |
| **C2** | **随机同伴对照（将 `NPRC` 注意力改为非局部均匀权重） / 等参数扩容对照（在 B1 上把 `prompting_length` 从 5 扩至 7，`+73K` 参数）** | `0` / `+73K` | **机制证伪对照 2**：收益究竟来自“精准匹配同款正常同伴”，还是仅仅减去全图均值或增加参数？ |

> **如何彻底排除“额外小头参数或监督信号”质疑**：
> 1. 主模型 `M3` 仅比 `B1` 多 **17 个标量**，远小于扩容对照 `C2`（`+73K` 参数），若 `M3 > C2` 则直接证伪“靠参数量涨点”；
> 2. 若后续尝试在残差支路加一个秩 $r=16$ 的低秩线性映射头（`M3-LR`，`+98K` 参数），必须同步训练一组在 `B1` 的 `patch_token_layer` 后挂完全相同 `+98K` 残差头、同样开启 $\mathcal{L}_{\text{hnm}}$ 但**关闭非局部同伴输入**的等参数等损失对照 `C3`，只有 `M3-LR > C3` 稳定成立时才保留该映射头，否则坚持采用 17 标量闭式版（论文故事反而更干净有力！）。

### 5.3 评估指标体系与 Go / No-Go 决策红线

1. **必报核心指标**：
   - **像素级**：`P-AUROC`、**`P-PRO`（重中之重）**、**`P-AP`**、`P-max-F1`；
   - **图像级**：`I-AUROC`、`I-AP`、`I-max-F1`；
   - **误报与尺度分桶诊断指标**：
     - 图像级 **`FPR@95%TPR`**（固定异常检出率 $95\%$ 时的正常样本误报率）；
     - 按真实异常掩码占全图面积比例划分为 **极小缺陷（$<0.5\%$）**、**中等缺陷（$0.5\% \sim 5\%$）**、**大面积异常（$>5\%$）** 三桶，分别统计像素 `max-F1` 与区域级召回率。

2. **明确判定标准**：
   - **支持继续深挖成文（Go）**：
     - 相比 `B1`，`M3` 在未见工业与医疗开发集上平均 **`P-PRO` 提升 $\ge +3.0\%$、`P-AP` 提升 $\ge +1.5\%$、`I-AUROC` 提升 $\ge +1.0\%$，且 `FPR@95%TPR` 显著下降**；
     - `M3` 在大面积病灶桶上明显优于局部窗口减法对照 `C1`（无内部空洞化掉点），在重复纹理/结构类上明显优于全图均匀减法对照 `C2`；
     - 单图端到端推理延迟低于原版 `B0`。
   - **证伪止损信号（No-Go）及退路**：
     - 若 `M1` 与非局部均匀均值对照 `C2` 的各项指标差距全面小于 $0.3\%$，说明当前投影特征不足以在图内区分不同局部部件，相似度同伴退化成了全局均值减法；
     - 若在 `Source-Val` 上扫描排斥半径 $r \in \{1, 2, 3\}$ 与先验系数 $\gamma \in \{1, 3, 5\}$ 后，医疗大面积病灶仍出现 $>1.5\%$ 的掉点，立即停止在同伴残差上堆叠复杂补丁，转向 **§3.2 候选方向二（单遍浅层触发非对称状态残差提示 `SPAR-AdaCLIP`）**，保留已验证有效的 `B1 + CFRP + L_hnm` 底座。

### 5.4 真实端到端延迟测量规范

若在论文中报告效率优势，禁止仅用 FLOPs 估算，须在**同一张空闲 A10 GPU** 上按以下脚本口径实测：
1. 固定输入分辨率 $518 \times 518$、相同文本类别输入、开启 FP16 `autocast`；
2. 计时覆盖从 `img` 在 GPU 上传入 `model.clip_model(img, cls_name)` 开始，到拿到最终 `anomaly_map` 与 `anomaly_score` 为止的**全链路**（动态提示生成 + 文本编码 + 视觉编码 + 同伴校准 + 图像级聚合 + 双线性上采样），并分列“不含 CPU 高斯滤波”与“含高斯滤波后处理”两项耗时；
3. 先跑 `50` 次前向预热（warm-up），再用 `torch.cuda.Event(enable_timing=True)` 配合 `torch.cuda.synchronize()` 连续测 `500` 次，分别汇报在线单图模式（`batch_size = 1`，单位 `ms/img`）与批处理吞吐模式（`batch_size = 16`，单位 `FPS`）的均值、标准差及峰值显存 `max_memory_allocated`（MB）。

---

## §6 动手前待确认的三个问题与最终行动建议

### 6.1 最多三个真正影响实验划分细节的确认问题

1. **历史观察集排查**：你此前探索“门控和局部复检”时，已经在哪些目标数据集上反复调过超参？建议把那些数据集标为开发参考集，把未曾针对性调参的数据集（如 `MPDD, BTAD, KSDD, ISIC, TN3K, Br35H`）留作最终定稿前的一次性盲测集。
2. **前序失败现象对焦**：你此前的“门控 + 局部复检”具体卡在了哪一步（例如：门控分数跨数据集失准导致好图乱裁/坏图漏裁，还是局部裁剪放大后丢失全局语义导致把正常局部纹理全判成缺陷）？明确这一点后，可以在论文实验分析节专门设计一组可视化对比，把故事讲得更扎实。
3. **源域协议对齐**：你希望主实验表采用 `AdaCLIP` 官方仓库的**工医混合源域**（`MVTec + ColonDB` 训），还是 2025–2026 主流顶会（`AA-CLIP / FAPrompt / PromptMoE / CoPS / MoECLIP`）统一采用的**单工业源域互测协议**（仅用 `MVTec` 训练测其余工业+医疗集，仅用 `VisA` 训练测 `MVTec`）？建议优先采用**单工业源域互测协议**，这样无需重跑所有对比方法即可直接与最新论文公平同表对比。

### 6.2 最终执行建议（按收益排序的下一步）

**我最建议你做的是**基于 `AdaCLIP` 实施**“图内非局部同伴残差校准与免聚类可微聚焦（`PeerCal-AdaCLIP`）”**方案（彻底跳出局部裁剪复检与门控路线，用仅 17 个可学习标量的非局部同伴正交残差投影、免 KMeans 可微聚焦及困难负样本峰值边距损失，同步解决 `AdaCLIP` 在未见类别正常纹理上的高误报、`P-PRO` 崩塌、微小缺陷在 `HSF` 中被稀释至约 $1\%$ 以及 CPU KMeans 阻塞四大代码实证问题），**第一步应当**先在 `train.py` 与 `dataset/mvtec.py` 中切分出严格不重叠的源域留出验证集（12 类训练 / 3 类验证）消除测试集选模泄漏，同时将 §4.5 的 `NonLocalPeerCalibrator` 写入 `method/adaclip.py`，直接加载你手头现有的 `AdaCLIP` 权重在源域验证集上跑一次 5 分钟的免重训几何探针检验 `P-PRO` 与假阳性底噪变化，**需要修改代码**。
