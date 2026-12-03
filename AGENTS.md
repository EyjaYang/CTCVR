# AGENTS.md — Ali-CCP 多目标精排项目协作与实验规范

> **最后更新**：2026-12-04  
> **定位**：`推荐算法实习准备学习路径与周计划_v2.md` 中的**项目一（基本盘主线 · 反同质化升级版）**——千万级电商精排场景下的多目标建模（PLE/DIN）、硬件友好型特征交互（RankMixer）与概率校准系统。

---

## 1. 快速上下文卡片（Agent 必读索引）

| 维度 | 约定与真实配置 |
| :--- | :--- |
| **总体计划参考** | `推荐算法实习准备学习路径与周计划_v2.md`（重点对齐 W1–W4 主项目主线，M1 封版目标：2026-12-20） |
| **复盘与面试笔记** | `docs/项目核心要点与复盘笔记.md`（持续沉淀关键工程决策 Why、特征/数据洞察、实验现象归因与面试追问速答卡） |
| **数据集与说明** | 原始数据位于 `src/data/`（只读，严禁修改或混入新产物）；字段语义、真实关联样例与边界说明以 `src/data/README.md` 为准 |
| **硬件资源** | 8 × NVIDIA GeForce RTX 4090（日常小闭环优先单卡快速验证，W4 扩大/全量消融利用多卡加速） |
| **Python 环境** | Conda 环境 `llmrec`（Python 3.10.19，含 NumPy / SciPy / Pandas / PyArrow / scikit-learn / PyTorch），**严禁使用 `base` 环境** |
| **解释器调用** | 交互终端：`conda run --no-capture-output -n llmrec python -m <module>`<br>非交互 Shell（无 `conda` PATH 时）：`/home/wy/miniconda3/envs/llmrec/bin/python -m <module>` |
| **单元测试命令** | `/home/wy/miniconda3/envs/llmrec/bin/python -m unittest discover -s tests -v`（纯标准库单测亦可用系统 `python3` 快速校验） |
| **Git 分支约定** | `origin`: `git@github.com:EyjaYang/CTCVR.git`；日常开发在 `develop` 分支，阶段验收后按用户指令合并至 `main` |

---

## 2. 项目进度快照与演进路线（截至 2026-12-04）

> **注意**：每次开始工作前必须先执行 `git status -sb` 并检查相关目录，以实时仓库状态为准，不得将下方快照当作静态事实。

### 2.1 当前代码与产物状态
- **`[已完成]` 数据说明核对**：`src/data/README.md`（已结合官方说明长图核对 23 个特征域、全局 `feature_id`、原始时间划分与无逐条时间戳事实）。
- **`[已完成]` Step 1 小规模数据审计**：
  - 代码：`src/data/ali_ccp.py`（字节流三级控制字符解析，保留同域多值与权重 + 业务四组特征常量 `FEATURE_GROUPS` 与 `DIN_TARGET_PAIRS`）、`scripts/audit_data.py`
  - 报告与练习：`reports/audit_smoke/{audit.md,audit.json}`、`docs/01_数据审计.md`、`exercise/01_数据审计/`
- **`[已完成]` Step 2 数据协议 v1 与前缀演练**：
  - 配置与代码：`configs/data_v1.json`、`src/data/protocol.py`、`scripts/preview_protocol.py`
  - 报告与文档：`reports/protocol_preview/{preview.md,preview.json}`、`docs/02_数据协议与预处理配置.md`、`exercise/02_数据协议与预处理/`
- **`[已完成]` Step 3 全量公共特征键索引与关联核验**：
  - 代码：`src/data/common_index.py`、`scripts/check_common_join.py`
  - 产物与报告：`data/processed/aliccp_v1/common_keys.sqlite3`（已完成 train `730,600` 行、test `884,212` 行全量公共键字节偏移索引与唯一性校验）、`reports/common_join/summary.json`、`docs/03_公共特征关联核验.md`
- **`[已完成]` Step 4 方案 A（`data_v2`）10% 用户全量特征编码与解耦分片 Parquet 落盘**：
  - 配置与代码：`configs/data_v2.json`（SHA256: `e836414d...`）、`src/data/protocol.py`（v1/v2 双版本支持）、`src/data/dataset_builder.py`（16 进程字节分块并行 + 引用计数词表拟合）、`scripts/build_dataset.py`
  - 产物与报告：`data/processed/aliccp_v2_user10pct/`（总计 `589 MB`：解耦 `common/{train,test}.parquet` + 80 个 Zstd 分片 `samples/{train,validation,test}` + `vocab.json` 总词表 `2,170,742` + `user_train_stats.json` + `quarantine.jsonl` 51 条隔离异常）、`reports/preprocess_v2/{summary.md,summary.json}`
  - 数据规模：`train` `3,788,959`（26,573 用户，786 转化）、`validation` `424,557`（2,993 用户，116 转化，与 `train` 唯一用户交集为 `0`）、`test` `4,260,687`（29,558 用户，978 转化，与 `train` 重叠用户 `13,016` 占 `44.04%`）
- **`[已完成]` 模块 1（W1：高速解耦 DataLoader、核心算子手撕、四维评估底座与 `LR / DeepFM` 单任务基线）**：
  - 代码：`src/data/dataloader.py`（CSR 零循环向量化 + 全局跨分片 Shuffle + 负采样护栏）、`src/models/layers.py`（手撕算子 ① `weighted_masked_pooling` + 统一小方差 `MultiFieldEmbedding`）、`src/models/baselines.py`（`LR` + 手撕算子 ② `FMInteraction` $O(FD)$ + `DeepFM`）、`src/metrics/ranking.py`（手撕算子 ⑥ `AUC+Tie / GAUC / PCOC` + 高低活分群评估）、`src/train/trainer.py`、`scripts/train_ctr.py`
  - 实验结果（`reports/w1_baselines/`，Seed=2026，单 epoch 36–45s）：修复 Embedding `xavier_uniform_` 方差失衡与跨分片 CTR 漂移后，正式版 `LR`（Test AUC `0.58821` / GAUC `0.55704` / LogLoss `0.16599`）vs `DeepFM`（Test AUC **`0.59801`** / GAUC **`0.57113`** / LogLoss **`0.16507`**，冷启动/低活/高活三群全面超越 `LR`，并定位出单轮过拟合与冷启动 `UNK=1` 污染导致 `PCOC=0.56` 的根因）。
- **`[待推进]` 后续四大核心模块（对齐最新周计划 v2 W2–W4）**：
  1. **模块 2（W2：多目标演进与跷跷板/漂移剖析）**：固定协议与随机种子，依次实现 `Shared-Bottom → ESMM → MMoE → PLE`（可选对比 `AITM` 修正 CVR 漂移），记录参数量、耗时、SSB/DS 与 `PCOC` 漂移现象、负迁移跷跷板效应、Gate 权重分布及高低活分群指标。
  2. **模块 3（W3 上半周：原生序列注意力 DIN 接入）**：利用 Ali-CCP 多值历史行为域（`109_14`/`110_14`/`127_14`/`150_14`）与候选商品域（`206`/`207`/`216`/`210`）实现带 Padding Mask 的 **DIN Target Attention** 并接入 `PLE`。
  3. **模块 4（W3 下半周：硬件友好型特征交互 `RankMixer`）**：复现轻量版字节 `RankMixer`（`Multi-head Token Mixing + Per-token FFN`）替换传统特征交叉层接入 `PLE`，对比 `PLE + DeepFM/DCN-v2` 在扩参时的 `GAUC` Scaling 趋势、训练吞吐（Samples/sec）与推理延迟。
  4. **模块 5（W3 收尾 – W4：负采样先验校准与全量封版）**：
     - **负采样先验校准（Prior Correction）**：训练集未点击负样本按比例 $r$ 下采样，实证测试集 `AUC/GAUC` 基本不变而 `PCOC` 严重虚高，实施 $\text{logit}_{\text{cal}} = \text{logit} + \ln r$ 修正并对比校准前后 `PCOC` / `LogLoss`；可选对比固定损失权重与 `Uncertainty Weighting / DWA`。
     - **W4 封版**：8 × RTX 4090 扩大/全量 Ali-CCP 验证核心结论、四组特征分组消融表与一键复现实验报告。

---

## 3. 指导与实现工作流约定（必须严格执行）

1. **语言与表达**：全程使用中文交流。解释概念时优先使用本地真实样本（如 `sample_id=24233` 等），严格区分**业务含义**、**原始 CSV 存储结构**与**模型输入张量**。
2. **「二八分流」推进策略（兼顾 W1–W4 进度与面试防问穿）**：
   - **80% 工程胶水（AI 快速搭架子 + 用户抓设计逻辑与边界核对）**：
     - **范围**：底层文件 IO、词表统计与 Parquet 分片落盘、DataLoader 批组装外壳、CLI 参数、训练/评估循环样板、日志与画图脚本。
     - **方式**：由 Agent 直接高效编写并跑通最小闭环，不让用户在琐碎 API 语法上卡壳；同时用精炼语言讲透**工程决策原因（Why）**与**数据形态变化**，引导用户核对张量 `shape`、统计报表与设计原因（如防泄漏逻辑、`PAD/UNK/MISSING` 边界、解耦存储理由）。
   - **20% 算法灵魂（AI 搭单测外壳 + 用户亲手推导/填空/手撕）**：
     - **范围**：与面试高频深挖及必背手撕重合的核心算子，重点锁定 6 大块：① 多值特征带权与 `PAD=0` Mask 池化；② `DeepFM` 二阶交叉 $O(KN)$ 化简；③ `ESMM` 乘法塔与 `MMoE / PLE` 分层专家 Gate 路由；④ `DIN Target Attention`（含 Padding Mask）；⑤ 轻量版 `RankMixer`（`Multi-head Token Mixing + Per-token FFN`）；⑥ `AUC / GAUC / PCOC` 计算与负采样先验校准 $\text{logit}_{\text{cal}} = \text{logit} + \ln r$。
     - **方式**：Agent 负责搭好周边数据输入与 `unittest` 校验脚手架，将核心前向/指标逻辑控制在 10～30 行内，通过**关键步骤留空补全**或**讲透原理后由用户独立默写通过单测**的方式推进，实现“推项目 = 练手撕”。
     - *注：若某步用户明确指令“本次直接帮我写完跑通”，则按授权直接完成实现与验证，并在汇报中提炼核心公式供事后复盘。*
   - **实验现象归因**：跑出真实实验表后，引导用户结合日志数字复述指标变化背后的机理（如负采样后为何 `AUC` 不变而 `PCOC` 偏高），培养真实实验体感。
3. **验证练习门禁（硬性规则）**：
   - 每一步按上述二八定位设置轻量、高价值的验证练习（工程步考“设计原因问答 + 统计核验”，算法步考“核心算子实现/单测 + 实验现象复述”）。
   - 针对给出的验证练习，**必须主动询问用户是否已经完成，并检查用户的练习结果**。
   - **每一步只有完成了相关的验证和练习之后，才能够告知用户可以进行下一步**。
4. **复盘笔记持续维护（`docs/项目核心要点与复盘笔记.md`）**：
   - 每完成一个关键阶段（如数据统计报表核对、新模型实验对照表产出、核心指标归因或重要架构决策），须同步将真实数据洞察（如特征缺失/UNK 规律）、工程与算法决策原因（Why）及面试高频追问速答追加沉淀至 `docs/项目核心要点与复盘笔记.md`，并在对应待办清单打勾，保持与仓库实际进度一致。
5. **实事求是原则**：
   - 严格区分 **“已实现”“已运行”“已通过验收”“计划做”**，运行日志、报告数据与结论必须一一对应。
   - 发现计划与本地数据条件冲突时（如 `v2` 计划口语化提到的“时间切分”与本地无逐条时间戳的冲突），先明确事实并给出合规调整方案；**严禁为赶进度编造指标、完成记录或模型提升**。
   - 保留用户已有代码、笔记与未提交修改；修改范围严格限定在当前任务内，发现问题时先指出原因。

---

## 4. 数据处理与实验协议红线（防泄漏 / 防错配）

### 4.1 切分、时间戳与子集采样
- **时间边界事实**：官方说明原始 `train` / `test` 已按时间顺序划分（train 早于 test），**必须保留原始 train/test 边界，严禁合并后重新随机划分**。本地 CSV **没有逐条时间戳字段**，严禁将 `sample_id`、文件行号、压缩包元数据或历史特征排列顺序当作时间戳，不得声称自行完成了逐条时间切分。
- **验证集划分**：仅从原始 `train` 内部按稳定哈希算法（如 BLAKE2b + 固定种子，禁用随进程变化的内置 `hash()`）分组划出 `validation`（如 `data_v1` 按 `common_feature_id` 分组，或新协议按用户组）。在报告中须准确表述为分组划分及其局限（按 `common_feature_id` 分组不等于 `101` 用户完全隔离）。
- **开发子集升级约定**：
  - `configs/data_v1.json` 保留历史对照语义（按 `(source_split, sample_id)` 抽取 2.5% 曝光，`negative_sampling: "none"`）。
  - **已确认正式开发集采用方案 A**：新建 `configs/data_v2.json` 并生成独立协议 SHA256 指纹，**按用户 `101` 哈希抽取 10% 用户的所有样本**（保留完整用户上下文以支撑 `GAUC` 与高低活用户分群）；显式规定缺少 `101` 域公共记录的回退分桶策略（回退按 `common_feature_id` 哈希），不得覆盖篡改 `data_v1.json`。
- **等概率子集 vs 负例下采样**：用于加速开发的等概率子集抽样（正负例同比例保留）与仅下采样负例必须严格区分。做负采样与先验校准实验时，**仅对 `train` 的负例按保留概率 $r$ 下采样，`validation` 和 `test` 绝不做按标签下采样**；不同采样协议的原始 LogLoss 不可直接混作模型结构对照。

### 4.2 异常清洗、特征编码与存储
- **标签链路异常**：先统计报告 `(click=0, conversion=1)` 等异常样本数量，再按协议显式隔离（`quarantine`）并记录，**严禁在底层解析器中静默丢弃**。
- **防统计泄漏**：特征词表、低频阈值（`min_frequency`）、截断长度与归一化统计量**仅在最终 `train` 集合上拟合**；`validation` / `test` 只读应用固定词表，并统计未知类别（`UNK`）比例与域缺失（`MISSING`）比例。
- **保留索引语义分离**：每个特征域独立词表，严格区分 `PAD=0`（批内变长补齐，不参与计算）、`UNK=1`（域存在但具体 ID 未入训练词表）、`MISSING=2`（关联后整条样本缺失该特征域），三者不可混用。
- **多值与权重保留**：稀疏特征保留 `(field_id, feature_id, value)` 完整列表，严禁用字典单值赋值覆盖同域多值；类别 ID 不当连续数值，浮点 `value` 不擅自臆断为原始整数行为次数。
- **解耦存储防膨胀**：预处理产物采用分片 Parquet（如存放于 `data/processed/<protocol_name>/`），**优先保持 `samples` 与 `common` 分离并通过索引复用**，避免将数百条公共特征重复展开复制到千万级曝光行中；附带保存词表、schema、协议指纹与统计报告。

### 4.3 模型训练、DIN 边界与评估准则
- **训练前健全性检查（Sanity Check）**：正式训练前必须先验证单个/小批次的张量 `shape`、索引取值范围、标签与输入特征严格分离、Loss 有限（非 NaN/Inf）、梯度正常反传以及**小批次过拟合（Overfit tiny batch）**能力。
- **任务定义与指标口径**：
  - `CTR`：全曝光空间预测 `click=1`；类别不平衡下不以 Accuracy 作为主要结论。
  - `CVR`：点击条件 `click=1` 下预测 `conversion=1`；**CVR 条件评估指标仅在点击样本子集上计算**，严禁把未点击样本的 `conversion=0` 当作点击后未转化负样本评价 CVR。
  - `CTCVR`：全曝光空间预测 `click=1 & conversion=1`；ESMM 满足 `pCTCVR = pCTR × pCVR`，标准训练在全曝光空间监督 `CTR` 与 `CTCVR`（注意监控乘法/除法数值稳定性）。
  - `GAUC`：按用户 `101` 分组计算单用户 AUC 后按曝光数（或点击数，需在报告中注明权重口径）加权平均；自动剔除缺失 `101` 或组内只有单一标签的用户，并**同时汇报参与计算的有效用户比例与样本覆盖率**。
  - `PCOC`（Predicted Click Over Click）：预估概率总和与真实正例总和之比（$\sum \hat{y}_i / \sum y_i$，理想值为 `1.0`），用于度量预估校准度及检验负采样/ESMM 下的概率漂移。
  - **分群评估**：除全局指标外，按用户在训练集中的活跃度/曝光频次拆分**冷启动/低活用户 vs 高活用户**子群指标，避免单一全局 AUC 掩盖长尾短板。
  - 若小样本子集中某评估集合转化正例不足或只有单一类别，如实报告样本量与不可计算原因，严禁伪造指标。
- **DIN 注意力机制表述规范**：Ali-CCP 的用户历史域（`109_14` 类目、`110_14` 店铺、`127_14` 品牌、`150_14` 意图）记录的是过去两周交互实体及累积权重，**无事件级先后时间戳**。实现 DIN 时应对齐候选商品对应域（`206`/`207`/`216`/`210`）做带 Padding Mask 的 **Target Attention（基于候选目标的软注意力集合聚合）**，不得声称还原了严格时间先后顺序的序列演化。
- **公平对照**：模型横向对比必须锁定同一协议 SHA256 指纹与评估集合，完整记录**随机种子、参数量、训练预算（epoch/batch size）、单 epoch 耗时与真实指标**；使用 `validation` 调参，`test` 仅用于选定方案的最终评估。

---

## 5. 目录职责与 Git 版本控制规范

### 5.1 目录结构约定
- `configs/`：数据协议与模型实验配置（JSON/YAML，纳入版本控制）。
- `src/data/`：原始压缩包与 CSV（`.gitignore` 已忽略）+ `README.md` + 数据解析/协议/索引/编码模块（`ali_ccp.py`, `protocol.py`, `common_index.py` 等）。**严禁将任何派生数据或报告写入 `src/data/`**。
- `src/models/`、`src/train/`、`src/metrics/`：按模块推进逐步添加，不提前创建空壳文件。
- `scripts/`：可复现命令行入口（统一支持从项目根目录以 `python -m scripts.<name>` 调用）。
- `tests/`：`unittest` 单元测试，每次新增或修改核心数据/模型逻辑需同步补充测试。
- `docs/` & `exercise/`：分步学习指南、核心要点与复盘笔记（`docs/项目核心要点与复盘笔记.md`）及用户的验证练习记录。
- `reports/`：轻量级 Markdown / JSON 审计与实验结果报告（可纳入版本控制）。
- `data/processed/` & `artifacts/`：派生索引、分片 Parquet、词表、模型权重与训练日志（均被 `.gitignore` 忽略，不入库）。

### 5.2 Git 与安全铁律
- 每次提交前先检查 `git status` 与 `git diff`，仅暂存当前任务相关文件，保留用户其他未提交改动；提交信息需清晰说明具体变更。
- 新增中间产物或缓存目录时，先核对 `.gitignore` 忽略规则，严禁将原始 CSV、Parquet、SQLite 索引、模型权重（`.pt`/`.ckpt`）或日志提交入库。
- 本机仓库已配置本地 `core.sshCommand`（使用 `/home/wy/.ssh/id_ed25519_github`）；严禁读取输出私钥内容或将本机凭据写入仓库。
- 修改文件不代表自动提交或推送；仅在用户明确要求时执行 `git commit` / `git push` / 分支合并，未经明确指令严禁 `--force` 推送、重写远程历史或删除分支。
