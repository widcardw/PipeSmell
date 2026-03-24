# Ground Truth 标注计划

## 概述

本计划旨在对从 DistilKaggle 提取的 Python 文件进行 Pipeline Smell 标注，构建 Ground Truth 数据集，用于评估 PipeSmell 检测器的准确性。

## 当前状态

- **已提取文件数**: 543 个 Python 文件
- **文件来源**: DistilKaggle / `data/raw/repos/extracted/`
- **文件命名**: `{kernel_id}.py`（如 `12035725.py`）
- **目标 Ground Truth 目录**: `data/ground_truth/`
- **标注工具**: `tools/build_ground_truth.py`

## 目标规模

根据 `data/ground_truth/README.md` 的要求：

| 指标 | 目标 |
|------|------|
| 文件数量 | 200-300 个 |
| Smell 实例 | 1000-2000 个 |
| 每个 Smell 类型 | 至少 50 个实例 |

## 标注流程设计

### 阶段 1: 候选文件筛选（从 543 个中筛选 200-300 个）

**筛选标准**（参考 Ground Truth README）：

1. **代码行数**: 50-500 行（筛选掉太短和太长的文件）
2. **包含完整流程**: 至少包含 3 个 Pipeline 操作（数据加载 → 预处理 → 模型训练/评估）
3. **代码质量多样性**: 既包含有明显 Smell 的"坏"代码，也包含相对"干净"的代码
4. **去重**: 避免多个 kernel 来自同一原始 notebook（内容重复）

**实现方式**：

创建 `dk_extractor/screen_candidates.py`，功能：
- 遍历 `extracted/` 目录
- 读取每个 `.py` 文件的行数和关键词特征
- 输出候选列表 CSV: `candidates_screened.csv`，包含：
  - `kernel_id`, `file_path`, `line_count`, `has_data_loading`, `has_preprocessing`, `has_modeling`, `has_evaluation`, `score`
- 按 score 排序，手动选择 200-300 个

**关键词定义**：

| 类别 | 关键词 |
|------|--------|
| 数据加载 | `read_csv`, `read_excel`, `load_dataset`, `pd.read`, `open(` |
| 预处理 | `StandardScaler`, `MinMaxScaler`, `train_test_split`, `fit_transform`, `.transform(` |
| 建模 | `fit(`, `predict(`, `LinearRegression`, `RandomForest`, `SVC`, `torch.nn`, `Sequential(` |
| 评估 | `accuracy_score`, `f1_score`, `cross_val_score`, `predict_score` |

---

### 阶段 2: 生成 Ground Truth 模板文件

对选定的候选文件，生成初始的 Ground Truth JSON 模板。

**实现方式**：

创建 `dk_extractor/generate_gt_templates.py`，功能：
- 读取 `candidates_screened.csv`
- 对每个选中的文件：
  - 使用 `tools/build_ground_truth.py` 中的 `GroundTruthBuilder` 创建模板
  - 填充 `file_path`, `annotator`, `annotation_date`（设为当前日期）
  - 生成空的 `smells: []` 列表
- 保存到 `data/ground_truth/annotations/{kernel_id}_gt.json`

**输出结构示例**：

```json
{
  "file_path": "data/raw/repos/extracted/12035725.py",
  "annotator": "待填写",
  "annotation_date": "2026-03-24",
  "smells": []
}
```

---

### 阶段 3: 人工标注或 LLM 辅助标注

提供两种标注路径，供选择：

#### 路径 A: 纯人工标注（小规模、高质量）

1. 使用 `tools/build_ground_truth.py` 的交互式模式
2. 逐个打开 `data/ground_truth/annotations/{kernel_id}_gt.json`
3. 对照源文件 `data/raw/repos/extracted/{kernel_id}.py` 进行标注
4. 工具会显示 18 种 Smell 类型的目录

**优点**：标注质量高、可控
**缺点**：耗时较长

#### 路径 B: LLM 辅助标注（大规模、快速）**推荐**

创建 `dk_extractor/annotate_program.py`，功能：

1. **读取模板文件**: 遍历 `data/ground_truth/annotations/` 下的 `*_gt.json`
2. **LLM 标注**: 对每个文件，调用 LLM API 自动标注 Smell
3. **标注 Prompt 设计**:

```
你是一个代码质量分析专家。给定一个Python ML Pipeline代码，请找出其中存在的Pipeline Smell。

18种Smell类型：
- DATA_LEAKAGE: 在train_test_split之前对整个数据集进行标准化/编码
- MISSING_RANDOM_SEED: 涉及随机性的操作未设置random_state
- MISSING_VALIDATION: 缺少模型验证步骤
- ...
（完整列表见 src/smells/taxonomy.py）

输出格式：每行一个Smell，格式为：
SmellType:行号:描述

例如：
DATA_LEAKAGE:15:在train_test_split之前对整个数据集进行了StandardScaler
MISSING_RANDOM_SEED:28:train_test_split未设置random_state参数

如果没有Smell，输出：NONE

代码：
```python
{code}
```
```

4. **解析 LLM 返回**: 用正则提取 SmellType、行号、描述
5. **填充模板**: 将识别的 Smell 填入 JSON 的 `smells` 数组
6. **保存结果**: 覆盖原 JSON 文件

**LLM 接口**：
- 复用 `dk_extractor/extract.py` 中的 `get_llm_client()` 和环境变量
- 失败时标记为 `Failed`，写入日志供后续人工复查

**优点**：大幅提升效率，适合大规模标注
**缺点**：可能需要人工抽检质量

---

### 阶段 4: 标注验证与人工修正

无论采用路径 A 还是路径 B，都需要进行验证：

1. **运行检测器**: 使用 `src/cli.py detect` 对每个文件进行检测
2. **对比结果**: 将检测结果与人工/LLM 标注对比
3. **人工审查**:
   - 对于检测器未命中但标注存在的 Smell → 检查是否漏检
   - 对于检测器命中但标注不存在的 Smell → 检查是否误报
   - 调整 Ground Truth

**实现方式**：

创建 `dk_extractor/validate_annotations.py`，功能：
- 读取所有 Ground Truth JSON 文件
- 运行 PipeSmell 检测器
- 输出差异报告：
  - `only_in_gt.csv`: GT 有但检测器没有（漏检）
  - `only_in_detection.csv`: 检测器有但 GT 没有（误报）
- 提供人工审查界面

---

### 阶段 5: 合并 Ground Truth

使用现有的 `tools/build_ground_truth.py` 的合并功能：

```bash
python tools/build_ground_truth.py
# 选择 "3. 合并标注文件"
```

输入所有 `data/ground_truth/annotations/*.json` 文件，生成合并后的 `data/ground_truth/ground_truth.json`

---

### 阶段 6: 质量控制

为满足 Ground Truth README 中的质量要求：

1. **多人标注**（可选）:
   - 每个文件由 2 人独立标注（或 1 人工 + 1 LLM）
   - 使用 `tools/build_ground_truth.py` 支持多文件合并

2. **一致性检验**:
   - 计算两人的标注重合率（Jaccard Index）
   - 重合率要求 > 0.7

3. **最终审核**:
   - 对不一致的标注进行讨论并达成共识
   - 更新 Ground Truth

---

## 目录结构规划

```
dk_extractor/
├── README.md                 # 本文件（标注计划）
├── extract.py                # 已实现：从 DistilKaggle 提取代码
├── screen_candidates.py       # 新建：筛选候选文件
├── generate_gt_templates.py   # 新建：生成 Ground Truth 模板
├── annotate_program.py         # 新建：LLM 辅助标注
└── validate_annotations.py    # 新建：标注验证

data/
├── ground_truth/
│   ├── README.md                        # 已有：Ground Truth 说明
│   ├── ground_truth.json                # 最终合并的 GT
│   ├── annotations/                     # 单文件标注
│   │   ├── 12035725_gt.json
│   │   ├── 12063909_gt.json
│   │   └── ...
│   └── candidates_screened.csv          # 筛选后的候选列表
└── raw/repos/extracted/
    ├── 12035725.py                     # 提取的源代码
    ├── 12063909.py
    └── ...
```

---

## 实施步骤

| 步骤 | 脚本 | 输出 | 预计时间 |
|------|------|------|----------|
| 1 | `screen_candidates.py` | `candidates_screened.csv` | 5 分钟 |
| 2 | 人工选择 | 200-300 个候选文件 | 30 分钟 |
| 3 | `generate_gt_templates.py` | `annotations/*.json` | 5 分钟 |
| 4 | `annotate_program.py` 或人工标注 | 填充的 JSON 文件 | LLM: 2-3 小时 / 人工: 20-40 小时 |
| 5 | `validate_annotations.py` | 差异报告 | 1 小时 |
| 6 | 人工修正 | 更新的 JSON 文件 | 5-10 小时 |
| 7 | `tools/build_ground_truth.py` | `ground_truth.json` | 10 分钟 |
| 8 | 质量审核 | 最终 GT | 2-5 小时 |

**总工时估算**:
- LLM 辅助路径: 约 10-20 小时
- 纯人工路径: 约 35-55 小时

---

## 注意事项

1. **隐私保护**: 提取的代码来自 Kaggle 公开数据，但仍需检查是否包含 API Key、密码等敏感信息
2. **许可证遵守**: Kaggle 代码通常为公开可用的，但需保留原始 attribution
3. **备份**: 每个阶段完成后备份 `data/ground_truth/` 目录
4. **版本控制**: 使用 Git 跟踪 Ground Truth 的变更历史
5. **环境变量**: 确保 `.env` 中配置了 LLM 接口信息（`LLM_BASEURL`, `LLM_APIKEY`, `LLM_MODEL`）

---

## 下一步

开始实施阶段 1，创建 `dk_extractor/screen_candidates.py`。
