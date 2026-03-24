# 从 DistilKaggle 提取 ML Pipeline Python 文件

## 背景

DistilKaggle 的 `code.csv` 包含约 8800 万行代码单元格记录，来自 Kaggle Jupyter Notebook。每行记录一个代码单元格（code cell），属于某个 kernel（notebook）。本工具的目标是：将每个 kernel 的代码单元格按顺序拼接为完整的 Python 脚本，并筛选出属于 ML Pipeline 的脚本。

## 初步要求

在 `dk_extractor/` 文件夹下编写，使用 `click` 库做 CLI 适配。

**注意**：这里的"注入"是指 `dk_extractor/` 下自己编写的可执行脚本的头部，不是注入到提取出的 `.py` 文件中。在每个可执行的脚本文件头部添加以下内容：

```python
import os
import sys
from dotenv import load_dotenv
load_dotenv()
sys.path.append(os.getenv('PROJ_DIR', ''))
```

## 主要逻辑

### 1. 读取并拼接代码

读取 `data/raw/repos/DistilKaggle/dataset/code.csv` 文件。

**数据规模**：该文件约 3.6GB，8800 万行，必须使用分块读取（建议 `chunksize=5000` 或更大）。

**CSV 列结构**：
| 列名 | 说明 |
|------|------|
| `kernel_id` | Notebook 的唯一标识（整数） |
| `cell_index` | 代码单元格在该 notebook 中的顺序索引 |
| `source` | 代码单元格的源代码文本 |
| `output_type` | 输出类型 |
| `execution_count` | 执行计数 |

**拼接规则**：
- 按 `kernel_id` 分组，同一 kernel_id 内按 `cell_index` 升序排序
- 用 `\n` 拼接各单元格的 `source`，形成完整代码
- kernel_id 相同的行大多相邻，但**不能完全依赖此假设**，应显式排序
- 保存到 `data/raw/repos/extracted/{kernel_id}.py`（目录不存在时自动创建）

### 2. ML Pipeline 判断

使用预定义规则或 LLM 接口判断提取出的代码是否属于 ML Pipeline 任务。

#### LLM 方式（推荐）

- 使用 OpenAI Compatible 接口，环境变量：`LLM_BASEURL`, `LLM_APIKEY`, `LLM_MODEL`，通过 `load_dotenv()` 加载后用 `os.getenv(...)` 获取
- **Prompt 设计要点**：
  - 让模型在回答开头直接输出 `Yes` 或 `No`，不要给出解释
  - 用正则 `^(Yes|No)` 或简单的 `strip().startswith('Yes')` 来解析返回值
  - 在 prompt 中给出 ML Pipeline 的判断标准，例如：代码中是否包含数据加载、预处理、模型训练/推理等典型 ML 流程；仅包含数据可视化、EDA 探索性分析的代码不算 ML Pipeline
- 每个判断请求建议设置合理的 timeout，并在失败时标记为 `Failed`

#### 预定义规则方式（备选）

- 基于关键词匹配的快速判断，例如检测是否同时包含 `import` 语句、数据处理 API（如 `pandas`、`numpy`）和模型相关 API（如 `sklearn`、`tensorflow`、`torch`、`fit`、`predict` 等）
- 可作为 LLM 的前置过滤器，仅对不确定的样本调用 LLM

### 3. 结果记录

维护一个列表记录每个 kernel 的判断结果，每个元素格式为：

```python
{'kernel_id': ..., 'is_ml_pipeline': 'Yes/No/Failed'}
```

最终保存/追加到 `data/raw/repos/extracted/is_ml_pipeline.csv` 文件中。CSV 表头为 `kernel_id,is_ml_pipeline`。

### 4. 批量处理与恢复机制

- 支持设置处理上限（如 `--limit 500`），限制最多处理的 kernel 数量
- **Resume 机制**：启动时检查 `is_ml_pipeline.csv` 是否已存在已有记录，跳过已处理的 kernel_id，从上次结束的位置继续
- 显示处理进度（如进度条或计数器），便于监控长时间运行的任务

### 5. 错误处理

- 对每个 kernel 的处理做好 `try/except`，单个 kernel 处理失败不影响整体流程
- LLM 请求失败（网络超时、API 限流等）应重试 1-2 次，仍失败则标记为 `Failed` 并跳过
- CSV 读取异常、文件写入异常等也需要捕获并记录

## 使用方式

```sh
# 处理 500 个 kernel（使用 LLM 分类）
python dk_extractor/extract.py --limit 500 --skip-save-non-ml

# 仅关键词分类，不保存文件
python dk_extractor/extract.py --limit 100 --no-llm --skip-save --skip-save-non-ml

# 从上次中断处继续
python dk_extractor/extract.py --limit 10000 --no-llm --skip-save-non-ml
```
