import os
import sys
import re
import json
import logging
import time
from pathlib import Path
from typing import List, Dict, Optional

import click
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from openai import OpenAI
import httpx

load_dotenv()
sys.path.append(os.getenv('PROJ_DIR', ''))

# --- paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
GROUND_TRUTH_DIR = PROJECT_ROOT / "data" / "ground_truth"
ANNOTATIONS_DIR = GROUND_TRUTH_DIR / "annotations"
SOURCE_DIR = PROJECT_ROOT / "data" / "raw" / "repos" / "extracted"
LOG_FILE = GROUND_TRUTH_DIR / "annotation.log"

# --- logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(),
    ]
)
logger = logging.getLogger("llm_annotate")

# --- LLM client ---
def get_llm_client() -> OpenAI | None:
    base_url = os.getenv("LLM_BASEURL", "")
    api_key = os.getenv("LLM_APIKEY", "")
    if not base_url or not api_key:
        return None
    return OpenAI(
        base_url=base_url,
        api_key=api_key,
        http_client=httpx.Client(timeout=httpx.Timeout(30.0, connect=10.0)),
    )


# Smell catalog (18 types)
SMELL_CATALOG = """
18种Pipeline Smell类型：

顺序类 (ORDER):
- DATA_LEAKAGE: 在train_test_split之前对整个数据集进行标准化/编码等操作，导致测试集信息泄露
- MISSING_EVALUATION: 缺少模型评估步骤，训练后未测试模型性能
- MODULE_ORDER_VIOLATION: 模块顺序不当，如加载数据前就进行预处理

冗余类 (REDUNDANCY):
- REPEATED_TRANSFORM: 同一数据转换操作重复执行
- EXCESSIVE_COPY: 不必要的多次copy操作，增加内存使用
- REDUNDANT_OPERATION: 存在冗余或无意义的操作

缺失类 (MISSING):
- MISSING_RANDOM_SEED: 涉及随机性的操作（如train_test_split, KFold）未设置random_state
- MISSING_VALIDATION: 缺少数据验证或异常值处理
- MISSING_DATA_PROFILING: 未进行数据探索性分析（如describe(), info()）

性能类 (PERFORMANCE):
- INEFFICIENT_AGGREGATION: 使用低效的数据聚合方式
- UNNECESSARY_MATERIALIZATION: 不必要的中间结果物化，增加内存占用
- LARGE_DATA_FRAME_OPERATION: 对大数据集进行危险操作（如未分块的apply）

结构类 (STRUCTURE):
- CIRCULAR_DEPENDENCY: 模块间存在循环依赖
- IMPROPER_MODULE_COHESION: 单个模块职责过多，缺乏内聚性
- PIPELINE_FRAGMENTATION: Pipeline逻辑分散在多个模块中，难以维护

可复现性 (REPRODUCIBILITY):
- HARDCODED_PARAMETERS: 超参数硬编码在代码中
- LACK_OF_VERSION_CONTROL: 未记录代码/数据版本
- NON_DETERMINISTIC_ORDER: 使用无序数据结构导致结果不可复现
"""


ANNOTATION_PROMPT = """\
你是一个代码质量分析专家，擅长识别机器学习Pipeline中的代码异味（Smell）。

{catalog}

请仔细阅读以下Python代码，找出其中存在的Pipeline Smell。

输出要求：
1. 每行一个Smell，格式为：SmellType:行号:简短描述
2. 行号必须准确，找到Smell所在的关键行
3. 描述要简短，用中文说明问题所在
4. 如果代码中没有发现任何Smell，输出：NONE

示例输出格式：
DATA_LEAKAGE:15:在train_test_split之前对整个数据集进行了StandardScaler
MISSING_RANDOM_SEED:28:train_test_split未设置random_state参数
HARDCODED_PARAMETERS:45:RandomForest的n_estimators硬编码为100
NONE

代码：
```python
{code}
```"""


def parse_smell_line(line: str) -> Optional[Dict]:
    """Parse a smell annotation line from LLM output."""
    line = line.strip()
    if not line or line == "NONE":
        return None

    # Format: SmellType:line_number:description
    match = re.match(r"^([A-Z_]+):(\d+):(.+)$", line)
    if not match:
        logger.warning("Could not parse line: %s", line)
        return None

    smell_type, line_number, description = match.groups()

    # Validate smell_type (basic check)
    if not re.match(r"^[A-Z_]+$", smell_type):
        logger.warning("Invalid smell type: %s", smell_type)
        return None

    return {
        'smell_type': smell_type,
        'line_number': int(line_number),
        'description': description.strip(),
    }


def annotate_with_llm(
    client: OpenAI,
    model: str,
    code: str,
    max_retries: int = 3,
) -> List[Dict]:
    """Annotate code with LLM and return detected smells."""
    prompt = ANNOTATION_PROMPT.format(
        catalog=SMELL_CATALOG,
        code=code,
    )

    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=2000,
            )

            output = resp.choices[0].message.content.strip()

            # Parse output
            smells = []
            for line in output.split('\n'):
                parsed = parse_smell_line(line)
                if parsed:
                    smells.append(parsed)

            return smells

        except Exception as e:
            logger.warning("LLM request failed (attempt %d/%d): %s", attempt + 1, max_retries, e)
            time.sleep(2 * (attempt + 1))

    return []


def validate_smell_type(smell_type: str) -> bool:
    """Check if smell_type is valid."""
    # Allow all uppercase with underscores (covers all 18 types)
    return bool(re.match(r"^[A-Z_]+$", smell_type))


def load_source_code(kernel_id: str) -> str | None:
    """Load source code from extracted directory."""
    source_path = SOURCE_DIR / f"{kernel_id}.py"
    if not source_path.exists():
        logger.error("Source file not found: %s", source_path)
        return None
    with open(source_path, 'r', encoding='utf-8') as f:
        return f.read()


def update_annotation_file(
    kernel_id: str,
    smells: List[Dict],
    annotator: str = "LLM-Assisted",
):
    """Update ground truth annotation file with detected smells."""
    gt_path = ANNOTATIONS_DIR / f"{kernel_id}_gt.json"

    if not gt_path.exists():
        logger.error("Ground truth file not found: %s", gt_path)
        return False

    with open(gt_path, 'r', encoding='utf-8') as f:
        template = json.load(f)

    # Update annotator and date
    from datetime import date
    template['annotator'] = annotator
    template['annotation_date'] = date.today().isoformat()

    # Convert smells to the required format
    template['smells'] = []
    for smell in smells:
        if not validate_smell_type(smell['smell_type']):
            logger.warning("Skipping invalid smell type: %s", smell['smell_type'])
            continue

        smell_annotation = {
            'id': f"{template['file_path']}:{smell['line_number']}:{smell['smell_type']}",
            'smell_type': smell['smell_type'],
            'file_path': template['file_path'],
            'line_number': smell['line_number'],
            'severity': 'MEDIUM',  # Default, could be refined
            'category': 'UNKNOWN',  # Default, could be mapped
            'description': smell['description'],
            'affected_nodes': [],
        }
        template['smells'].append(smell_annotation)

    # Save updated template
    with open(gt_path, 'w', encoding='utf-8') as f:
        json.dump(template, f, indent=2, ensure_ascii=False)

    return True


def run_annotation(
    limit: int | None = None,
    annotator: str = "LLM-Assisted",
):
    """
    Run LLM-assisted annotation on all ground truth template files.

    Args:
        limit: Maximum number of files to annotate (None for all)
        annotator: Annotator name
    """
    llm_client = get_llm_client()
    if llm_client is None:
        logger.error("LLM client not initialized. Please check environment variables.")
        return

    llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini")

    # Get all annotation files
    gt_files = list(ANNOTATIONS_DIR.glob("*_gt.json"))
    logger.info("Found %d ground truth template files", len(gt_files))

    # Sort by kernel_id
    gt_files.sort(key=lambda x: x.stem.rsplit('_gt')[0])

    if limit is not None and len(gt_files) > limit:
        gt_files = gt_files[:limit]
        logger.info("Limited to %d files", len(gt_files))

    # Annotate each file
    stats = {'success': 0, 'failed': 0, 'skipped': 0, 'smells_found': 0}

    with tqdm(gt_files, desc="Annotating", unit="file") as pbar:
        for gt_file in pbar:
            kernel_id = gt_file.stem.replace('_gt', '')

            # Check if already annotated
            try:
                with open(gt_file, 'r', encoding='utf-8') as f:
                    template = json.load(f)
                    # Skip if smells list is not empty (already annotated)
                    if template.get('smells'):
                        stats['skipped'] += 1
                        pbar.set_postfix(skipped=stats['skipped'])
                        continue
            except Exception as e:
                logger.warning("Could not check %s: %s", gt_file, e)

            # Load source code
            code = load_source_code(kernel_id)
            if code is None:
                stats['failed'] += 1
                pbar.set_postfix(failed=stats['failed'])
                continue

            try:
                # Annotate with LLM
                smells = annotate_with_llm(llm_client, llm_model, code)

                # Update annotation file
                if update_annotation_file(kernel_id, smells, annotator):
                    stats['success'] += 1
                    stats['smells_found'] += len(smells)
                    pbar.set_postfix(
                        success=stats['success'],
                        smells=stats['smells_found'],
                    )
                else:
                    stats['failed'] += 1
                    pbar.set_postfix(failed=stats['failed'])

            except Exception as e:
                logger.error("Error annotating %s: %s", kernel_id, e)
                stats['failed'] += 1
                pbar.set_postfix(failed=stats['failed'])

    logger.info(
        "Annotation complete. Success: %d, Failed: %d, Skipped: %d, Total smells: %d",
        stats['success'], stats['failed'], stats['skipped'], stats['smells_found']
    )


@click.command()
@click.option('--limit', '-n', default=None, type=int,
              help='Maximum number of files to annotate (None for all)')
@click.option('--annotator', default='LLM-Assisted',
              help='Annotator name (default: LLM-Assisted)')
def main(limit: int | None, annotator: str):
    """Run LLM-assisted annotation on ground truth templates."""
    run_annotation(limit=limit, annotator=annotator)


if __name__ == "__main__":
    main()
