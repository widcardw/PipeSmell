import os
import sys
import re
import csv
import time
import logging
from pathlib import Path
from collections import defaultdict

import click
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from openai import OpenAI
import httpx

load_dotenv()
sys.path.append(os.getenv('PROJ_DIR', ''))

# --- paths ---
PROJECT_ROOT = Path(os.getenv('PROJ_DIR')) # type: ignore

CODE_CSV = PROJECT_ROOT / "data" / "raw" / "repos" / "DistilKaggle" / "dataset" / "code.csv"
EXTRACTED_DIR = PROJECT_ROOT / "data" / "raw" / "repos" / "extracted"
RESULT_CSV = EXTRACTED_DIR / "is_ml_pipeline.csv"

# --- logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("dk_extractor")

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

ML_PIPELINE_PROMPT = """\
You are an expert in machine learning. Given the following Python code extracted from a Jupyter Notebook (Kaggle kernel), determine whether it implements an **ML Pipeline**.

An ML Pipeline typically includes at least two of the following stages:
1. Data loading / ingestion (e.g., pd.read_csv, loading datasets)
2. Data preprocessing / feature engineering (e.g., scaling, encoding, imputation, feature selection)
3. Model training / fitting (e.g., .fit(), model training loops)
4. Model evaluation / prediction (e.g., .predict(), cross_val_score, accuracy_score)
5. Model inference / deployment

Code that ONLY does the following is NOT considered an ML Pipeline:
- Pure data visualization / EDA without modeling
- Only loading data without any transformation or modeling
- Only importing libraries without actual usage

Answer with exactly "Yes" or "No" on the first line. Do not add any explanation.

Code:
```python
{code}
```"""

# --- keyword-based heuristic for pre-filtering ---
ML_KEYWORDS = [
    "read_csv", "read_excel", "read_json", "load_dataset", "load_data",
    "StandardScaler", "MinMaxScaler", "LabelEncoder", "OneHotEncoder",
    "SimpleImputer", "train_test_split", "cross_val_score", "GridSearchCV",
    "fit(", "predict(", ".transform(", "LinearRegression", "LogisticRegression",
    "RandomForest", "XGBoost", "LGBM", "GradientBoosting",
    "SVC", "SVR", "KMeans", "DecisionTree",
    "neural_network", "Sequential(", "compile(", "torch.nn",
    "accuracy_score", "f1_score", "mean_squared_error", "roc_auc_score",
]

MODEL_KEYWORDS = [
    "sklearn", "tensorflow", "torch", "keras", "xgboost",
    "lightgbm", "fit(", "predict(",
]


def keyword_check(code: str) -> bool | None:
    """Return True if clearly ML, False if clearly not, None if uncertain."""
    code_lower = code.lower()
    hits = [kw for kw in ML_KEYWORDS if kw.lower() in code_lower]
    if len(hits) >= 3:
        return True
    has_model = any(k in code_lower for k in MODEL_KEYWORDS)
    if not has_model:
        return False
    return None


def llm_check(client: OpenAI, model: str, code: str, max_chars: int = 8000) -> str:
    """Ask LLM if the code is an ML Pipeline. Returns 'Yes', 'No', or 'Failed'."""
    truncated = code[:max_chars] if len(code) > max_chars else code
    prompt = ML_PIPELINE_PROMPT.format(code=truncated)
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=10,
            )
            assert resp.choices[0].message.content
            answer = resp.choices[0].message.content.strip()
            if re.match(r"^Yes", answer, re.IGNORECASE):
                return "Yes"
            if re.match(r"^No", answer, re.IGNORECASE):
                return "No"
            return "Failed"
        except Exception as e:
            logger.warning("LLM request failed (attempt %d/3): %s", attempt + 1, e)
            time.sleep(2 * (attempt + 1))
    return "Failed"


def load_existing_results() -> set[str]:
    """Load already-processed kernel_ids from result CSV."""
    processed: set[str] = set()
    if RESULT_CSV.exists():
        with open(RESULT_CSV, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                processed.add(row["kernel_id"])
    return processed


def append_result(kernel_id: str, is_ml_pipeline: str):
    """Append a single result row to the CSV."""
    file_exists = RESULT_CSV.exists()
    with open(RESULT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["kernel_id", "is_ml_pipeline"])
        writer.writerow([kernel_id, is_ml_pipeline])


def _kernel_sort_key(kid: str):
    """Sort key for kernel_id: numeric ids first (sorted numerically), then string ids."""
    if kid.isdigit():
        return (0, int(kid), "")
    return (1, 0, kid)


def preprocess_cell(cell: str):
    if cell.startswith('!'):
        lines = cell.split('\n')
        return '\n'.join('# ' + line for line in lines)
    if cell.startswith('%'):
        return '# ' + cell
    if cell.startswith('display('):
        return '# ' + cell
    if cell.strip() == 'nan':
        return ''
    return cell


def flush_kernel(
    kid: str,
    cells: dict[str, str],
    *,
    skip_save: bool,
    skip_save_non_ml: bool,
    use_llm: bool,
    llm_client: OpenAI | None,
    llm_model: str,
    stats: dict[str, int],
):
    """Concatenate, save, classify a single kernel and append result."""
    sorted_indices = sorted(cells.keys(), key=_kernel_sort_key)
    code = "\n".join(preprocess_cell(cells[idx]) for idx in sorted_indices)

    try:
        if not code.strip():
            append_result(kid, "No")
            stats["No"] += 1
            return

        llm_called = False
        kw_result = keyword_check(code)
        logger.info({'kw': kw_result})
        if kw_result is True:
            is_ml = "Yes"
        elif kw_result is False:
            is_ml = "No"
        # elif use_llm and llm_client is not None:
        #     is_ml = llm_check(llm_client, llm_model, code)
        #     llm_called = True
        else:
            is_ml = "No"

        if is_ml == 'Yes' and use_llm and llm_client is not None and not llm_called:
            is_ml = llm_check(llm_client, llm_model, code)

        if is_ml != 'Yes' and skip_save_non_ml:
            pass
        elif not skip_save:
            out_path = EXTRACTED_DIR / f"{kid}.py"
            out_path.write_text(code, encoding="utf-8")

        append_result(kid, is_ml)
        stats[is_ml] += 1
    except Exception as e:
        logger.error("Error processing kernel %s: %s", kid, e)
        append_result(kid, "Failed")
        stats["Failed"] += 1


# --- main extraction logic ---
def extract_and_classify(
    limit: int | None = None,
    use_llm: bool = True,
    skip_save: bool = False,
    skip_save_non_ml: bool = False,
):
    """
    Single-pass streaming extraction.

    Since kernel_ids in code.csv are mostly adjacent and increasing,
    we buffer cells for the current kernel, flush when kernel_id changes.
    With --limit, we stop once we've processed enough kernels.
    """
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)

    processed = load_existing_results()
    logger.info("Already processed %d kernels, resuming...", len(processed))

    llm_client = None
    llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    if use_llm:
        llm_client = get_llm_client()
        if llm_client is None:
            logger.warning("LLM credentials not set, falling back to keyword-only mode")
            use_llm = False

    stats = {"Yes": 0, "No": 0, "Failed": 0}
    newly_processed = 0  # count of kernels processed in this run

    # Buffer for the current kernel being accumulated
    current_kid: str | None = None
    current_cells: dict[str, str] = {}

    def flush_current():
        """Flush the buffered kernel."""
        nonlocal current_kid, current_cells, newly_processed
        if current_kid is None:
            return
        flush_kernel(
            current_kid, current_cells,
            skip_save=skip_save, use_llm=use_llm,
            llm_client=llm_client, llm_model=llm_model,
            stats=stats, skip_save_non_ml=skip_save_non_ml,
        )
        newly_processed += 1
        current_kid = None
        current_cells = {}

    logger.info("Reading %s ...", CODE_CSV)
    chunk_iter = pd.read_csv(
        CODE_CSV, chunksize=50000,
        usecols=["kernel_id", "cell_index", "source"],
        dtype={"kernel_id": str, "cell_index": str},
    )
    estimated_chunks = 88_000_000 // 50000

    with tqdm(desc="Extracting", total=estimated_chunks, unit="chunk") as pbar:
        for chunk in chunk_iter:
            for _, row in chunk.iterrows():
                kid = row["kernel_id"]
                cid = row["cell_index"]

                if kid != current_kid:
                    # New kernel: flush the previous one
                    if current_kid is not None and current_kid not in processed:
                        flush_current()

                    # Check limit after flush
                    if limit is not None and newly_processed >= limit:
                        logger.info("Limit of %d kernels reached, stopping.", limit)
                        pbar.close()
                        logger.info("Done. Results: %s", stats)
                        logger.info("Results saved to %s", RESULT_CSV)
                        return

                    # Reset for new kernel
                    current_kid = kid
                    current_cells = {}

                # Accumulate cell (skip if already processed)
                if kid not in processed:
                    current_cells[cid] = str(row["source"])

            pbar.update(1)

    # Flush the last kernel
    if current_kid is not None and current_kid not in processed:
        flush_current()

    logger.info("Done. Results: %s", stats)
    logger.info("Results saved to %s", RESULT_CSV)


@click.command()
@click.option("--limit", "-n", default=None, type=int,
              help="Maximum number of NEW kernels to process (skips already-processed)")
@click.option("--no-llm", is_flag=True,
              help="Use keyword-based classification only (no LLM)")
@click.option("--skip-save", is_flag=True,
              help="Skip saving .py files (only classify)")
@click.option("--skip-save-non-ml", is_flag=True,
              help="If the kernel is not an ML pipeline, then skip saving it")
def main(limit: int | None, no_llm: bool, skip_save: bool, skip_save_non_ml: bool):
    """Extract ML pipeline Python files from DistilKaggle code.csv and classify them."""
    extract_and_classify(
        limit=limit,
        use_llm=not no_llm,
        skip_save=skip_save,
        skip_save_non_ml=skip_save_non_ml
    )


if __name__ == "__main__":
    main()
