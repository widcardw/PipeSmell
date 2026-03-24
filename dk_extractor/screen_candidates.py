import os
import sys
import csv
import logging
from pathlib import Path
from typing import Dict, List, Set

import click
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()
sys.path.append(os.getenv('PROJ_DIR', ''))

# --- paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXTRACTED_DIR = PROJECT_ROOT / "data" / "raw" / "repos" / "extracted"
GROUND_TRUTH_DIR = PROJECT_ROOT / "data" / "ground_truth"
OUTPUT_CSV = GROUND_TRUTH_DIR / "candidates_screened.csv"

# --- logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("candidate_screen")

# --- keyword sets for detection ---
DATA_LOADING_KEYWORDS = [
    "read_csv", "read_excel", "read_json", "read_parquet",
    "load_dataset", "load_data", "pd.read", "open(", "pd.read_csv",
]

PREPROCESSING_KEYWORDS = [
    "StandardScaler", "MinMaxScaler", "RobustScaler",
    "LabelEncoder", "OneHotEncoder", "OrdinalEncoder",
    "SimpleImputer", "IterativeImputer", "KNNImputer",
    "train_test_split", "StratifiedKFold", "KFold",
    "fit_transform", ".transform(", ".fit(", "scale(",
]

MODELING_KEYWORDS = [
    "fit(", "predict(", ".fit(", "score(",
    "LinearRegression", "LogisticRegression",
    "RandomForestClassifier", "RandomForestRegressor",
    "GradientBoostingClassifier", "GradientBoostingRegressor",
    "XGBClassifier", "XGBRegressor",
    "LGBMClassifier", "LGBMRegressor",
    "SVC", "SVR", "DecisionTreeClassifier", "DecisionTreeRegressor",
    "KMeans", "AgglomerativeClustering", "DBSCAN",
    "Sequential(", "torch.nn", "tensorflow", "keras", "compile(",
]

EVALUATION_KEYWORDS = [
    "accuracy_score", "precision_score", "recall_score", "f1_score",
    "mean_squared_error", "mean_absolute_error", "r2_score",
    "roc_auc_score", "confusion_matrix", "classification_report",
    "cross_val_score", "GridSearchCV", "RandomizedSearchCV",
]


def contains_keywords(code: str, keywords: List[str]) -> bool:
    """Check if code contains any of the keywords."""
    code_lower = code.lower()
    return any(kw.lower() in code_lower for kw in keywords)


def count_keywords(code: str, keywords: List[str]) -> int:
    """Count occurrences of keywords in code."""
    code_lower = code.lower()
    return sum(1 for kw in keywords if kw.lower() in code_lower)


def analyze_file(file_path: Path) -> Dict:
    """Analyze a Python file and return its characteristics."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            code = f.read()

        line_count = len(code.splitlines())

        has_data_loading = contains_keywords(code, DATA_LOADING_KEYWORDS)
        has_preprocessing = contains_keywords(code, PREPROCESSING_KEYWORDS)
        has_modeling = contains_keywords(code, MODELING_KEYWORDS)
        has_evaluation = contains_keywords(code, EVALUATION_KEYWORDS)

        # Count pipeline operations
        op_count = sum([
            1 if has_data_loading else 0,
            1 if has_preprocessing else 0,
            1 if has_modeling else 0,
            1 if has_evaluation else 0,
        ])

        # Calculate a relevance score (0-4)
        # Higher score = more complete pipeline
        score = op_count

        return {
            'kernel_id': file_path.stem,
            'file_path': str(file_path),
            'line_count': line_count,
            'has_data_loading': has_data_loading,
            'has_preprocessing': has_preprocessing,
            'has_modeling': has_modeling,
            'has_evaluation': has_evaluation,
            'op_count': op_count,
            'score': score,
        }
    except Exception as e:
        logger.error("Error analyzing %s: %s", file_path, e)
        return None


def screen_candidates(
    min_lines: int = 50,
    max_lines: int = 500,
    min_ops: int = 2,
    limit: int | None = None,
):
    """
    Screen extracted Python files and generate candidates list.

    Args:
        min_lines: Minimum line count
        max_lines: Maximum line count
        min_ops: Minimum number of pipeline operations
        limit: Maximum number of candidates to output (None for all)
    """
    GROUND_TRUTH_DIR.mkdir(parents=True, exist_ok=True)

    # Get all .py files
    py_files = list(EXTRACTED_DIR.glob("*.py"))
    logger.info("Found %d Python files to analyze", len(py_files))

    # Analyze all files
    results = []
    with tqdm(py_files, desc="Analyzing files", unit="file") as pbar:
        for file_path in pbar:
            result = analyze_file(file_path)
            if result:
                results.append(result)
                pbar.set_postfix(
                    ops=result['op_count'],
                    lines=result['line_count'],
                )

    # Filter candidates
    candidates = [
        r for r in results
        if (min_lines <= r['line_count'] <= max_lines
            and r['score'] >= min_ops)
    ]

    logger.info(
        "Found %d candidates meeting criteria (%d-%d lines, %d+ ops)",
        len(candidates), min_lines, max_lines, min_ops
    )

    # Sort by score (descending), then by line count
    candidates.sort(key=lambda x: (-x['score'], x['line_count']))

    # Apply limit
    if limit is not None and len(candidates) > limit:
        candidates = candidates[:limit]
        logger.info("Limited to %d candidates", len(candidates))

    # Save to CSV
    fieldnames = [
        'kernel_id', 'file_path', 'line_count',
        'has_data_loading', 'has_preprocessing',
        'has_modeling', 'has_evaluation',
        'op_count', 'score',
    ]

    with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(candidates)

    logger.info("Saved %d candidates to %s", len(candidates), OUTPUT_CSV)

    # Print summary
    print("\n" + "=" * 80)
    print("Summary Statistics")
    print("=" * 80)
    print(f"Total files analyzed: {len(results)}")
    print(f"Candidates found: {len(candidates)}")
    print(f"Line count range: {min(c['line_count'] for c in candidates)} - {max(c['line_count'] for c in candidates)}")
    print(f"Score distribution:")
    score_dist = {}
    for c in candidates:
        s = c['score']
        score_dist[s] = score_dist.get(s, 0) + 1
    for score in sorted(score_dist.keys()):
        print(f"  Score {score}: {score_dist[score]} files")

    # Print sample of top candidates
    print("\nTop 10 candidates:")
    for i, c in enumerate(candidates[:10], 1):
        print(f"{i:2d}. {c['kernel_id']}: {c['line_count']} lines, score={c['score']}")


@click.command()
@click.option('--min-lines', default=50, type=int,
              help='Minimum line count (default: 50)')
@click.option('--max-lines', default=500, type=int,
              help='Maximum line count (default: 500)')
@click.option('--min-ops', default=2, type=int,
              help='Minimum pipeline operations (default: 2)')
@click.option('--limit', default=None, type=int,
              help='Maximum candidates to output (default: all)')
def main(min_lines: int, max_lines: int, min_ops: int, limit: int | None):
    """Screen extracted Python files and generate candidates list."""
    screen_candidates(
        min_lines=min_lines,
        max_lines=max_lines,
        min_ops=min_ops,
        limit=limit,
    )


if __name__ == "__main__":
    main()
