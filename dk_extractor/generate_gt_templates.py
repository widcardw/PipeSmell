import os
import sys
import json
import logging
from pathlib import Path
from typing import List

import click
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv()
sys.path.append(os.getenv('PROJ_DIR', ''))

# --- paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
GROUND_TRUTH_DIR = PROJECT_ROOT / "data" / "ground_truth"
ANNOTATIONS_DIR = GROUND_TRUTH_DIR / "annotations"
CANDIDATES_CSV = GROUND_TRUTH_DIR / "candidates_screened.csv"

# --- logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("gt_templates")

# Add project path for imports
sys.path.insert(0, str(PROJECT_ROOT))
from tools.build_ground_truth import GroundTruthBuilder


def generate_templates(
    input_csv: str | None = None,
    output_dir: str | None = None,
    annotator: str = "LLM-Assisted",
):
    """
    Generate Ground Truth template files for candidate files.

    Args:
        input_csv: Path to candidates CSV (default: candidates_screened.csv)
        output_dir: Output directory (default: ground_truth/annotations/)
        annotator: Annotator name
    """
    if input_csv is None:
        input_csv = str(CANDIDATES_CSV)
    if output_dir is None:
        output_dir = str(ANNOTATIONS_DIR)

    input_csv_path = Path(input_csv)
    output_path = Path(output_dir)

    if not input_csv_path.exists():
        logger.error("Candidates CSV not found: %s", input_csv_path)
        return

    output_path.mkdir(parents=True, exist_ok=True)

    # Read candidates
    df = pd.read_csv(input_csv_path)
    logger.info("Loaded %d candidates from %s", len(df), input_csv_path)

    # Get current date
    from datetime import date
    annotation_date = date.today().isoformat()

    # Initialize builder
    builder = GroundTruthBuilder(str(GROUND_TRUTH_DIR))

    # Generate templates
    generated = 0
    skipped = 0

    with tqdm(df.itertuples(index=False), desc="Generating templates", total=len(df)) as pbar:
        for row in pbar:
            kernel_id = row.kernel_id
            file_path = row.file_path

            # Create template
            template = builder.create_template(file_path)
            template['annotator'] = annotator
            template['annotation_date'] = annotation_date

            # Save as {kernel_id}_gt.json
            output_file = f"{kernel_id}_gt.json"
            output_file_path = output_path / output_file

            with open(output_file_path, 'w', encoding='utf-8') as f:
                json.dump(template, f, indent=2, ensure_ascii=False)

            generated += 1
            pbar.set_postfix(
                kernel_id=kernel_id,
                generated=generated,
            )

    logger.info("Generated %d templates in %s", generated, output_path)

    # Check for existing files that might need to be updated
    existing_files = list(ANNOTATIONS_DIR.glob("*.json"))
    logger.info("Total annotation files in directory: %d", len(existing_files))


@click.command()
@click.option('--input-csv', default=None, type=click.Path(),
              help='Path to candidates CSV (default: ground_truth/candidates_screened.csv)')
@click.option('--output-dir', default=None, type=click.Path(),
              help='Output directory (default: ground_truth/annotations/)')
@click.option('--annotator', default="LLM-Assisted",
              help='Annotator name (default: LLM-Assisted)')
def main(input_csv: str | None, output_dir: str | None, annotator: str):
    """Generate Ground Truth template files for candidate files."""
    generate_templates(
        input_csv=input_csv,
        output_dir=output_dir,
        annotator=annotator,
    )


if __name__ == "__main__":
    main()
