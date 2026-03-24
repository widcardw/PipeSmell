import os
import sys
import json
import csv
import logging
from pathlib import Path
from typing import List, Dict, Set, Tuple
from collections import defaultdict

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
VALIDATION_DIR = GROUND_TRUTH_DIR / "validation"
RESULTS_DIR = GROUND_TRUTH_DIR / "validation_results"

# --- logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("validation")

# Add project path for imports
sys.path.insert(0, str(PROJECT_ROOT))
from src.cli import cli
from src.core.pipeline import PipelineExtractor
from src.smells.detector import DetectorRegistry


class ValidationReport:
    """Validation report for comparing GT and detection results."""

    def __init__(self):
        self.only_in_gt: List[Dict] = []  # GT has, detector missed (false negative)
        self.only_in_detection: List[Dict] = []  # Detector has, GT doesn't (false positive)
        self.matches: List[Dict] = []  # Matched by type and line range
        self.stats: Dict[str, int] = defaultdict(int)

    def add_gt_only(self, file_path: str, smell: Dict):
        """Record a smell that exists in GT but not detected."""
        self.only_in_gt.append({
            'file_path': file_path,
            'smell_type': smell.get('smell_type'),
            'line_number': smell.get('line_number'),
            'description': smell.get('description'),
        })
        self.stats['gt_only'] += 1

    def add_detection_only(self, file_path: str, result):
        """Record a detection that has no corresponding GT."""
        self.only_in_detection.append({
            'file_path': file_path,
            'smell_type': result.smell_type.name if hasattr(result, 'smell_type') else str(result.smell_type),
            'line_number': result.line_number if hasattr(result, 'line_number') else 0,
            'description': result.description if hasattr(result, 'description') else '',
        })
        self.stats['detection_only'] += 1

    def add_match(self, file_path: str, gt_smell: Dict, detection):
        """Record a matched smell."""
        self.matches.append({
            'file_path': file_path,
            'smell_type': gt_smell.get('smell_type'),
            'gt_line': gt_smell.get('line_number'),
            'det_line': detection.line_number if hasattr(detection, 'line_number') else 0,
        })
        self.stats['matched'] += 1


def load_ground_truth(annotations_dir: Path) -> Dict[str, List[Dict]]:
    """Load all ground truth annotation files.

    Returns:
        dict mapping file_path -> list of smells
    """
    gt_data: Dict[str, List[Dict]] = {}

    gt_files = list(annotations_dir.glob("*_gt.json"))
    logger.info("Loading %d ground truth files", len(gt_files))

    for gt_file in tqdm(gt_files, desc="Loading GT", unit="file"):
        try:
            with open(gt_file, 'r', encoding='utf-8') as f:
                template = json.load(f)

            file_path = template.get('file_path')
            if not file_path:
                continue

            if file_path not in gt_data:
                gt_data[file_path] = []

            for smell in template.get('smells', []):
                gt_data[file_path].append(smell)

        except Exception as e:
            logger.error("Error loading GT file %s: %s", gt_file, e)

    logger.info("Loaded GT for %d files", len(gt_data))
    return gt_data


def run_detector_on_file(file_path: Path) -> List:
    """Run Pipeline Smell detector on a file."""
    try:
        # Use PipelineExtractor to extract pipeline
        extractor = PipelineExtractor()
        pipeline_graph = extractor.extract_from_file(str(file_path))

        if pipeline_graph is None or len(pipeline_graph.nodes) == 0:
            return []

        # Run all detectors
        registry = DetectorRegistry()
        results = registry.detect_all(pipeline_graph)

        return results

    except Exception as e:
        logger.error("Error detecting smells in %s: %s", file_path, e)
        return []


def line_within_range(line: int, reference_line: int, tolerance: int = 8) -> bool:
    """Check if line is within tolerance of reference line."""
    return abs(line - reference_line) <= tolerance


def compare_gt_detection(
    gt_smells: List[Dict],
    detections: List,
    file_path: str,
    report: ValidationReport,
    line_tolerance: int = 8,
):
    """Compare ground truth smells with detection results.

    Args:
        gt_smells: List of ground truth smell annotations
        detections: List of detection results from detector
        file_path: Source file path
        report: ValidationReport to update
        line_tolerance: Tolerance for line number matching
    """
    # Build index of detections by smell type
    detection_index: Dict[str, List] = defaultdict(list)
    for det in detections:
        smell_type = det.smell_type.name if hasattr(det, 'smell_type') else str(det.smell_type)
        detection_index[smell_type].append(det)

    # Match GT smells to detections
    for gt_smell in gt_smells:
        gt_type = gt_smell.get('smell_type')
        gt_line = gt_smell.get('line_number')

        # Find matching detections
        matched = False
        for det in detection_index.get(gt_type, []):
            det_line = det.line_number if hasattr(det, 'line_number') else 0
            if line_within_range(gt_line, det_line, line_tolerance):
                report.add_match(file_path, gt_smell, det)
                matched = True
                break

        if not matched:
            report.add_gt_only(file_path, gt_smell)

    # Find detections without matching GT
    det_matched: Set[int] = set()
    for gt_smell in gt_smells:
        gt_type = gt_smell.get('smell_type')
        gt_line = gt_smell.get('line_number')
        for i, det in enumerate(detection_index.get(gt_type, [])):
            det_line = det.line_number if hasattr(det, 'line_number') else 0
            if line_within_range(gt_line, det_line, line_tolerance):
                det_matched.add(i)

    for smell_type, dets in detection_index.items():
        for i, det in enumerate(dets):
            if i not in det_matched:
                report.add_detection_only(file_path, det)


def run_validation(
    line_tolerance: int = 8,
    output_dir: str | None = None,
):
    """
    Run validation by comparing ground truth with detector results.

    Args:
        line_tolerance: Line number matching tolerance
        output_dir: Output directory for reports
    """
    if output_dir is None:
        output_dir = str(RESULTS_DIR)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Load ground truth
    gt_data = load_ground_truth(ANNOTATIONS_DIR)

    if not gt_data:
        logger.warning("No ground truth data found")
        return

    # Compare each file
    report = ValidationReport()

    with tqdm(gt_data.items(), desc="Validating", unit="file") as pbar:
        for file_path_str, gt_smells in pbar:
            file_path = Path(file_path_str)

            if not file_path.exists():
                logger.warning("Source file not found: %s", file_path)
                continue

            pbar.set_postfix(
                gt_only=report.stats['gt_only'],
                det_only=report.stats['detection_only'],
            )

            # Run detector
            detections = run_detector_on_file(file_path)

            # Compare
            compare_gt_detection(
                gt_smells, detections, str(file_path), report, line_tolerance
            )

    # Save reports
    save_reports(report, output_path)

    # Print summary
    print("\n" + "=" * 80)
    print("Validation Summary")
    print("=" * 80)
    print(f"Matched:       {report.stats['matched']}")
    print(f"Only in GT:    {report.stats['gt_only']} (potential false negatives)")
    print(f"Only in Det:   {report.stats['detection_only']} (potential false positives)")
    print(f"GT Smells:     {report.stats['matched'] + report.stats['gt_only']}")
    print(f"Detected:      {report.stats['matched'] + report.stats['detection_only']}")

    if report.stats['matched'] + report.stats['gt_only'] > 0:
        precision = report.stats['matched'] / (report.stats['matched'] + report.stats['detection_only']) if report.stats['matched'] + report.stats['detection_only'] > 0 else 0
        recall = report.stats['matched'] / (report.stats['matched'] + report.stats['gt_only'])
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0
        print(f"\nPrecision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-score:  {f1:.4f}")


def save_reports(report: ValidationReport, output_dir: Path):
    """Save validation reports to CSV files."""
    # GT only (missed detections)
    gt_only_file = output_dir / "only_in_gt.csv"
    fieldnames = ['file_path', 'smell_type', 'line_number', 'description']
    with open(gt_only_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report.only_in_gt)
    logger.info("Saved %d GT-only entries to %s", len(report.only_in_gt), gt_only_file)

    # Detection only (false positives)
    det_only_file = output_dir / "only_in_detection.csv"
    fieldnames = ['file_path', 'smell_type', 'line_number', 'description']
    with open(det_only_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report.only_in_detection)
    logger.info("Saved %d detection-only entries to %s", len(report.only_in_detection), det_only_file)

    # Matches
    matches_file = output_dir / "matches.csv"
    fieldnames = ['file_path', 'smell_type', 'gt_line', 'det_line']
    with open(matches_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report.matches)
    logger.info("Saved %d matches to %s", len(report.matches), matches_file)


@click.command()
@click.option('--line-tolerance', default=8, type=int,
              help='Line number matching tolerance (default: 8)')
@click.option('--output-dir', default=None, type=click.Path(),
              help='Output directory for reports (default: ground_truth/validation_results/)')
def main(line_tolerance: int, output_dir: str | None):
    """Validate ground truth annotations by comparing with detection results."""
    run_validation(
        line_tolerance=line_tolerance,
        output_dir=output_dir,
    )


if __name__ == "__main__":
    main()
