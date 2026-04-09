#!/usr/bin/env python3
"""
PipeSmell 论文实验脚本 — ASE 2026

一键运行所有 RQ 实验，生成论文所需的全部表格和数据。

用法：
    python experiments/run_all_experiments.py --gt path/to/ground_truth_final.json

输出目录结构：
    experiments/paper_results/
    ├── table3_dataset_statistics.json      # Table 3: 数据集统计
    ├── table4_overall_results.json         # Table 4: 总体检测结果
    ├── table5_per_smell_results.json       # Table 5: 每种 smell 的 P/R/F1
    ├── table6_baseline_comparison.json     # Table 6: 与 baseline 对比
    ├── table7_unique_detections.json       # Table 7: PipeSmell 独有检测
    ├── table8_inter_annotator.json         # Table 8: 标注一致性（需提供）
    ├── table9_runtime.json                 # Table 9: 运行时间
    ├── fig3_coverage_heatmap.json          # Figure 3: 覆盖矩阵
    ├── fig4_smell_distribution.json        # Figure 4: Smell 分布
    ├── fig5_f1_boxplot_data.json           # Figure 5: F1 分布箱线图数据
    ├── statistical_tests.json              # 统计检验结果
    ├── latex_tables.tex                    # 直接可用的 LaTeX 表格
    └── detailed/                           # 各方法的详细结果
"""

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# 添加项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.logger import Logger
from src.core.pipeline import PipelineExtractor
from src.smells.detector import DetectorRegistry
from src.baseline.keyword_detector import KeywordBaseline
from src.baseline.heuristic_detector import HeuristicBaseline
from src.baseline.sonarqube_adapter import SonarQubeBaseline
from src.baseline.pmd_adapter import PMDBaseline
from src.evaluation import (
    Evaluator,
    EvaluationConfig,
    EvaluationResult,
    MatchStrategy,
    GroundTruthLoader,
    StatisticalTests,
    MultiMethodComparison,
)

# ─── 全局配置 ────────────────────────────────────────────────────

OUTPUT_DIR = PROJECT_ROOT / "experiments" / "paper_results"
DETAILED_DIR = OUTPUT_DIR / "detailed"
LOG_FILE = "logs/paper_experiment.log"

SMELL_CATEGORIES = {
    "DATA_LEAKAGE": "ORDER",
    "MISSING_EVALUATION": "ORDER",
    "MODULE_ORDER_VIOLATION": "ORDER",
    "REPEATED_TRANSFORM": "REDUNDANCY",
    "EXCESSIVE_COPY": "REDUNDANCY",
    "REDUNDANT_OPERATION": "REDUNDANCY",
    "MISSING_RANDOM_SEED": "MISSING",
    "MISSING_VALIDATION": "MISSING",
    "MISSING_DATA_PROFILING": "MISSING",
    "INEFFICIENT_AGGREGATION": "PERFORMANCE",
    "UNNECESSARY_MATERIALIZATION": "PERFORMANCE",
    "LARGE_DATA_FRAME_OPERATION": "PERFORMANCE",
    "CIRCULAR_DEPENDENCY": "STRUCTURE",
    "IMPROPER_MODULE_COHESION": "STRUCTURE",
    "PIPELINE_FRAGMENTATION": "STRUCTURE",
    "HARDCODED_PARAMETERS": "REPRODUCIBILITY",
    "LACK_OF_VERSION_CONTROL": "REPRODUCIBILITY",
    "NON_DETERMINISTIC_ORDER": "REPRODUCIBILITY",
}

ALL_18_SMELLS = list(SMELL_CATEGORIES.keys())

logger: Any = None  # 延迟初始化


# ─── 辅助函数 ────────────────────────────────────────────────────

def _predictions_from_smell_instances(smells, fallback_path: str = "") -> List[Dict]:
    """将 SmellInstance 对象列表转为评估器所需的 dict 列表。"""
    preds: List[Dict] = []
    for s in smells:
        fp = s.location.file_path or fallback_path
        pred_path = str(Path(fp).resolve()) if fp else fp
        preds.append({
            "id": f"{pred_path}:{s.location.line_number}:{s.smell_type}",
            "smell_type": s.smell_type,
            "file_path": pred_path,
            "line_number": s.location.line_number,
            "severity": s.severity,
            "description": s.description,
            "affected_nodes": s.affected_nodes,
        })
    return preds


def _all_files_from_annotations(gt_path: Path) -> List[str]:
    """从 annotations 格式的 JSON 提取所有文件路径（含 clean 负例）。"""
    try:
        with open(gt_path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(data, dict) or "annotations" not in data:
        return []
    root = gt_path.parent.resolve()
    out: List[str] = []
    for ann in data["annotations"]:
        fn = ann.get("file") or ann.get("file_path")
        if fn:
            out.append(str((root / fn).resolve()))
    return out


def _count_lines(file_path: str) -> int:
    """统计文件行数。"""
    try:
        with open(file_path, encoding="utf-8", errors="ignore") as f:
            return sum(1 for _ in f)
    except OSError:
        return 0


def _save_json(data: Any, filename: str) -> Path:
    """保存 JSON 到输出目录，返回文件路径。"""
    path = OUTPUT_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info(f"  已保存: {path.name}")
    return path


# ─── 各方法的运行器 ──────────────────────────────────────────────

def run_pipesmell(file_paths: List[str]) -> Tuple[List[Dict], float]:
    """运行 PipeSmell（我们的方法），返回 (predictions, runtime_ms)。"""
    logger.info("[PipeSmell] 开始检测...")
    extractor = PipelineExtractor()
    registry = DetectorRegistry()
    all_preds: List[Dict] = []
    t0 = time.time()
    for fp in file_paths:
        pipeline = extractor.extract_from_file(fp)
        if pipeline is None:
            continue
        result = registry.detect_all(pipeline)
        all_preds.extend(_predictions_from_smell_instances(result.detected_smells, fp))
    elapsed = (time.time() - t0) * 1000
    logger.info(f"[PipeSmell] 检测完成: {len(all_preds)} smells, {elapsed:.1f}ms")
    return all_preds, elapsed


def run_baseline_keyword(file_paths: List[str]) -> Tuple[List[Dict], float]:
    baseline = KeywordBaseline()
    all_preds: List[Dict] = []
    t0 = time.time()
    for fp in file_paths:
        smells = baseline.detect(fp)
        all_preds.extend(_predictions_from_smell_instances(smells, fp))
    elapsed = (time.time() - t0) * 1000
    logger.info(f"[Keyword] {len(all_preds)} smells, {elapsed:.1f}ms")
    return all_preds, elapsed


def run_baseline_heuristic(file_paths: List[str]) -> Tuple[List[Dict], float]:
    extractor = PipelineExtractor()
    registry = DetectorRegistry()
    baseline = HeuristicBaseline()
    all_preds: List[Dict] = []
    t0 = time.time()
    for fp in file_paths:
        pipeline = extractor.extract_from_file(fp)
        if pipeline is None:
            continue
        module_sequence = registry._extract_module_sequence(pipeline)
        smells = baseline.detect(pipeline, module_sequence)
        all_preds.extend(_predictions_from_smell_instances(smells, fp))
    elapsed = (time.time() - t0) * 1000
    logger.info(f"[Heuristic] {len(all_preds)} smells, {elapsed:.1f}ms")
    return all_preds, elapsed


def run_baseline_sonarqube(file_paths: List[str]) -> Tuple[List[Dict], float]:
    baseline = SonarQubeBaseline()
    all_preds: List[Dict] = []
    t0 = time.time()
    for fp in file_paths:
        smells = baseline.detect(fp)
        all_preds.extend(_predictions_from_smell_instances(smells, fp))
    elapsed = (time.time() - t0) * 1000
    logger.info(f"[SonarQube] {len(all_preds)} smells, {elapsed:.1f}ms")
    return all_preds, elapsed


def run_baseline_pmd(file_paths: List[str]) -> Tuple[List[Dict], float]:
    baseline = PMDBaseline()
    all_preds: List[Dict] = []
    t0 = time.time()
    for fp in file_paths:
        smells = baseline.detect(fp)
        all_preds.extend(_predictions_from_smell_instances(smells, fp))
    elapsed = (time.time() - t0) * 1000
    logger.info(f"[PMD] {len(all_preds)} smells, {elapsed:.1f}ms")
    return all_preds, elapsed


# ─── Table 生成器 ────────────────────────────────────────────────

def generate_table3_dataset_stats(
    file_paths: List[str],
    ground_truth: List[Dict],
) -> Dict:
    """Table 3: Dataset Statistics."""
    logger.info("生成 Table 3: Dataset Statistics ...")

    lines = [_count_lines(fp) for fp in file_paths]
    avg_loc = sum(lines) / len(lines) if lines else 0

    # 每个文件的 API 调用数（近似：用 extractor）
    extractor = PipelineExtractor()
    api_counts = []
    for fp in file_paths:
        pipeline = extractor.extract_from_file(fp)
        if pipeline:
            api_counts.append(pipeline.get_num_nodes())
        else:
            api_counts.append(0)
    avg_api = sum(api_counts) / len(api_counts) if api_counts else 0

    # 有 smell 的文件 vs clean 文件
    files_with_smells = set(gt["file_path"] for gt in ground_truth)
    num_with_smells = len(files_with_smells)
    num_clean = len(file_paths) - num_with_smells

    # Smell 实例统计
    total_instances = len(ground_truth)
    type_dist = Counter(gt["smell_type"] for gt in ground_truth)
    category_dist = Counter(
        SMELL_CATEGORIES.get(gt["smell_type"], "OTHER") for gt in ground_truth
    )

    stats = {
        "total_pipelines": len(file_paths),
        "avg_lines_of_code": round(avg_loc, 1),
        "median_lines_of_code": sorted(lines)[len(lines) // 2] if lines else 0,
        "min_lines": min(lines) if lines else 0,
        "max_lines": max(lines) if lines else 0,
        "avg_api_calls_per_pipeline": round(avg_api, 1),
        "pipelines_with_smells": num_with_smells,
        "pipelines_with_smells_pct": round(num_with_smells / len(file_paths) * 100, 1),
        "clean_pipelines": num_clean,
        "clean_pipelines_pct": round(num_clean / len(file_paths) * 100, 1),
        "total_smell_instances": total_instances,
        "avg_smells_per_pipeline": round(total_instances / len(file_paths), 2),
        "smell_type_distribution": dict(type_dist.most_common()),
        "category_distribution": dict(category_dist.most_common()),
    }
    _save_json(stats, "table3_dataset_statistics.json")
    return stats


def generate_table4_overall(eval_results: Dict[str, EvaluationResult]) -> Dict:
    """Table 4: Overall Detection Results (P / R / F1)."""
    logger.info("生成 Table 4: Overall Results ...")
    rows = []
    for name, res in eval_results.items():
        m = res.overall_metrics
        detected_types = len([
            st for st, met in res.per_smell_metrics.items()
            if met.true_positives_count > 0
        ])
        rows.append({
            "method": name,
            "precision": round(m.precision, 4),
            "recall": round(m.recall, 4),
            "f1_score": round(m.f1_score, 4),
            "true_positives": m.true_positives_count,
            "false_positives": m.false_positives_count,
            "false_negatives": m.false_negatives_count,
            "detected_types": detected_types,
        })
    rows.sort(key=lambda r: r["f1_score"], reverse=True)
    _save_json(rows, "table4_overall_results.json")
    return rows


def generate_table5_per_smell(pipesmell_result: EvaluationResult) -> List[Dict]:
    """Table 5: Per-Smell-Type Results for PipeSmell."""
    logger.info("生成 Table 5: Per-Smell Results ...")
    rows = []
    for smell_type in ALL_18_SMELLS:
        met = pipesmell_result.per_smell_metrics.get(smell_type)
        cat = SMELL_CATEGORIES.get(smell_type, "OTHER")
        if met:
            rows.append({
                "smell_type": smell_type,
                "category": cat,
                "instances": met.total_ground_truth,
                "precision": round(met.precision, 4),
                "recall": round(met.recall, 4),
                "f1_score": round(met.f1_score, 4),
                "true_positives": met.true_positives_count,
                "false_positives": met.false_positives_count,
                "false_negatives": met.false_negatives_count,
            })
        else:
            rows.append({
                "smell_type": smell_type,
                "category": cat,
                "instances": 0,
                "precision": 0.0,
                "recall": 0.0,
                "f1_score": 0.0,
                "true_positives": 0,
                "false_positives": 0,
                "false_negatives": 0,
            })
    _save_json(rows, "table5_per_smell_results.json")
    return rows


def generate_table6_comparison(eval_results: Dict[str, EvaluationResult]) -> List[Dict]:
    """Table 6: Comparison with Baselines (same as table4 but focuses on comparison)."""
    logger.info("生成 Table 6: Baseline Comparison ...")
    rows = []
    for name, res in eval_results.items():
        m = res.overall_metrics
        detected_types = len([
            st for st, met in res.per_smell_metrics.items()
            if met.true_positives_count > 0
        ])
        rows.append({
            "method": name,
            "precision": round(m.precision, 4),
            "recall": round(m.recall, 4),
            "f1_score": round(m.f1_score, 4),
            "detected_types": f"{detected_types}/18",
            "runtime_ms": round(res.runtime_ms, 2),
        })
    rows.sort(key=lambda r: r["f1_score"], reverse=True)
    _save_json(rows, "table6_baseline_comparison.json")
    return rows


def generate_table7_unique(all_predictions: Dict[str, List[Dict]]) -> Dict:
    """Table 7: Smells uniquely detected by PipeSmell."""
    logger.info("生成 Table 7: Unique Detections ...")
    types_by_method: Dict[str, set] = {}
    for name, preds in all_predictions.items():
        types_by_method[name] = set(p["smell_type"] for p in preds)

    pipesmell_types = types_by_method.get("PipeSmell", set())
    baseline_union = set()
    for name, types in types_by_method.items():
        if name != "PipeSmell":
            baseline_union |= types

    unique = sorted(pipesmell_types - baseline_union)
    shared = sorted(pipesmell_types & baseline_union)

    result = {
        "unique_to_pipesmell": unique,
        "unique_count": len(unique),
        "shared_with_baselines": shared,
        "shared_count": len(shared),
        "per_method_type_count": {
            name: len(types) for name, types in types_by_method.items()
        },
    }
    _save_json(result, "table7_unique_detections.json")
    return result


def generate_table9_runtime(runtimes: Dict[str, float], num_files: int) -> List[Dict]:
    """Table 9: Runtime Performance."""
    logger.info("生成 Table 9: Runtime ...")
    rows = []
    for name, ms in runtimes.items():
        rows.append({
            "method": name,
            "total_ms": round(ms, 2),
            "avg_ms_per_file": round(ms / num_files, 2) if num_files else 0,
        })
    rows.sort(key=lambda r: r["total_ms"])
    _save_json(rows, "table9_runtime.json")
    return rows


def generate_fig3_heatmap(
    eval_results: Dict[str, EvaluationResult],
) -> Dict:
    """Figure 3: Coverage Heatmap (method × smell type)."""
    logger.info("生成 Figure 3: Coverage Heatmap ...")
    matrix = {}
    methods = list(eval_results.keys())
    for smell in ALL_18_SMELLS:
        matrix[smell] = {}
        for name, res in eval_results.items():
            met = res.per_smell_metrics.get(smell)
            if met and met.true_positives_count > 0:
                matrix[smell][name] = round(met.f1_score, 4)
            else:
                matrix[smell][name] = 0.0

    result = {"methods": methods, "smells": ALL_18_SMELLS, "matrix": matrix}
    _save_json(result, "fig3_coverage_heatmap.json")
    return result


def generate_fig4_distribution(ground_truth: List[Dict]) -> Dict:
    """Figure 4: Smell Distribution in the 300 pipelines."""
    logger.info("生成 Figure 4: Smell Distribution ...")

    type_counts = Counter(gt["smell_type"] for gt in ground_truth)
    category_counts = Counter(
        SMELL_CATEGORIES.get(gt["smell_type"], "OTHER") for gt in ground_truth
    )

    # 按 category 分组
    by_category = defaultdict(dict)
    for smell in ALL_18_SMELLS:
        cat = SMELL_CATEGORIES[smell]
        by_category[cat][smell] = type_counts.get(smell, 0)

    result = {
        "total_instances": len(ground_truth),
        "by_type": dict(type_counts.most_common()),
        "by_category": dict(category_counts.most_common()),
        "grouped": {cat: types for cat, types in by_category.items()},
    }
    _save_json(result, "fig4_smell_distribution.json")
    return result


def generate_fig5_boxplot(eval_results: Dict[str, EvaluationResult]) -> Dict:
    """Figure 5: Per-file F1 distributions for boxplot."""
    logger.info("生成 Figure 5: F1 Boxplot data ...")
    data = {}
    for name, res in eval_results.items():
        if res.per_file_metrics:
            scores = [m.f1_score for m in res.per_file_metrics.values()]
            data[name] = {
                "scores": sorted(scores),
                "count": len(scores),
                "mean": round(sum(scores) / len(scores), 4) if scores else 0,
                "median": round(sorted(scores)[len(scores) // 2], 4) if scores else 0,
            }
    _save_json(data, "fig5_f1_boxplot_data.json")
    return data


# ─── 统计检验 ────────────────────────────────────────────────────

def run_statistical_tests(eval_results: Dict[str, EvaluationResult]) -> Optional[Dict]:
    """Wilcoxon signed-rank test + Cohen's d."""
    logger.info("运行统计检验 ...")
    method_scores: Dict[str, List[float]] = {}
    for name, res in eval_results.items():
        if res.per_file_metrics:
            method_scores[name] = [m.f1_score for m in res.per_file_metrics.values()]

    if len(method_scores) < 2:
        logger.warning("方法数不足，跳过统计检验")
        return None

    # 确保长度一致（取交集文件）
    min_len = min(len(v) for v in method_scores.values())
    if min_len == 0:
        logger.warning("没有公共文件指标，跳过统计检验")
        return None

    try:
        comparison_tool = MultiMethodComparison(alpha=0.05)
        results = comparison_tool.compare_all(method_scores)
        _save_json(results, "statistical_tests.json")

        report = comparison_tool.generate_report(results)
        report_path = OUTPUT_DIR / "statistical_report.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        logger.info(f"  统计报告: {report_path.name}")
        return results
    except Exception as e:
        logger.warning(f"统计检验失败: {e}")
        return None


# ─── LaTeX 表格生成 ──────────────────────────────────────────────

def generate_latex_tables(
    table4: List[Dict],
    table5: List[Dict],
    table6: List[Dict],
) -> str:
    """生成可直接粘贴到论文中的 LaTeX 表格。"""
    logger.info("生成 LaTeX 表格 ...")
    lines: List[str] = []

    # ── Table 4: Overall Results ──
    lines.append("% ===========================================")
    lines.append("% Table 4: Overall Detection Results")
    lines.append("% ===========================================")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\caption{Overall detection results on 300 real-world pipelines.}")
    lines.append(r"\label{tab:overall}")
    lines.append(r"\centering")
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\toprule")
    lines.append(r"Method & Precision & Recall & F1 & Types \\")
    lines.append(r"\midrule")
    for row in table4:
        name = row["method"]
        if name == "PipeSmell":
            name = r"\textbf{PipeSmell}"
        lines.append(
            f"{name} & {row['precision']:.3f} & {row['recall']:.3f} "
            f"& {row['f1_score']:.3f} & {row['detected_types']} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")
    lines.append("")

    # ── Table 5: Per-Smell Results ──
    lines.append("% ===========================================")
    lines.append("% Table 5: Per-Smell-Type Detection Results")
    lines.append("% ===========================================")
    lines.append(r"\begin{table*}[t]")
    lines.append(r"\caption{Per-smell-type detection results of PipeSmell.}")
    lines.append(r"\label{tab:per-smell}")
    lines.append(r"\centering")
    lines.append(r"\begin{tabular}{llrcccccc}")
    lines.append(r"\toprule")
    lines.append(r"Smell Type & Category & \#Inst. & P & R & F1 & TP & FP & FN \\")
    lines.append(r"\midrule")
    current_cat = ""
    for row in table5:
        cat = row["category"]
        if cat != current_cat:
            if current_cat:
                lines.append(r"\midrule")
            current_cat = cat
        stype = row["smell_type"].replace("_", r"\_")
        lines.append(
            f"{stype} & {cat} & {row['instances']} & "
            f"{row['precision']:.3f} & {row['recall']:.3f} & {row['f1_score']:.3f} & "
            f"{row['true_positives']} & {row['false_positives']} & {row['false_negatives']} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table*}")
    lines.append("")

    # ── Table 6: Baseline Comparison ──
    lines.append("% ===========================================")
    lines.append("% Table 6: Comparison with Baselines")
    lines.append("% ===========================================")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\caption{Comparison of PipeSmell with baseline methods.}")
    lines.append(r"\label{tab:comparison}")
    lines.append(r"\centering")
    lines.append(r"\begin{tabular}{lccccc}")
    lines.append(r"\toprule")
    lines.append(r"Method & P & R & F1 & Types & ms \\")
    lines.append(r"\midrule")
    for row in table6:
        name = row["method"]
        if name == "PipeSmell":
            name = r"\textbf{PipeSmell}"
        lines.append(
            f"{name} & {row['precision']:.3f} & {row['recall']:.3f} & "
            f"{row['f1_score']:.3f} & {row['detected_types']} & "
            f"{row['runtime_ms']:.0f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    tex = "\n".join(lines)
    tex_path = OUTPUT_DIR / "latex_tables.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(tex)
    logger.info(f"  LaTeX 表格: {tex_path.name}")
    return tex


# ─── 控制台摘要输出 ──────────────────────────────────────────────

def print_summary(
    table3: Dict,
    table4: List[Dict],
    table5: List[Dict],
    table7: Dict,
):
    """在终端打印可读摘要。"""
    sep = "=" * 72
    print(f"\n{sep}")
    print("  PipeSmell 论文实验结果摘要")
    print(sep)

    print(f"\n📊 数据集 (Table 3):")
    print(f"   Pipelines: {table3['total_pipelines']}")
    print(f"   Avg LOC: {table3['avg_lines_of_code']}")
    print(f"   含 Smell: {table3['pipelines_with_smells']} ({table3['pipelines_with_smells_pct']}%)")
    print(f"   Clean: {table3['clean_pipelines']} ({table3['clean_pipelines_pct']}%)")
    print(f"   Smell 实例总数: {table3['total_smell_instances']}")

    print(f"\n📈 PipeSmell 总体结果 (Table 4):")
    ps_row = next((r for r in table4 if r["method"] == "PipeSmell"), None)
    if ps_row:
        print(f"   Precision: {ps_row['precision']:.4f}")
        print(f"   Recall:    {ps_row['recall']:.4f}")
        print(f"   F1-score:  {ps_row['f1_score']:.4f}")

    print(f"\n📋 Per-Smell 结果 (Table 5) — PipeSmell:")
    print(f"   {'Smell Type':<30} {'Cat':<15} {'#':>4} {'P':>6} {'R':>6} {'F1':>6}")
    print(f"   {'-'*30} {'-'*15} {'-'*4} {'-'*6} {'-'*6} {'-'*6}")
    for row in table5:
        if row["instances"] > 0:
            print(
                f"   {row['smell_type']:<30} {row['category']:<15} "
                f"{row['instances']:>4} {row['precision']:>6.3f} "
                f"{row['recall']:>6.3f} {row['f1_score']:>6.3f}"
            )

    print(f"\n🆚 Baseline 对比 (Table 6):")
    print(f"   {'Method':<20} {'P':>8} {'R':>8} {'F1':>8} {'Types':>8}")
    print(f"   {'-'*20} {'-'*8} {'-'*8} {'-'*8} {'-'*8}")
    for row in table4:
        print(
            f"   {row['method']:<20} {row['precision']:>8.4f} "
            f"{row['recall']:>8.4f} {row['f1_score']:>8.4f} "
            f"{row['detected_types']:>8}"
        )

    print(f"\n🔑 PipeSmell 独有检测能力 (Table 7):")
    print(f"   独有 smell 类型: {table7['unique_count']}")
    for s in table7["unique_to_pipesmell"]:
        print(f"     - {s}")

    print(f"\n{sep}")
    print(f"  所有结果已保存到: {OUTPUT_DIR}")
    print(sep)


# ─── 主流程 ──────────────────────────────────────────────────────

def main():
    global logger

    parser = argparse.ArgumentParser(
        description="PipeSmell 论文实验脚本 — 生成 ASE 2026 论文所需的全部表格",
    )
    parser.add_argument(
        "--gt",
        type=str,
        required=True,
        help="ground_truth_final.json 的路径",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="结果输出目录（默认: experiments/paper_results）",
    )
    parser.add_argument(
        "--line-tolerance",
        type=int,
        default=8,
        help="行号匹配容差（默认: 8）",
    )
    args = parser.parse_args()

    # 设置输出目录
    global OUTPUT_DIR, DETAILED_DIR
    if args.output:
        OUTPUT_DIR = Path(args.output)
        DETAILED_DIR = OUTPUT_DIR / "detailed"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DETAILED_DIR.mkdir(parents=True, exist_ok=True)

    logger = Logger.setup("PaperExperiment", LOG_FILE)

    print("=" * 72)
    print("  PipeSmell 论文实验 — ASE 2026")
    print("=" * 72)

    # ── 1. 加载 Ground Truth ──
    gt_path = Path(args.gt).resolve()
    if not gt_path.is_file():
        print(f"错误: Ground Truth 文件不存在: {gt_path}")
        sys.exit(1)

    logger.info(f"加载 Ground Truth: {gt_path}")
    ground_truth = GroundTruthLoader.load_from_json(str(gt_path))
    logger.info(f"  Ground Truth 条目: {len(ground_truth)}")

    # ── 2. 确定待检测文件 ──
    from_gt = {gt["file_path"] for gt in ground_truth}
    from_ann = set(_all_files_from_annotations(gt_path))
    file_paths = sorted(from_gt | from_ann)
    logger.info(f"  待检测文件: {len(file_paths)}")
    print(f"\n  Ground Truth: {len(ground_truth)} smell instances")
    print(f"  Files to analyze: {len(file_paths)}")

    # ── 3. 运行所有方法 ──
    print("\n  Running all methods...")
    methods = {
        # "PipeSmell": run_pipesmell,
        "Keyword": run_baseline_keyword,
        # "Heuristic": run_baseline_heuristic,
        # "SonarQube-style": run_baseline_sonarqube,
        # "PMD-style": run_baseline_pmd,
    }

    all_predictions: Dict[str, List[Dict]] = {}
    runtimes: Dict[str, float] = {}

    for name, runner in methods.items():
        preds, elapsed = runner(file_paths)
        all_predictions[name] = preds
        runtimes[name] = elapsed

    # ── 4. 评估所有方法 ──
    print("\n  Evaluating all methods...")
    config = EvaluationConfig(
        match_strategy=MatchStrategy.LINE_RANGE,
        line_tolerance=args.line_tolerance,
        output_dir=str(DETAILED_DIR),
        save_detailed_results=True,
        calculate_per_smell_metrics=True,
    )
    evaluator = Evaluator(config)

    eval_results: Dict[str, EvaluationResult] = {}
    for name, preds in all_predictions.items():
        logger.info(f"评估 {name} ...")
        result = evaluator.evaluate(
            predictions=preds,
            ground_truth=ground_truth,
            method_name=name,
        )
        # 手动覆盖 runtime 为精确测量值
        result.runtime_ms = runtimes[name]
        eval_results[name] = result

    # ── 5. 生成所有表格 ──
    print("\n  Generating paper tables and figures...")

    table3 = generate_table3_dataset_stats(file_paths, ground_truth)
    table4 = generate_table4_overall(eval_results)
    table5 = generate_table5_per_smell(eval_results["PipeSmell"])
    table6 = generate_table6_comparison(eval_results)
    table7 = generate_table7_unique(all_predictions)
    generate_table9_runtime(runtimes, len(file_paths))

    # ── 6. 生成图表数据 ──
    generate_fig3_heatmap(eval_results)
    generate_fig4_distribution(ground_truth)
    generate_fig5_boxplot(eval_results)

    # ── 7. 统计检验 ──
    run_statistical_tests(eval_results)

    # ── 8. LaTeX 表格 ──
    # 为 table4 补上 detected_types 字符串字段（给 LaTeX 用）
    table4_for_latex = []
    for row in table4:
        r = dict(row)
        r["detected_types"] = str(r["detected_types"])
        table4_for_latex.append(r)
    generate_latex_tables(table4_for_latex, table5, table6)

    # ── 9. 保存完整结果到一个汇总 JSON ──
    full_summary = {
        "experiment_info": {
            "ground_truth_file": str(gt_path),
            "num_files": len(file_paths),
            "num_ground_truth_instances": len(ground_truth),
            "line_tolerance": args.line_tolerance,
        },
        "table3_dataset_stats": table3,
        "table4_overall": table4,
        "table5_per_smell": table5,
        "table6_comparison": table6,
        "table7_unique": table7,
    }
    _save_json(full_summary, "full_experiment_summary.json")

    # ── 10. 打印摘要 ──
    print_summary(table3, table4, table5, table7)


if __name__ == "__main__":
    main()
