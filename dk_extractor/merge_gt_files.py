#!/usr/bin/env python3
"""
合并多个单文件 ground truth JSON 为统一的 ground_truth_final.json

你的标注文件格式（每个 pipeline 一个 JSON）：
{
  "file_path": "/path/to/12063909.py",
  "annotator": "LLM-Assisted",
  "smells": [
    {"smell_type": "HARDCODED_PARAMETERS", "line_number": 45, ...},
    ...
  ]
}

用法：
    # 合并一个目录下的所有 *_gt.json 文件
    python merge_gt_files.py --input-dir /path/to/gt_jsons/ --output ground_truth_final.json

    # 也可以指定文件名模式
    python merge_gt_files.py --input-dir /path/to/gt_jsons/ --pattern "*_gt.json" --output ground_truth_final.json

    # 指定 pipeline 源文件的根目录（用于生成相对路径）
    python merge_gt_files.py --input-dir /path/to/gt_jsons/ \
        --pipeline-root /home/cj/projects/pipesmell/PipeSmell/data/raw/repos/extracted/ \
        --output ground_truth_final.json
"""

import argparse
import json
import glob
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List
from dotenv import load_dotenv

load_dotenv()
sys.path.append(os.getenv('PROJ_DIR', ''))


def load_single_gt(path: str) -> Dict[str, Any]:
    """加载单个标注文件。"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def normalize_smell(smell: Dict, file_path: str) -> Dict:
    """标准化单条 smell 记录。"""
    return {
        "smell_type": smell.get("smell_type", ""),
        "line_number": smell.get("line_number", 0),
        "severity": smell.get("severity", "MEDIUM"),
        "description": smell.get("description", ""),
    }


def deduplicate_smells(smells: List[Dict]) -> List[Dict]:
    """去重：同文件、同类型、同行号只保留一条。"""
    seen = set()
    result = []
    for s in smells:
        key = (s["smell_type"], s["line_number"])
        if key not in seen:
            seen.add(key)
            result.append(s)
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Merge individual per-file GT JSONs into unified ground_truth_final.json"
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing individual GT JSON files",
    )
    parser.add_argument(
        "--pattern",
        default="*_gt.json",
        help="Glob pattern for GT files (default: *_gt.json)",
    )
    parser.add_argument(
        "--output",
        default="ground_truth_final.json",
        help="Output file path (default: ground_truth_final.json)",
    )
    parser.add_argument(
        "--pipeline-root",
        default=None,
        help="Root directory of pipeline .py files. If set, file paths in output "
             "will be relative to this directory. If not set, absolute paths are used.",
    )
    args = parser.parse_args()

    # ── 1. 找到所有 GT 文件 ──
    input_dir = Path(args.input_dir)
    gt_files = sorted(input_dir.glob(args.pattern))

    if not gt_files:
        # 也尝试递归搜索
        gt_files = sorted(input_dir.rglob(args.pattern))

    if not gt_files:
        print(f"ERROR: No files matching '{args.pattern}' found in {input_dir}")
        print(f"  Files in directory: {list(input_dir.iterdir())[:10]}")
        sys.exit(1)

    print(f"Found {len(gt_files)} GT files in {input_dir}")

    # ── 2. 加载并合并 ──
    pipeline_root = Path(args.pipeline_root).resolve() if args.pipeline_root else None
    annotations = []
    total_smells = 0
    smell_type_counter = Counter()
    files_with_smells = 0
    clean_files = 0
    skipped = 0

    for gt_file in gt_files:
        try:
            data = load_single_gt(str(gt_file))
        except (json.JSONDecodeError, OSError) as e:
            print(f"  WARNING: Skipping {gt_file.name}: {e}")
            skipped += 1
            continue

        # 获取 pipeline 文件路径
        raw_path = data.get("file_path", "")
        if not raw_path:
            print(f"  WARNING: Skipping {gt_file.name}: no file_path field")
            skipped += 1
            continue

        # 转换为相对路径或绝对路径
        if pipeline_root:
            try:
                file_ref = str(Path(raw_path).resolve().relative_to(pipeline_root))
            except ValueError:
                file_ref = raw_path  # 无法转相对路径，保留原始
        else:
            file_ref = raw_path

        # 处理 smells
        raw_smells = data.get("smells", [])
        normalized = [normalize_smell(s, file_ref) for s in raw_smells]
        deduped = deduplicate_smells(normalized)
        deduped.sort(key=lambda s: s["line_number"])

        annotations.append({
            "file": file_ref,
            "smells": deduped,
        })

        if deduped:
            files_with_smells += 1
            total_smells += len(deduped)
            for s in deduped:
                smell_type_counter[s["smell_type"]] += 1
        else:
            clean_files += 1

    # ── 3. 构建输出 ──
    output = {
        "metadata": {
            "total_files": len(annotations),
            "total_smell_instances": total_smells,
            "files_with_smells": files_with_smells,
            "clean_files": clean_files,
            "smell_type_distribution": dict(smell_type_counter.most_common()),
            "annotation_method": "LLM-assisted with human review",
            "skipped_files": skipped,
        },
        "annotations": sorted(annotations, key=lambda a: a["file"]),
    }

    # ── 4. 保存 ──
    out_path = Path(args.output)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # ── 5. 打印摘要 ──
    print(f"\n{'='*60}")
    print(f"  Ground Truth 合并完成")
    print(f"{'='*60}")
    print(f"  Total files:        {len(annotations)}")
    print(f"  With smells:        {files_with_smells}")
    print(f"  Clean (no smells):  {clean_files}")
    print(f"  Skipped (errors):   {skipped}")
    print(f"  Total smell instances: {total_smells}")
    print(f"  Avg smells/file:    {total_smells / len(annotations):.2f}" if annotations else "")
    print(f"\n  Smell type distribution:")
    for stype, count in smell_type_counter.most_common():
        print(f"    {stype:<35} {count:>4}")
    print(f"\n  Output: {out_path}")
    print(f"\n  Next step:")
    print(f"  python experiments/run_all_experiments.py --gt {out_path}")


if __name__ == "__main__":
    main()
