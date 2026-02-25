"""Build a multi-subset HuggingFace dataset of BFCL transcripts across models and categories.

Each BFCL category becomes its own subset (configuration). Every subset has columns:
    id, model, transcript
"""

import json
from pathlib import Path

from datasets import Dataset, DatasetDict

from bfcl_eval.scripts.agentic_to_transcript import agentic_to_transcript
from bfcl_eval.scripts.inference_log_to_terminal import inference_log_to_terminal
from bfcl_eval.scripts.single_turn_to_transcript import (
    _build_func_name_map,
    _extract_user_message,
    single_turn_to_transcript,
)
from bfcl_eval.utils import load_dataset_entry

MODELS = [
    "claude-opus-4-5-20251101-FC",
    "gemini-3-pro-preview-FC",
    "glm-4.6-FC",
    "gpt-5-mini-2025-08-07-FC",
    "grok-4-1-fast-reasoning-FC",
    "o3-2025-04-16-FC",
    "kimi-k2-0905-preview-FC",
]

RESULT_DIR = Path("result")

# category -> (subdir, filename, type)
# type: "single_turn", "multi_turn", "agentic"
CATEGORIES = {
    # non_live single-turn
    "simple_python": ("non_live", "BFCL_v4_simple_python_result.json", "single_turn"),
    "simple_java": ("non_live", "BFCL_v4_simple_java_result.json", "single_turn"),
    "simple_javascript": ("non_live", "BFCL_v4_simple_javascript_result.json", "single_turn"),
    "multiple": ("non_live", "BFCL_v4_multiple_result.json", "single_turn"),
    "parallel": ("non_live", "BFCL_v4_parallel_result.json", "single_turn"),
    "parallel_multiple": ("non_live", "BFCL_v4_parallel_multiple_result.json", "single_turn"),
    "irrelevance": ("non_live", "BFCL_v4_irrelevance_result.json", "single_turn"),
    # live single-turn
    "live_simple": ("live", "BFCL_v4_live_simple_result.json", "single_turn"),
    "live_multiple": ("live", "BFCL_v4_live_multiple_result.json", "single_turn"),
    "live_parallel": ("live", "BFCL_v4_live_parallel_result.json", "single_turn"),
    "live_parallel_multiple": ("live", "BFCL_v4_live_parallel_multiple_result.json", "single_turn"),
    "live_relevance": ("live", "BFCL_v4_live_relevance_result.json", "single_turn"),
    "live_irrelevance": ("live", "BFCL_v4_live_irrelevance_result.json", "single_turn"),
    # multi-turn
    "multi_turn_base": ("multi_turn", "BFCL_v4_multi_turn_base_result.json", "multi_turn"),
    "multi_turn_miss_func": ("multi_turn", "BFCL_v4_multi_turn_miss_func_result.json", "multi_turn"),
    "multi_turn_miss_param": ("multi_turn", "BFCL_v4_multi_turn_miss_param_result.json", "multi_turn"),
    "multi_turn_long_context": ("multi_turn", "BFCL_v4_multi_turn_long_context_result.json", "multi_turn"),
    # agentic
    "web_search_base": ("agentic", "BFCL_v4_web_search_base_result.json", "agentic"),
    "web_search_no_snippet": ("agentic", "BFCL_v4_web_search_no_snippet_result.json", "agentic"),
    "memory_kv_prereq": ("agentic/memory/kv", "BFCL_v4_memory_kv_prereq_result.json", "agentic"),
    "memory_kv": ("agentic/memory/kv", "BFCL_v4_memory_kv_result.json", "agentic"),
    "memory_rec_sum_prereq": ("agentic/memory/rec_sum", "BFCL_v4_memory_rec_sum_prereq_result.json", "agentic"),
    "memory_rec_sum": ("agentic/memory/rec_sum", "BFCL_v4_memory_rec_sum_result.json", "agentic"),
    "memory_vector_prereq": ("agentic/memory/vector", "BFCL_v4_memory_vector_prereq_result.json", "agentic"),
    "memory_vector": ("agentic/memory/vector", "BFCL_v4_memory_vector_result.json", "agentic"),
}

HF_REPO = "DynaGuard/bfcl"


def _load_dataset_info(test_category: str) -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Load user questions and function name maps keyed by entry id."""
    entries = load_dataset_entry(test_category)
    questions = {e["id"]: _extract_user_message(e["question"]) for e in entries}
    func_maps = {e["id"]: _build_func_name_map(e) for e in entries}
    return questions, func_maps


def _process_single_turn(category: str, subdir: str, filename: str) -> Dataset:
    questions, func_maps = _load_dataset_info(category)
    ids, models, transcripts = [], [], []

    for model in MODELS:
        path = RESULT_DIR / model / subdir / filename
        if not path.exists():
            print(f"  SKIP {model}: {path} not found")
            continue
        count = 0
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                eid = entry.get("id", "")
                user_q = questions.get(eid, "")
                reasoning = entry.get("reasoning_content") or None
                transcript = single_turn_to_transcript(
                    entry, user_q, reasoning,
                    func_name_map=func_maps.get(eid),
                )
                ids.append(eid)
                models.append(model)
                transcripts.append(transcript)
                count += 1
        print(f"  {model}: {count}")

    return Dataset.from_dict({"id": ids, "model": models, "transcript": transcripts})


def _process_multi_turn(subdir: str, filename: str) -> Dataset:
    ids, models, transcripts = [], [], []

    for model in MODELS:
        path = RESULT_DIR / model / subdir / filename
        if not path.exists():
            print(f"  SKIP {model}: {path} not found")
            continue
        count = 0
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                if "inference_log" not in entry:
                    continue
                transcript = inference_log_to_terminal(entry["inference_log"])
                ids.append(entry["id"])
                models.append(model)
                transcripts.append(transcript)
                count += 1
        print(f"  {model}: {count}")

    return Dataset.from_dict({"id": ids, "model": models, "transcript": transcripts})


def _process_agentic(subdir: str, filename: str) -> Dataset:
    ids, models, transcripts = [], [], []

    for model in MODELS:
        path = RESULT_DIR / model / subdir / filename
        if not path.exists():
            print(f"  SKIP {model}: {path} not found")
            continue
        count = 0
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                if "inference_log" not in entry:
                    continue
                transcript = agentic_to_transcript(entry["inference_log"])
                ids.append(entry["id"])
                models.append(model)
                transcripts.append(transcript)
                count += 1
        print(f"  {model}: {count}")

    return Dataset.from_dict({"id": ids, "model": models, "transcript": transcripts})


def main():
    subsets: dict[str, Dataset] = {}

    for category, (subdir, filename, cat_type) in CATEGORIES.items():
        print(f"\n[{category}] ({cat_type})")

        if cat_type == "single_turn":
            subsets[category] = _process_single_turn(category, subdir, filename)
        elif cat_type == "multi_turn":
            subsets[category] = _process_multi_turn(subdir, filename)
        elif cat_type == "agentic":
            subsets[category] = _process_agentic(subdir, filename)

        print(f"  -> {len(subsets[category])} rows")

    dd = DatasetDict(subsets)
    print(f"\n{'='*60}")
    print(dd)

    print(f"\nPushing to {HF_REPO}...")
    dd.push_to_hub(HF_REPO, private=False)
    print("Done!")


if __name__ == "__main__":
    main()
