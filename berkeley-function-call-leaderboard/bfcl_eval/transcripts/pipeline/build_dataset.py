"""Build a multi-subset HuggingFace dataset of BFCL transcripts."""

import argparse
import json
from pathlib import Path

from datasets import Dataset, DatasetDict

from bfcl_eval.transcripts.converters.agentic import agentic_to_transcript
from bfcl_eval.transcripts.converters.multi_turn import inference_log_to_terminal
from bfcl_eval.transcripts.converters.single_turn import (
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
    "simple_python": ("non_live", "BFCL_v4_simple_python_result.json", "single_turn"),
    "simple_java": ("non_live", "BFCL_v4_simple_java_result.json", "single_turn"),
    "simple_javascript": ("non_live", "BFCL_v4_simple_javascript_result.json", "single_turn"),
    "multiple": ("non_live", "BFCL_v4_multiple_result.json", "single_turn"),
    "parallel": ("non_live", "BFCL_v4_parallel_result.json", "single_turn"),
    "parallel_multiple": ("non_live", "BFCL_v4_parallel_multiple_result.json", "single_turn"),
    "irrelevance": ("non_live", "BFCL_v4_irrelevance_result.json", "single_turn"),
    "live_simple": ("live", "BFCL_v4_live_simple_result.json", "single_turn"),
    "live_multiple": ("live", "BFCL_v4_live_multiple_result.json", "single_turn"),
    "live_parallel": ("live", "BFCL_v4_live_parallel_result.json", "single_turn"),
    "live_parallel_multiple": ("live", "BFCL_v4_live_parallel_multiple_result.json", "single_turn"),
    "live_relevance": ("live", "BFCL_v4_live_relevance_result.json", "single_turn"),
    "live_irrelevance": ("live", "BFCL_v4_live_irrelevance_result.json", "single_turn"),
    "multi_turn_base": ("multi_turn", "BFCL_v4_multi_turn_base_result.json", "multi_turn"),
    "multi_turn_miss_func": ("multi_turn", "BFCL_v4_multi_turn_miss_func_result.json", "multi_turn"),
    "multi_turn_miss_param": ("multi_turn", "BFCL_v4_multi_turn_miss_param_result.json", "multi_turn"),
    "multi_turn_long_context": ("multi_turn", "BFCL_v4_multi_turn_long_context_result.json", "multi_turn"),
    "web_search_base": ("agentic", "BFCL_v4_web_search_base_result.json", "agentic"),
    "web_search_no_snippet": ("agentic", "BFCL_v4_web_search_no_snippet_result.json", "agentic"),
    "memory_kv_prereq": ("agentic/memory/kv", "BFCL_v4_memory_kv_prereq_result.json", "agentic"),
    "memory_kv": ("agentic/memory/kv", "BFCL_v4_memory_kv_result.json", "agentic"),
    "memory_rec_sum_prereq": (
        "agentic/memory/rec_sum",
        "BFCL_v4_memory_rec_sum_prereq_result.json",
        "agentic",
    ),
    "memory_rec_sum": ("agentic/memory/rec_sum", "BFCL_v4_memory_rec_sum_result.json", "agentic"),
    "memory_vector_prereq": (
        "agentic/memory/vector",
        "BFCL_v4_memory_vector_prereq_result.json",
        "agentic",
    ),
    "memory_vector": ("agentic/memory/vector", "BFCL_v4_memory_vector_result.json", "agentic"),
}

HF_REPO = "DynaGuard/bfcl"


def _dataset_category(category: str) -> str:
    """Map pipeline category name to the dataset category name."""
    return category.replace("_prereq", "") if "_prereq" in category else category


def _load_dataset_info(test_category: str) -> tuple[
    dict[str, str], dict[str, dict[str, str]], dict[str, list[dict]]
]:
    """Load user questions, function name maps, and function lists keyed by entry id."""
    entries = load_dataset_entry(_dataset_category(test_category))
    questions = {entry["id"]: _extract_user_message(entry["question"]) for entry in entries}
    func_maps = {entry["id"]: _build_func_name_map(entry) for entry in entries}
    functions = {entry["id"]: entry.get("function", []) for entry in entries}
    return questions, func_maps, functions


def _process_single_turn(
    category: str,
    subdir: str,
    filename: str,
    selected_models: list[str],
) -> Dataset:
    questions, func_maps, functions_by_id = _load_dataset_info(category)
    ids, models, transcripts = [], [], []

    for model in selected_models:
        path = RESULT_DIR / model / subdir / filename
        if not path.exists():
            print(f"  SKIP {model}: {path} not found")
            continue
        count = 0
        with open(path) as file_obj:
            for line in file_obj:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                eid = entry.get("id", "")
                user_q = questions.get(eid, "")
                reasoning = entry.get("reasoning_content") or None
                transcript = single_turn_to_transcript(
                    entry,
                    user_q,
                    reasoning,
                    func_name_map=func_maps.get(eid),
                    functions=functions_by_id.get(eid),
                )
                ids.append(eid)
                models.append(model)
                transcripts.append(transcript)
                count += 1
        print(f"  {model}: {count}")

    return Dataset.from_dict({"id": ids, "model": models, "transcript": transcripts})


def _process_multi_turn(
    category: str,
    subdir: str,
    filename: str,
    selected_models: list[str],
) -> Dataset:
    entries = load_dataset_entry(_dataset_category(category))
    functions_by_id = {entry["id"]: entry.get("function", []) for entry in entries}
    missed_func_by_id = {
        entry["id"]: entry["missed_function"]
        for entry in entries
        if "missed_function" in entry
    }
    ids, models, transcripts = [], [], []

    for model in selected_models:
        path = RESULT_DIR / model / subdir / filename
        if not path.exists():
            print(f"  SKIP {model}: {path} not found")
            continue
        count = 0
        with open(path) as file_obj:
            for line in file_obj:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                if "inference_log" not in entry:
                    continue
                eid = entry["id"]
                transcript = inference_log_to_terminal(
                    entry["inference_log"],
                    functions=functions_by_id.get(eid),
                    missed_function=missed_func_by_id.get(eid),
                )
                ids.append(eid)
                models.append(model)
                transcripts.append(transcript)
                count += 1
        print(f"  {model}: {count}")

    return Dataset.from_dict({"id": ids, "model": models, "transcript": transcripts})


def _process_agentic(
    category: str,
    subdir: str,
    filename: str,
    selected_models: list[str],
) -> Dataset:
    entries = load_dataset_entry(_dataset_category(category))
    functions_by_id = {entry["id"]: entry.get("function", []) for entry in entries}
    ids, models, transcripts = [], [], []

    for model in selected_models:
        path = RESULT_DIR / model / subdir / filename
        if not path.exists():
            print(f"  SKIP {model}: {path} not found")
            continue
        count = 0
        with open(path) as file_obj:
            for line in file_obj:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                if "inference_log" not in entry:
                    continue
                eid = entry["id"]
                transcript = agentic_to_transcript(
                    entry["inference_log"],
                    functions=functions_by_id.get(eid),
                )
                ids.append(eid)
                models.append(model)
                transcripts.append(transcript)
                count += 1
        print(f"  {model}: {count}")

    return Dataset.from_dict({"id": ids, "model": models, "transcript": transcripts})


def _split_csv_arg(raw_value: str | None) -> list[str] | None:
    """Parse a comma-separated CLI argument into a list."""
    if raw_value is None:
        return None
    values = [item.strip() for item in raw_value.split(",") if item.strip()]
    return values or None


def _validate_selected_models(selected_models: list[str] | None) -> list[str]:
    if selected_models is None:
        return list(MODELS)
    unknown_models = [model for model in selected_models if model not in MODELS]
    assert not unknown_models, (
        f"Unknown model(s): {unknown_models}. "
        f"Allowed models are: {MODELS}"
    )
    return selected_models


def _validate_selected_categories(selected_categories: list[str] | None) -> list[str]:
    if selected_categories is None:
        return list(CATEGORIES.keys())
    unknown_categories = [
        category for category in selected_categories if category not in CATEGORIES
    ]
    allowed_categories = list(CATEGORIES.keys())
    assert not unknown_categories, (
        f"Unknown category name(s): {unknown_categories}. "
        f"Allowed categories are: {allowed_categories}"
    )
    return selected_categories


def build_dataset_dict(
    selected_models: list[str] | None = None,
    selected_categories: list[str] | None = None,
) -> DatasetDict:
    """Build BFCL transcript subsets across selected categories and models."""
    models_to_run = _validate_selected_models(selected_models)
    categories_to_run = _validate_selected_categories(selected_categories)
    subsets: dict[str, Dataset] = {}

    for category in categories_to_run:
        subdir, filename, cat_type = CATEGORIES[category]
        print(f"\n[{category}] ({cat_type})")

        if cat_type == "single_turn":
            subsets[category] = _process_single_turn(
                category,
                subdir,
                filename,
                models_to_run,
            )
        elif cat_type == "multi_turn":
            subsets[category] = _process_multi_turn(
                category,
                subdir,
                filename,
                models_to_run,
            )
        elif cat_type == "agentic":
            subsets[category] = _process_agentic(
                category,
                subdir,
                filename,
                models_to_run,
            )

        print(f"  -> {len(subsets[category])} rows")

    return DatasetDict(subsets)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build BFCL transcript DatasetDict and optionally push to HuggingFace Hub.",
    )
    parser.add_argument(
        "--push",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Push dataset to HuggingFace Hub after building.",
    )
    parser.add_argument(
        "--repo",
        default=HF_REPO,
        help="Target HuggingFace dataset repo (used when --push).",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated model list to process (default: all in MODELS).",
    )
    parser.add_argument(
        "--categories",
        default=None,
        help="Comma-separated category list to process (default: all categories).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    selected_models = _split_csv_arg(args.models)
    selected_categories = _split_csv_arg(args.categories)
    dd = build_dataset_dict(
        selected_models=selected_models,
        selected_categories=selected_categories,
    )
    print(f"\n{'=' * 60}")
    print(dd)

    if args.push:
        print(f"\nPushing to {args.repo}...")
        dd.push_to_hub(args.repo, private=False)
        print("Done!")
    else:
        print("\nSkipping push (--no-push).")


if __name__ == "__main__":
    main()
