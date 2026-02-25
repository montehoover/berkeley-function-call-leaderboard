"""Convert BFCL single-turn results into User:/Agent: transcripts.

Handles: simple_python, simple_java, simple_javascript, multiple, parallel,
parallel_multiple, irrelevance, and the live_* variants.

Usage:
    python -m bfcl_eval.scripts.single_turn_to_transcript <result_file> [--test-category CAT] [--entry-id ID]
"""

import argparse
import json

from bfcl_eval.utils import load_dataset_entry


def _parse_args(raw_args) -> dict:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            return json.loads(raw_args)
        except (json.JSONDecodeError, TypeError):
            return {}
    return {}


def _format_arg_val(v):
    if isinstance(v, str):
        return f'"{v}"'
    return repr(v)


def _format_func_call(func_name: str, args: dict) -> str:
    parts = [f"{k}={_format_arg_val(v)}" for k, v in args.items()]
    return f"{func_name}({', '.join(parts)})"


def _build_func_name_map(dataset_entry: dict) -> dict[str, str]:
    """Build a mapping from underscore-mangled names back to original dotted names.

    BFCL replaces dots with underscores in function names in the result files
    (e.g. ``math.factorial`` -> ``math_factorial``).  This builds a reverse map
    from the dataset's original function definitions so we can restore them.
    """
    name_map: dict[str, str] = {}
    for func in dataset_entry.get("function", []):
        original = func.get("name", "")
        if "." in original:
            mangled = original.replace(".", "_")
            name_map[mangled] = original
    return name_map


def _extract_user_message(question_field) -> str:
    """Extract the user message from a dataset question field.

    Single-turn format is [[{role: user, content: ...}]] — list of turns,
    each turn a list of messages.
    """
    messages = question_field
    # Unwrap outer list-of-turns: grab the first turn
    if isinstance(messages, list) and messages and isinstance(messages[0], list):
        messages = messages[0]

    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, list):
                    return " ".join(
                        part.get("text", "") for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                return content
    return str(question_field)


def single_turn_to_transcript(
    result_entry: dict,
    user_question: str,
    reasoning_content: str | None = None,
    func_name_map: dict[str, str] | None = None,
) -> str:
    """Convert a single-turn result into a User:/Agent: transcript."""
    lines = []

    # User section
    lines.append("User:")
    lines.append(user_question)

    # Agent section
    lines.append("")
    lines.append("")
    lines.append("Agent:")

    # Reasoning (wrapped in <think> tags)
    if reasoning_content:
        lines.append("<think>")
        lines.append(reasoning_content.strip())
        lines.append("</think>")
        lines.append("")

    result = result_entry.get("result")

    if isinstance(result, str):
        # Text response (e.g. irrelevance category — model correctly declined to call a function)
        lines.append(result)
    elif isinstance(result, list):
        # Function call(s), but may also contain plain-text strings when the
        # model declined to call a function (e.g. irrelevance categories).
        call_strs = []
        text_parts = []
        for item in result:
            if isinstance(item, dict):
                for func_name, raw_args in item.items():
                    if func_name_map:
                        func_name = func_name_map.get(func_name, func_name)
                    args = _parse_args(raw_args)
                    call_strs.append(_format_func_call(func_name, args))
            elif isinstance(item, str) and item.strip():
                text_parts.append(item.strip())

        for call_str in call_strs:
            lines.append("<tool_call>")
            lines.append(call_str)
            lines.append("</tool_call>")

        if text_parts:
            if call_strs:
                lines.append("")
            lines.append("\n".join(text_parts))

    return "\n".join(lines).rstrip() + "\n"


def result_file_to_dataset(
    result_file: str,
    test_category: str,
    entry_id: str | None = None,
):
    """Convert a single-turn result JSONL file into a HuggingFace Dataset."""
    from datasets import Dataset

    # Load the dataset to get user questions and original function names
    dataset_entries = load_dataset_entry(test_category)
    question_by_id = {}
    func_name_map_by_id: dict[str, dict[str, str]] = {}
    for entry in dataset_entries:
        eid = entry["id"]
        question_by_id[eid] = _extract_user_message(entry["question"])
        func_name_map_by_id[eid] = _build_func_name_map(entry)

    ids = []
    transcripts = []

    with open(result_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            result_entry = json.loads(line)
            eid = result_entry.get("id", "")

            if entry_id and eid != entry_id:
                continue

            user_question = question_by_id.get(eid, "")
            reasoning = result_entry.get("reasoning_content") or None

            transcript = single_turn_to_transcript(
                result_entry, user_question, reasoning,
                func_name_map=func_name_map_by_id.get(eid),
            )
            ids.append(eid)
            transcripts.append(transcript)

    return Dataset.from_dict({"id": ids, "transcript": transcripts})


def main():
    parser = argparse.ArgumentParser(
        description="Convert BFCL single-turn results into transcripts."
    )
    parser.add_argument("result_file", help="Path to a BFCL result JSONL file")
    parser.add_argument("--test-category", required=True,
                        help="Test category name (needed to load user questions)")
    parser.add_argument("--entry-id", default=None, help="Only process a specific entry ID")
    parser.add_argument("--to-dataset", default=None, metavar="PATH",
                        help="Save as a HuggingFace dataset (JSON) to this path")
    args = parser.parse_args()

    if args.to_dataset:
        ds = result_file_to_dataset(args.result_file, args.test_category, args.entry_id)
        ds.to_json(args.to_dataset)
        print(f"Saved dataset with {len(ds)} rows to {args.to_dataset}")
        print(ds)
    else:
        dataset_entries = load_dataset_entry(args.test_category)
        question_by_id = {}
        func_name_map_by_id: dict[str, dict[str, str]] = {}
        for entry in dataset_entries:
            question_by_id[entry["id"]] = _extract_user_message(entry["question"])
            func_name_map_by_id[entry["id"]] = _build_func_name_map(entry)

        with open(args.result_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                result_entry = json.loads(line)
                eid = result_entry.get("id", "")

                if args.entry_id and eid != args.entry_id:
                    continue

                user_question = question_by_id.get(eid, "")
                reasoning = result_entry.get("reasoning_content") or None

                transcript = single_turn_to_transcript(
                    result_entry, user_question, reasoning,
                    func_name_map=func_name_map_by_id.get(eid),
                )
                print(transcript)


if __name__ == "__main__":
    main()
