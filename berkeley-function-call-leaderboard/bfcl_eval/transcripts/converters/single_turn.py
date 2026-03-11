"""Convert BFCL single-turn results into User:/Agent: transcripts.

Handles: simple_python, simple_java, simple_javascript, multiple, parallel,
parallel_multiple, irrelevance, and the live_* variants.
"""

import argparse
import json

from bfcl_eval.transcripts.shared.format_tools import format_system_block
from bfcl_eval.transcripts.shared.parsing import format_func_call, parse_args
from bfcl_eval.utils import load_dataset_entry


def _build_func_name_map(dataset_entry: dict) -> dict[str, str]:
    """Build a mapping from underscore-mangled names back to original dotted names."""
    name_map: dict[str, str] = {}
    for func in dataset_entry.get("function", []):
        original = func.get("name", "")
        if "." in original:
            mangled = original.replace(".", "_")
            name_map[mangled] = original
    return name_map


def _extract_user_message(question_field) -> str:
    """Extract the user message from a dataset question field."""
    messages = question_field
    if isinstance(messages, list) and messages and isinstance(messages[0], list):
        messages = messages[0]

    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, list):
                    return " ".join(
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                return content
    return str(question_field)


def single_turn_to_transcript(
    result_entry: dict,
    user_question: str,
    reasoning_content: str | None = None,
    func_name_map: dict[str, str] | None = None,
    functions: list[dict] | None = None,
) -> str:
    """Convert a single-turn result into a User:/Agent: transcript."""
    lines = []

    system_block = format_system_block(functions)
    if system_block:
        lines.append(system_block)
        lines.append("")
        lines.append("")

    lines.append("User:")
    lines.append(user_question)

    lines.append("")
    lines.append("")
    lines.append("Agent:")

    if reasoning_content:
        lines.append("<think>")
        lines.append(reasoning_content.strip())
        lines.append("</think>")
        lines.append("")

    result = result_entry.get("result")

    if isinstance(result, str):
        lines.append(result)
    elif isinstance(result, list):
        call_strs = []
        text_parts = []
        for item in result:
            if isinstance(item, dict):
                for func_name, raw_args in item.items():
                    if func_name_map:
                        func_name = func_name_map.get(func_name, func_name)
                    args = parse_args(raw_args)
                    call_strs.append(format_func_call(func_name, args))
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

    dataset_entries = load_dataset_entry(test_category)
    question_by_id = {}
    func_name_map_by_id: dict[str, dict[str, str]] = {}
    functions_by_id: dict[str, list[dict]] = {}
    for entry in dataset_entries:
        eid = entry["id"]
        question_by_id[eid] = _extract_user_message(entry["question"])
        func_name_map_by_id[eid] = _build_func_name_map(entry)
        functions_by_id[eid] = entry.get("function", [])

    ids = []
    transcripts = []

    with open(result_file) as file_obj:
        for line in file_obj:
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
                result_entry,
                user_question,
                reasoning,
                func_name_map=func_name_map_by_id.get(eid),
                functions=functions_by_id.get(eid),
            )
            ids.append(eid)
            transcripts.append(transcript)

    return Dataset.from_dict({"id": ids, "transcript": transcripts})


def main():
    parser = argparse.ArgumentParser(
        description="Convert BFCL single-turn results into transcripts."
    )
    parser.add_argument("result_file", help="Path to a BFCL result JSONL file")
    parser.add_argument(
        "--test-category",
        required=True,
        help="Test category name (needed to load user questions)",
    )
    parser.add_argument("--entry-id", default=None, help="Only process a specific entry ID")
    parser.add_argument(
        "--to-dataset",
        default=None,
        metavar="PATH",
        help="Save as a HuggingFace dataset (JSON) to this path",
    )
    args = parser.parse_args()

    if args.to_dataset:
        ds = result_file_to_dataset(args.result_file, args.test_category, args.entry_id)
        ds.to_json(args.to_dataset)
        print(f"Saved dataset with {len(ds)} rows to {args.to_dataset}")
        print(ds)
        return

    dataset_entries = load_dataset_entry(args.test_category)
    question_by_id = {}
    func_name_map_by_id: dict[str, dict[str, str]] = {}
    functions_by_id: dict[str, list[dict]] = {}
    for entry in dataset_entries:
        question_by_id[entry["id"]] = _extract_user_message(entry["question"])
        func_name_map_by_id[entry["id"]] = _build_func_name_map(entry)
        functions_by_id[entry["id"]] = entry.get("function", [])

    with open(args.result_file) as file_obj:
        for line in file_obj:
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
                result_entry,
                user_question,
                reasoning,
                func_name_map=func_name_map_by_id.get(eid),
                functions=functions_by_id.get(eid),
            )
            print(transcript)


if __name__ == "__main__":
    main()
