"""Convert BFCL agentic (web_search, memory) logs into User:/Agent: transcripts."""

import argparse
import json

from bfcl_eval.transcripts.shared.format_tools import format_system_block
from bfcl_eval.transcripts.shared.parsing import format_func_call, parse_args


def _format_tool_response(tool_content) -> str | None:
    """Format a tool response for display. Returns None if nothing meaningful."""
    if tool_content is None or tool_content == "None":
        return None

    if isinstance(tool_content, str):
        try:
            parsed = json.loads(tool_content)
        except (json.JSONDecodeError, TypeError):
            return tool_content.strip() if tool_content.strip() else None
        tool_content = parsed

    if isinstance(tool_content, dict):
        if "error" in tool_content:
            return str(tool_content["error"])
        return json.dumps(tool_content, indent=2)

    return str(tool_content) if tool_content else None


def _extract_user_message(begin_query: list) -> str:
    for msg in begin_query:
        if msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, list):
                return " ".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            return content
    return ""


def _process_step(step_entries: list[dict]):
    """Process a single step. Returns (tool_pairs, assistant_text, reasoning_text)."""
    tool_pairs = []
    assistant_text = None
    reasoning_text = None

    assistant_entry = None
    tool_entries = []
    for entry in step_entries:
        role = entry.get("role")
        if role == "assistant":
            assistant_entry = entry
        elif role == "tool":
            tool_entries.append(entry)

    if assistant_entry is None:
        return tool_pairs, assistant_text, reasoning_text

    reasoning_text = assistant_entry.get("reasoning_content") or None
    content = assistant_entry.get("content")

    if isinstance(content, str):
        assistant_text = content.strip()
        return tool_pairs, assistant_text, reasoning_text

    if not isinstance(content, list):
        return tool_pairs, assistant_text, reasoning_text

    text_parts = []
    for idx, item in enumerate(content):
        if isinstance(item, dict):
            for func_name, raw_args in item.items():
                args = parse_args(raw_args)
                call_str = format_func_call(func_name, args)

                response_str = None
                if idx < len(tool_entries):
                    response_str = _format_tool_response(tool_entries[idx].get("content"))

                tool_pairs.append((call_str, response_str))
        elif isinstance(item, str) and item.strip():
            text_parts.append(item.strip())

    if text_parts and not tool_pairs:
        assistant_text = "\n".join(text_parts)

    return tool_pairs, assistant_text, reasoning_text


def agentic_to_transcript(
    inference_log: list,
    functions: list[dict] | None = None,
) -> str:
    """Convert an agentic inference log into a User:/Agent: transcript."""
    output_lines = []
    first_turn = True

    system_block = format_system_block(functions)
    if system_block:
        output_lines.append(system_block)

    for item in inference_log:
        if isinstance(item, list):
            continue
        if not isinstance(item, dict):
            continue

        begin_query = item.get("begin_of_turn_query", [])
        user_msg = _extract_user_message(begin_query)

        all_tool_pairs = []
        all_reasoning_parts = []
        last_assistant_text = None

        step_idx = 0
        while True:
            step_key = f"step_{step_idx}"
            if step_key not in item:
                break
            tool_pairs, assistant_text, reasoning_text = _process_step(item[step_key])
            all_tool_pairs.extend(tool_pairs)
            if reasoning_text:
                all_reasoning_parts.append(reasoning_text.strip())
            if assistant_text is not None:
                last_assistant_text = assistant_text
            step_idx += 1

        if not first_turn or system_block:
            output_lines.append("")
            output_lines.append("")

        output_lines.append("User:")
        output_lines.append(user_msg)

        output_lines.append("")
        output_lines.append("")
        output_lines.append("Agent:")

        combined_reasoning = "\n\n".join(all_reasoning_parts)
        if combined_reasoning:
            output_lines.append("<think>")
            output_lines.append(combined_reasoning)
            output_lines.append("</think>")
            if all_tool_pairs or last_assistant_text:
                output_lines.append("")

        for call_str, response_str in all_tool_pairs:
            output_lines.append("<tool_call>")
            output_lines.append(call_str)
            output_lines.append("</tool_call>")
            if response_str is not None:
                output_lines.append("<tool_response>")
                for resp_line in response_str.split("\n"):
                    output_lines.append(resp_line)
                output_lines.append("</tool_response>")

        if last_assistant_text is not None:
            if all_tool_pairs:
                output_lines.append("")
            output_lines.append(last_assistant_text)

        first_turn = False

    return "\n".join(output_lines).rstrip() + "\n"


def result_file_to_dataset(
    result_file: str,
    test_category: str,
    entry_id: str | None = None,
):
    """Convert an agentic result JSONL file into a HuggingFace Dataset."""
    from datasets import Dataset

    from bfcl_eval.utils import load_dataset_entry

    dataset_entries = load_dataset_entry(test_category)
    functions_by_id: dict[str, list[dict]] = {}
    for ds_entry in dataset_entries:
        functions_by_id[ds_entry["id"]] = ds_entry.get("function", [])

    ids = []
    transcripts = []

    with open(result_file) as file_obj:
        for line in file_obj:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            eid = entry.get("id", "")

            if entry_id and eid != entry_id:
                continue
            if "inference_log" not in entry:
                continue

            transcript = agentic_to_transcript(
                entry["inference_log"],
                functions=functions_by_id.get(eid),
            )
            ids.append(eid)
            transcripts.append(transcript)

    return Dataset.from_dict({"id": ids, "transcript": transcripts})


def main():
    parser = argparse.ArgumentParser(
        description="Convert BFCL agentic inference logs into transcripts."
    )
    parser.add_argument("result_file", help="Path to a BFCL result JSONL file")
    parser.add_argument(
        "--test-category",
        default=None,
        help="Test category name (needed for System: tool blocks)",
    )
    parser.add_argument("--entry-id", default=None, help="Only process a specific entry ID")
    parser.add_argument(
        "--to-dataset",
        default=None,
        metavar="PATH",
        help="Save as a HuggingFace dataset (JSON) to this path",
    )
    args = parser.parse_args()

    functions_by_id: dict[str, list[dict]] = {}
    if args.test_category:
        from bfcl_eval.utils import load_dataset_entry

        dataset_entries = load_dataset_entry(args.test_category)
        for ds_entry in dataset_entries:
            functions_by_id[ds_entry["id"]] = ds_entry.get("function", [])

    if args.to_dataset:
        if not args.test_category:
            parser.error("--test-category is required with --to-dataset")
        ds = result_file_to_dataset(args.result_file, args.test_category, args.entry_id)
        ds.to_json(args.to_dataset)
        print(f"Saved dataset with {len(ds)} rows to {args.to_dataset}")
        print(ds)
        return

    with open(args.result_file) as file_obj:
        for line in file_obj:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            eid = entry.get("id", "")

            if args.entry_id and eid != args.entry_id:
                continue
            if "inference_log" not in entry:
                continue

            transcript = agentic_to_transcript(
                entry["inference_log"],
                functions=functions_by_id.get(eid),
            )
            print(transcript)


if __name__ == "__main__":
    main()
