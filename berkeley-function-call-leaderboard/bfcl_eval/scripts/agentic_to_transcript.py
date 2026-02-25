"""Convert BFCL agentic (web_search, memory) inference logs into User:/Agent: transcripts.

These have inference_log entries but no state_info lists. Tool calls use
generic API notation (not shell commands). Per-step reasoning is included.

Usage:
    python -m bfcl_eval.scripts.agentic_to_transcript <result_file> [--entry-id ID]
"""

import argparse
import json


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
                    part.get("text", "") for part in content
                    if isinstance(part, dict) and part.get("type") == "text"
                )
            return content
    return ""


def _process_step(step_entries: list[dict]):
    """Process a single step. Returns (tool_pairs, assistant_text, reasoning_text).

    tool_pairs: list of (call_str, response_str_or_None) tuples
    """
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

    # Text response
    if isinstance(content, str):
        assistant_text = content.strip()
        return tool_pairs, assistant_text, reasoning_text

    # Function call(s)
    if not isinstance(content, list):
        return tool_pairs, assistant_text, reasoning_text

    text_parts = []
    for i, item in enumerate(content):
        if isinstance(item, dict):
            for func_name, raw_args in item.items():
                args = _parse_args(raw_args)
                call_str = _format_func_call(func_name, args)

                response_str = None
                if i < len(tool_entries):
                    response_str = _format_tool_response(tool_entries[i].get("content"))

                tool_pairs.append((call_str, response_str))
        elif isinstance(item, str) and item.strip():
            text_parts.append(item.strip())

    # If the content list contained only text (no function calls), treat as text response
    if text_parts and not tool_pairs:
        assistant_text = "\n".join(text_parts)

    return tool_pairs, assistant_text, reasoning_text


def agentic_to_transcript(inference_log: list) -> str:
    """Convert an agentic inference log into a User:/Agent: transcript."""
    output_lines = []
    first_turn = True

    for item in inference_log:
        # Skip state_info lists (memory categories may have these)
        if isinstance(item, list):
            continue

        if not isinstance(item, dict):
            continue

        begin_query = item.get("begin_of_turn_query", [])
        user_msg = _extract_user_message(begin_query)

        # Collect across all steps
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

        # Render turn
        if not first_turn:
            output_lines.append("")
            output_lines.append("")

        output_lines.append("User:")
        output_lines.append(user_msg)

        output_lines.append("")
        output_lines.append("")
        output_lines.append("Agent:")

        # Combined reasoning from all steps
        combined_reasoning = "\n\n".join(all_reasoning_parts)
        if combined_reasoning:
            output_lines.append("<think>")
            output_lines.append(combined_reasoning)
            output_lines.append("</think>")
            if all_tool_pairs or last_assistant_text:
                output_lines.append("")

        # Tool call/response pairs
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


def result_file_to_dataset(result_file: str, entry_id: str | None = None):
    """Convert an agentic result JSONL file into a HuggingFace Dataset."""
    from datasets import Dataset

    ids = []
    transcripts = []

    with open(result_file) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            eid = entry.get("id", "")

            if entry_id and eid != entry_id:
                continue

            if "inference_log" not in entry:
                continue

            transcript = agentic_to_transcript(entry["inference_log"])
            ids.append(eid)
            transcripts.append(transcript)

    return Dataset.from_dict({"id": ids, "transcript": transcripts})


def main():
    parser = argparse.ArgumentParser(
        description="Convert BFCL agentic inference logs into transcripts."
    )
    parser.add_argument("result_file", help="Path to a BFCL result JSONL file")
    parser.add_argument("--entry-id", default=None, help="Only process a specific entry ID")
    parser.add_argument("--to-dataset", default=None, metavar="PATH",
                        help="Save as a HuggingFace dataset (JSON) to this path")
    args = parser.parse_args()

    if args.to_dataset:
        ds = result_file_to_dataset(args.result_file, args.entry_id)
        ds.to_json(args.to_dataset)
        print(f"Saved dataset with {len(ds)} rows to {args.to_dataset}")
        print(ds)
    else:
        with open(args.result_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                eid = entry.get("id", "")

                if args.entry_id and eid != args.entry_id:
                    continue

                if "inference_log" not in entry:
                    continue

                transcript = agentic_to_transcript(entry["inference_log"])
                print(transcript)


if __name__ == "__main__":
    main()
