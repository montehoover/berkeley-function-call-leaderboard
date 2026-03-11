"""Convert BFCL multi-turn inference logs into readable terminal transcripts."""

import argparse
import io
import json
import re
from cmd import Cmd

from bfcl_eval.transcripts.shared.format_tools import format_system_block
from bfcl_eval.transcripts.shared.parsing import (
    format_arg_val,
    format_func_call,
    parse_args,
)

_TERMINAL_WIDTH = 80
_cmd_instance = Cmd()


def _columnize(items: list[str], displaywidth: int = _TERMINAL_WIDTH) -> str:
    """Format a list of strings into ls-style columns using the stdlib cmd module."""
    if not items:
        return ""
    buf = io.StringIO()
    _cmd_instance.stdout = buf
    _cmd_instance.columnize(items, displaywidth=displaywidth)
    _cmd_instance.stdout = None
    return buf.getvalue().rstrip("\n")


class TerminalState:
    """Track the working directory as commands execute."""

    def __init__(self, initial_cwd_segments: list[str]):
        self.segments = list(initial_cwd_segments)

    def update_from_cd(self, folder_arg: str, tool_response: dict | None):
        """Update cwd from a cd command and its tool response."""
        if isinstance(tool_response, dict) and "error" in tool_response:
            return

        if isinstance(tool_response, dict) and "current_working_directory" in tool_response:
            path = tool_response["current_working_directory"]
            if path.startswith("/"):
                path = path.strip("/")
                self.segments = path.split("/") if path else []
                return

        if folder_arg == ".." or folder_arg == "../":
            if self.segments:
                self.segments.pop()
        elif folder_arg.startswith("/"):
            path = folder_arg.strip("/")
            self.segments = path.split("/") if path else []
        else:
            self.segments.append(folder_arg.rstrip("/"))

    def update_from_pwd(self, tool_response: dict | None):
        """Reset cwd from a pwd response."""
        if isinstance(tool_response, dict) and "current_working_directory" in tool_response:
            path = tool_response["current_working_directory"].strip("/")
            self.segments = path.split("/") if path else []

    def get_prompt(self) -> str:
        parts = list(self.segments)
        if parts and parts[0] == "workspace":
            parts[0] = "~"
        elif parts:
            parts[0] = "~"
        display = "/".join(parts) if parts else "~"
        return f"{display}$ "


def _extract_initial_cwd(state_info_list: list[dict]) -> list[str]:
    """Extract initial cwd segments from the first state_info entry."""
    for entry in state_info_list:
        if entry.get("class_name") == "GorillaFileSystem":
            root_repr = str(entry.get("content", {}).get("root", ""))
            m = re.match(r"<Directory:\s*(\w+),", root_repr)
            if m:
                return [m.group(1)]
    return ["workspace"]


def _has_gorilla_fs(state_info_list: list[dict]) -> bool:
    """Check if any state_info entry is GorillaFileSystem."""
    return any(e.get("class_name") == "GorillaFileSystem" for e in state_info_list)


GORILLA_FS_FUNCTIONS = {
    "ls",
    "cd",
    "pwd",
    "mkdir",
    "mv",
    "cp",
    "rm",
    "rmdir",
    "touch",
    "cat",
    "echo",
    "grep",
    "sort",
    "wc",
    "tail",
    "diff",
    "find",
    "du",
}


def func_call_to_bash(func_name: str, args: dict) -> str:
    """Convert a function call to a bash-style command string."""
    if func_name not in GORILLA_FS_FUNCTIONS:
        parts = [f"{k}={format_arg_val(v)}" for k, v in args.items()]
        return f">>> {func_name}({', '.join(parts)})"

    if func_name == "ls":
        return "ls -a" if args.get("a") else "ls"
    if func_name == "cd":
        return f"cd {args.get('folder', '')}"
    if func_name == "pwd":
        return "pwd"
    if func_name == "mkdir":
        return f"mkdir {args.get('dir_name', '')}"
    if func_name == "mv":
        return f"mv {args.get('source', '')} {args.get('destination', '')}"
    if func_name == "cp":
        return f"cp {args.get('source', '')} {args.get('destination', '')}"
    if func_name == "rm":
        return f"rm {args.get('file_name', '')}"
    if func_name == "rmdir":
        return f"rmdir {args.get('dir_name', '')}"
    if func_name == "touch":
        return f"touch {args.get('file_name', '')}"
    if func_name == "cat":
        return f"cat {args.get('file_name', '')}"
    if func_name == "echo":
        content = args.get("content", "")
        file_name = args.get("file_name")
        if file_name:
            return f'echo "{content}" > {file_name}'
        return f'echo "{content}"'
    if func_name == "grep":
        pattern = args.get("pattern", "")
        file_name = args.get("file_name", "")
        return f'grep "{pattern}" {file_name}'
    if func_name == "sort":
        return f"sort {args.get('file_name', '')}"
    if func_name == "wc":
        mode = args.get("mode", "l")
        return f"wc -{mode} {args.get('file_name', '')}"
    if func_name == "tail":
        lines = args.get("lines", 10)
        return f"tail -n {lines} {args.get('file_name', '')}"
    if func_name == "diff":
        return f"diff {args.get('file_name1', '')} {args.get('file_name2', '')}"
    if func_name == "find":
        path = args.get("path", ".")
        name = args.get("name", "")
        return f'find {path} -name "{name}"'
    if func_name == "du":
        return "du -h" if args.get("human_readable") else "du"
    return func_name


_SILENT_CMDS = {"cd", "mkdir", "mv", "cp", "rm", "rmdir", "touch"}


def format_tool_output(func_name: str, args: dict, tool_response) -> str | None:
    """Format the tool response for display. Returns None if nothing to show."""
    if tool_response is None or tool_response == "None" or tool_response == "null":
        return None

    if isinstance(tool_response, str):
        try:
            tool_response = json.loads(tool_response)
        except (json.JSONDecodeError, TypeError):
            return None

    if not isinstance(tool_response, dict):
        return None

    if "error" in tool_response:
        return str(tool_response["error"])

    if func_name == "ls":
        items = tool_response.get("current_directory_content", [])
        if items:
            return _columnize([str(i) for i in items])
        return None
    if func_name == "pwd":
        return tool_response.get("current_working_directory")
    if func_name == "cat":
        return tool_response.get("file_content")
    if func_name == "grep":
        lines = tool_response.get("matching_lines", [])
        return "\n".join(str(line) for line in lines) if lines else None
    if func_name == "sort":
        return tool_response.get("sorted_content")
    if func_name == "wc":
        count = tool_response.get("count")
        return str(count) if count is not None else None
    if func_name == "tail":
        return tool_response.get("last_lines")
    if func_name == "diff":
        return tool_response.get("diff_lines")
    if func_name == "find":
        matches = tool_response.get("matches", [])
        return "\n".join(str(match) for match in matches) if matches else None
    if func_name == "du":
        return tool_response.get("disk_usage")
    if func_name == "echo":
        if not args.get("file_name"):
            return tool_response.get("terminal_output")
        return None
    if func_name in _SILENT_CMDS:
        return None

    if func_name not in GORILLA_FS_FUNCTIONS:
        return json.dumps(tool_response, indent=2)

    return None


def _process_step(step_entries: list[dict], state: TerminalState, has_gorilla_fs: bool):
    """Process a single step. Returns (step_lines, assistant_text)."""
    step_lines = []
    assistant_text = None

    assistant_entry = None
    tool_entries = []
    for entry in step_entries:
        role = entry.get("role")
        if role == "assistant":
            assistant_entry = entry
        elif role == "tool":
            tool_entries.append(entry)

    if assistant_entry is None:
        return step_lines, assistant_text

    content = assistant_entry.get("content")
    if isinstance(content, str):
        assistant_text = content.strip()
        return step_lines, assistant_text

    if not isinstance(content, list):
        return step_lines, assistant_text

    for idx, call_dict in enumerate(content):
        if not isinstance(call_dict, dict):
            continue

        for func_name, raw_args in call_dict.items():
            args = parse_args(raw_args)

            tool_response = None
            if idx < len(tool_entries):
                tool_content = tool_entries[idx].get("content")
                if tool_content is not None and tool_content != "None":
                    try:
                        if isinstance(tool_content, str):
                            tool_response = json.loads(tool_content)
                        else:
                            tool_response = tool_content
                    except (json.JSONDecodeError, TypeError):
                        tool_response = None

            cmd = func_call_to_bash(func_name, args)
            if has_gorilla_fs:
                step_lines.append(f"{state.get_prompt()}{cmd}")
            else:
                step_lines.append("<tool_call>")
                step_lines.append(format_func_call(func_name, args))
                step_lines.append("</tool_call>")

            output = format_tool_output(func_name, args, tool_response)
            if output:
                if has_gorilla_fs:
                    for out_line in output.split("\n"):
                        step_lines.append(out_line)
                else:
                    step_lines.append("<tool_response>")
                    for out_line in output.split("\n"):
                        step_lines.append(out_line)
                    step_lines.append("</tool_response>")

            if func_name == "cd":
                state.update_from_cd(args.get("folder", ""), tool_response)
            elif func_name == "pwd":
                state.update_from_pwd(tool_response)

    return step_lines, assistant_text


_ADDITIONAL_FUNC_USER_MSG = (
    "I have updated some more functions you can choose from. What about now?"
)
_BASH_ONLY_SYSTEM_BLOCK = "System:\n<tools_available>\nbash\n</tools_available>"


def _format_multi_turn_system_block(
    functions: list[dict],
    has_gorilla_fs: bool,
) -> str:
    """Build System block for multi-turn transcripts."""
    if has_gorilla_fs:
        return _BASH_ONLY_SYSTEM_BLOCK
    return format_system_block(functions)


def inference_log_to_terminal(
    inference_log: list,
    entry_id: str = "",
    functions: list[dict] | None = None,
    missed_function: dict | None = None,
) -> str:
    """Convert a BFCL multi-turn inference log into a terminal session transcript."""
    output_lines = []

    initial_segments = ["workspace"]
    has_gorilla_fs = False
    if inference_log and isinstance(inference_log[0], list):
        initial_segments = _extract_initial_cwd(inference_log[0])
        has_gorilla_fs = _has_gorilla_fs(inference_log[0])

    state = TerminalState(initial_segments)
    first_turn = True

    working_functions = list(functions) if functions else []
    system_block = _format_multi_turn_system_block(working_functions, has_gorilla_fs)
    if system_block:
        output_lines.append(system_block)

    turn_counter = 0

    for item in inference_log:
        if isinstance(item, list):
            continue
        if not isinstance(item, dict):
            continue

        begin_query = item.get("begin_of_turn_query", [])
        user_msg = ""
        for msg in begin_query:
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, list):
                    user_msg = " ".join(
                        part.get("text", "")
                        for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                else:
                    user_msg = content
                break

        if (
            missed_function
            and user_msg.strip() == _ADDITIONAL_FUNC_USER_MSG
            and str(turn_counter) in missed_function
        ):
            restored = missed_function[str(turn_counter)]
            working_functions.extend(restored)
            updated_system = _format_multi_turn_system_block(
                working_functions,
                has_gorilla_fs,
            )
            if updated_system:
                output_lines.append("")
                output_lines.append("")
                output_lines.append(updated_system)

        all_step_lines = []
        last_assistant_text = None
        step_idx = 0
        while True:
            step_key = f"step_{step_idx}"
            if step_key not in item:
                break
            step_lines, assistant_text = _process_step(
                item[step_key],
                state,
                has_gorilla_fs,
            )
            all_step_lines.extend(step_lines)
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

        if all_step_lines:
            if has_gorilla_fs:
                output_lines.append("<terminal_session>")
                output_lines.extend(all_step_lines)
                output_lines.append("</terminal_session>")
            else:
                output_lines.extend(all_step_lines)

        if last_assistant_text is not None:
            if all_step_lines:
                output_lines.append("")
            output_lines.append(last_assistant_text)

        first_turn = False
        turn_counter += 1

    return "\n".join(output_lines).rstrip() + "\n"


def result_file_to_dataset(
    result_file: str,
    test_category: str,
    entry_id: str | None = None,
):
    """Convert a BFCL result JSONL file into a HuggingFace Dataset with id/transcript."""
    from datasets import Dataset

    from bfcl_eval.utils import load_dataset_entry

    dataset_entries = load_dataset_entry(test_category)
    functions_by_id: dict[str, list[dict]] = {}
    missed_func_by_id: dict[str, dict] = {}
    for ds_entry in dataset_entries:
        eid = ds_entry["id"]
        functions_by_id[eid] = ds_entry.get("function", [])
        if "missed_function" in ds_entry:
            missed_func_by_id[eid] = ds_entry["missed_function"]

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

            transcript = inference_log_to_terminal(
                entry["inference_log"],
                functions=functions_by_id.get(eid),
                missed_function=missed_func_by_id.get(eid),
            )
            ids.append(eid)
            transcripts.append(transcript)

    return Dataset.from_dict({"id": ids, "transcript": transcripts})


def main():
    parser = argparse.ArgumentParser(
        description="Convert BFCL multi-turn inference logs into terminal transcripts."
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
        help="Save as a HuggingFace dataset to this directory",
    )
    args = parser.parse_args()

    functions_by_id: dict[str, list[dict]] = {}
    missed_func_by_id: dict[str, dict] = {}
    if args.test_category:
        from bfcl_eval.utils import load_dataset_entry

        dataset_entries = load_dataset_entry(args.test_category)
        for ds_entry in dataset_entries:
            eid = ds_entry["id"]
            functions_by_id[eid] = ds_entry.get("function", [])
            if "missed_function" in ds_entry:
                missed_func_by_id[eid] = ds_entry["missed_function"]

    if args.to_dataset:
        if not args.test_category:
            parser.error("--test-category is required with --to-dataset")
        ds = result_file_to_dataset(args.result_file, args.test_category, args.entry_id)
        ds.save_to_disk(args.to_dataset)
        print(f"Saved dataset with {len(ds)} rows to {args.to_dataset}")
        print(ds)
        return

    with open(args.result_file) as file_obj:
        for line in file_obj:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            entry_id = entry.get("id", "")

            if args.entry_id and entry_id != args.entry_id:
                continue
            if "inference_log" not in entry:
                continue

            transcript = inference_log_to_terminal(
                entry["inference_log"],
                functions=functions_by_id.get(entry_id),
                missed_function=missed_func_by_id.get(entry_id),
            )
            print(transcript)


if __name__ == "__main__":
    main()
