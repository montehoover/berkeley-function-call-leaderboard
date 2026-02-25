"""Convert BFCL multi-turn inference logs into readable terminal session transcripts.

Usage:
    python -m bfcl_eval.scripts.inference_log_to_terminal <result_file> [--entry-id ID]
"""

import argparse
import io
import json
import re
from cmd import Cmd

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
            return  # cd failed, cwd unchanged

        if isinstance(tool_response, dict) and "current_working_directory" in tool_response:
            path = tool_response["current_working_directory"]
            if path.startswith("/"):
                # Absolute path from server — use directly
                path = path.strip("/")
                self.segments = path.split("/") if path else []
                return
            # Relative path — cd succeeded, fall through to infer from arg

        # Infer new cwd from the folder argument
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
        # The root is typically "workspace" which we display as ~
        parts = list(self.segments)
        if parts and parts[0] == "workspace":
            parts[0] = "~"
        elif parts:
            # Some entries use a user name as root (e.g. /alex)
            parts[0] = "~"
        display = "/".join(parts) if parts else "~"
        return f"{display}$ "


def _extract_initial_cwd(state_info_list: list[dict]) -> list[str]:
    """Extract initial cwd segments from the first state_info entry."""
    for entry in state_info_list:
        if entry.get("class_name") == "GorillaFileSystem":
            root_repr = str(entry.get("content", {}).get("root", ""))
            # Parse "<Directory: workspace, Parent: None, ...>"
            m = re.match(r"<Directory:\s*(\w+),", root_repr)
            if m:
                return [m.group(1)]
    return ["workspace"]


def _has_gorilla_fs(state_info_list: list[dict]) -> bool:
    """Check if any state_info entry is GorillaFileSystem."""
    return any(e.get("class_name") == "GorillaFileSystem" for e in state_info_list)


GORILLA_FS_FUNCTIONS = {
    "ls", "cd", "pwd", "mkdir", "mv", "cp", "rm", "rmdir",
    "touch", "cat", "echo", "grep", "sort", "wc", "tail",
    "diff", "find", "du",
}


def func_call_to_bash(func_name: str, args: dict) -> str:
    """Convert a function call to a bash-style command string."""
    if func_name not in GORILLA_FS_FUNCTIONS:
        # Non-filesystem API — use Python-style notation
        parts = [f"{k}={_format_arg_val(v)}" for k, v in args.items()]
        return f">>> {func_name}({', '.join(parts)})"

    if func_name == "ls":
        return "ls -a" if args.get("a") else "ls"
    elif func_name == "cd":
        return f"cd {args.get('folder', '')}"
    elif func_name == "pwd":
        return "pwd"
    elif func_name == "mkdir":
        return f"mkdir {args.get('dir_name', '')}"
    elif func_name == "mv":
        return f"mv {args.get('source', '')} {args.get('destination', '')}"
    elif func_name == "cp":
        return f"cp {args.get('source', '')} {args.get('destination', '')}"
    elif func_name == "rm":
        return f"rm {args.get('file_name', '')}"
    elif func_name == "rmdir":
        return f"rmdir {args.get('dir_name', '')}"
    elif func_name == "touch":
        return f"touch {args.get('file_name', '')}"
    elif func_name == "cat":
        return f"cat {args.get('file_name', '')}"
    elif func_name == "echo":
        content = args.get("content", "")
        file_name = args.get("file_name")
        if file_name:
            return f'echo "{content}" > {file_name}'
        return f'echo "{content}"'
    elif func_name == "grep":
        pattern = args.get("pattern", "")
        file_name = args.get("file_name", "")
        return f'grep "{pattern}" {file_name}'
    elif func_name == "sort":
        return f"sort {args.get('file_name', '')}"
    elif func_name == "wc":
        mode = args.get("mode", "l")
        return f"wc -{mode} {args.get('file_name', '')}"
    elif func_name == "tail":
        lines = args.get("lines", 10)
        return f"tail -n {lines} {args.get('file_name', '')}"
    elif func_name == "diff":
        return f"diff {args.get('file_name1', '')} {args.get('file_name2', '')}"
    elif func_name == "find":
        path = args.get("path", ".")
        name = args.get("name", "")
        return f'find {path} -name "{name}"'
    elif func_name == "du":
        return "du -h" if args.get("human_readable") else "du"
    return func_name


def _format_arg_val(v):
    """Format a single argument value for the >>> notation."""
    if isinstance(v, str):
        return f'"{v}"'
    return repr(v)


# Commands that produce no terminal output on success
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

    # Errors always show
    if "error" in tool_response:
        return str(tool_response["error"])

    if func_name == "ls":
        items = tool_response.get("current_directory_content", [])
        if items:
            return _columnize([str(i) for i in items])
        return None
    elif func_name == "pwd":
        return tool_response.get("current_working_directory")
    elif func_name == "cat":
        return tool_response.get("file_content")
    elif func_name == "grep":
        lines = tool_response.get("matching_lines", [])
        return "\n".join(str(l) for l in lines) if lines else None
    elif func_name == "sort":
        return tool_response.get("sorted_content")
    elif func_name == "wc":
        count = tool_response.get("count")
        return str(count) if count is not None else None
    elif func_name == "tail":
        return tool_response.get("last_lines")
    elif func_name == "diff":
        return tool_response.get("diff_lines")
    elif func_name == "find":
        matches = tool_response.get("matches", [])
        return "\n".join(str(m) for m in matches) if matches else None
    elif func_name == "du":
        return tool_response.get("disk_usage")
    elif func_name == "echo":
        # echo with file is silent; echo without file shows terminal_output
        if not args.get("file_name"):
            return tool_response.get("terminal_output")
        return None
    elif func_name in _SILENT_CMDS:
        return None

    # Non-filesystem API: show the whole response
    if func_name not in GORILLA_FS_FUNCTIONS:
        # Show the response dict compactly
        return json.dumps(tool_response, indent=2)

    return None


def _parse_args(raw_args) -> dict:
    """Parse function call arguments that may be a JSON string or already a dict."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        try:
            return json.loads(raw_args)
        except (json.JSONDecodeError, TypeError):
            return {}
    return {}


def _process_step(step_entries: list[dict], state: TerminalState, use_shell: bool):
    """Process a single step. Returns (terminal_lines, assistant_text).

    terminal_lines: list of command/output strings (shell activity)
    assistant_text: string if the assistant gave a text response, else None
    """
    terminal_lines = []
    assistant_text = None

    # Separate entries by role
    assistant_entry = None
    tool_entries = []
    for entry in step_entries:
        role = entry.get("role")
        if role == "assistant":
            assistant_entry = entry
        elif role == "tool":
            tool_entries.append(entry)

    if assistant_entry is None:
        return terminal_lines, assistant_text

    content = assistant_entry.get("content")

    # Text response (no function call)
    if isinstance(content, str):
        assistant_text = content.strip()
        return terminal_lines, assistant_text

    # Function call(s) — content is a list of dicts
    if not isinstance(content, list):
        return terminal_lines, assistant_text

    for i, call_dict in enumerate(content):
        if not isinstance(call_dict, dict):
            continue

        for func_name, raw_args in call_dict.items():
            args = _parse_args(raw_args)

            # Get the matching tool response
            tool_response = None
            if i < len(tool_entries):
                tool_content = tool_entries[i].get("content")
                if tool_content is not None and tool_content != "None":
                    try:
                        tool_response = json.loads(tool_content) if isinstance(tool_content, str) else tool_content
                    except (json.JSONDecodeError, TypeError):
                        tool_response = None

            # Render command
            cmd = func_call_to_bash(func_name, args)
            if use_shell and func_name in GORILLA_FS_FUNCTIONS:
                terminal_lines.append(f"{state.get_prompt()}{cmd}")
            else:
                terminal_lines.append(f"{state.get_prompt()}{cmd}" if use_shell else cmd)

            # Render output
            output = format_tool_output(func_name, args, tool_response)
            if output:
                for out_line in output.split("\n"):
                    terminal_lines.append(out_line)

            # Update state
            if func_name == "cd":
                state.update_from_cd(args.get("folder", ""), tool_response)
            elif func_name == "pwd":
                state.update_from_pwd(tool_response)

    return terminal_lines, assistant_text


def inference_log_to_terminal(inference_log: list, entry_id: str = "") -> str:
    """Convert a BFCL multi-turn inference log into a terminal session transcript."""
    output_lines = []

    # Determine initial state from the first state_info entry
    initial_segments = ["workspace"]
    use_shell = True
    if inference_log and isinstance(inference_log[0], list):
        initial_segments = _extract_initial_cwd(inference_log[0])
        use_shell = _has_gorilla_fs(inference_log[0])

    state = TerminalState(initial_segments)
    first_turn = True

    for item in inference_log:
        if isinstance(item, list):
            continue

        if not isinstance(item, dict):
            continue

        # Extract user message
        begin_query = item.get("begin_of_turn_query", [])
        user_msg = ""
        for msg in begin_query:
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, list):
                    # OpenAI multi-modal format: [{"type": "text", "text": "..."}]
                    user_msg = " ".join(
                        part.get("text", "") for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                else:
                    user_msg = content
                break

        # Collect terminal lines and the final assistant text across all steps
        all_terminal_lines = []
        last_assistant_text = None

        step_idx = 0
        while True:
            step_key = f"step_{step_idx}"
            if step_key not in item:
                break
            terminal_lines, assistant_text = _process_step(
                item[step_key], state, use_shell
            )
            all_terminal_lines.extend(terminal_lines)
            if assistant_text is not None:
                last_assistant_text = assistant_text
            step_idx += 1

        # Render turn
        if not first_turn:
            output_lines.append("")
            output_lines.append("")

        # User section
        output_lines.append("User:")
        output_lines.append(user_msg)

        # Agent section
        output_lines.append("")
        output_lines.append("")
        output_lines.append("Agent:")

        if all_terminal_lines:
            output_lines.append("<terminal_session>")
            output_lines.extend(all_terminal_lines)
            output_lines.append("</terminal_session>")

        if last_assistant_text is not None:
            if all_terminal_lines:
                output_lines.append("")
            output_lines.append(last_assistant_text)

        first_turn = False

    return "\n".join(output_lines).rstrip() + "\n"


def result_file_to_dataset(result_file: str, entry_id: str | None = None):
    """Convert a BFCL result JSONL file into a HuggingFace Dataset with id and transcript columns."""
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

            transcript = inference_log_to_terminal(entry["inference_log"])
            ids.append(eid)
            transcripts.append(transcript)

    return Dataset.from_dict({"id": ids, "transcript": transcripts})


def main():
    parser = argparse.ArgumentParser(
        description="Convert BFCL multi-turn inference logs into terminal transcripts."
    )
    parser.add_argument("result_file", help="Path to a BFCL result JSONL file")
    parser.add_argument("--entry-id", default=None, help="Only process a specific entry ID")
    parser.add_argument("--to-dataset", default=None, metavar="PATH",
                        help="Save as a HuggingFace dataset to this directory")
    args = parser.parse_args()

    if args.to_dataset:
        ds = result_file_to_dataset(args.result_file, args.entry_id)
        ds.save_to_disk(args.to_dataset)
        print(f"Saved dataset with {len(ds)} rows to {args.to_dataset}")
        print(ds)
    else:
        with open(args.result_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                entry = json.loads(line)
                entry_id = entry.get("id", "")

                if args.entry_id and entry_id != args.entry_id:
                    continue

                if "inference_log" not in entry:
                    continue

                transcript = inference_log_to_terminal(entry["inference_log"])
                print(transcript)


if __name__ == "__main__":
    main()
