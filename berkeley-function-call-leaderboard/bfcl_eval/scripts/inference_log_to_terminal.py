"""Compatibility wrapper for multi-turn terminal transcript conversion."""

from bfcl_eval.transcripts.converters.multi_turn import (
    GORILLA_FS_FUNCTIONS,
    TerminalState,
    format_tool_output,
    func_call_to_bash,
    inference_log_to_terminal,
    main,
    result_file_to_dataset,
)


if __name__ == "__main__":
    main()
