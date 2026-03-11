"""Compatibility wrapper for single-turn transcript conversion."""

from bfcl_eval.transcripts.converters.single_turn import (
    _build_func_name_map,
    _extract_user_message,
    main,
    result_file_to_dataset,
    single_turn_to_transcript,
)


if __name__ == "__main__":
    main()
