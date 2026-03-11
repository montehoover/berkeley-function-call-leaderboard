"""Compatibility entrypoint for BFCL transcript dataset build/push."""

from bfcl_eval.transcripts.pipeline.build_dataset import (
    CATEGORIES,
    HF_REPO,
    MODELS,
    RESULT_DIR,
    build_dataset_dict,
    main,
)


if __name__ == "__main__":
    main()
