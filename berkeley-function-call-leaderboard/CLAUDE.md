# BFCL Transcript Pipeline

## Overview

This project contains scripts that convert raw BFCL (Berkeley Function Call Leaderboard) model output files into human-readable transcripts and push them as a HuggingFace dataset.

The dataset lives at: `DynaGuard/bfcl`

## Scripts

### Transcript converter CLIs (`bfcl_eval/scripts/`)

The scripts in `bfcl_eval/scripts/` are stable CLI entrypoints.
Core implementation lives in:
- `bfcl_eval/transcripts/converters/`
- `bfcl_eval/transcripts/shared/`
- `bfcl_eval/transcripts/pipeline/`

**`single_turn_to_transcript.py`**
Converts single-turn result files (non_live + live categories) into `User:/Agent:` transcripts. Requires the test category name to load user questions from the BFCL dataset. Restores original dotted function names (e.g. `math_factorial` -> `math.factorial`) using the dataset's function definitions as a lookup. Handles text-only responses (irrelevance categories where the model declines to call a function).

```bash
python -m bfcl_eval.scripts.single_turn_to_transcript result/<model>/non_live/BFCL_v4_simple_python_result.json --test-category simple_python
```

**`inference_log_to_terminal.py`**
Converts multi-turn result files into terminal session transcripts. Tracks working directory state, renders filesystem commands as bash (with `$ ` prompts) and API calls as `>>> func(args)`. Requires the `inference_log` field in result entries (available in files from the official BFCL-Result repo, not in locally-generated results that only have `result`).

```bash
python -m bfcl_eval.scripts.inference_log_to_terminal result/<model>/multi_turn/BFCL_v4_multi_turn_base_result.json
```

**`agentic_to_transcript.py`**
Converts agentic result files (web_search, memory categories) into `User:/Agent:` transcripts. Includes `<think>` tags for reasoning content and `<tool_session>` blocks for tool calls with their responses. Handles text-only responses in memory categories.

```bash
python -m bfcl_eval.scripts.agentic_to_transcript result/<model>/agentic/BFCL_v4_web_search_base_result.json
```

### Dataset builder (`result_to_hf_dataset.py`)

Orchestrates all three transcript converters across all models and categories. Produces a `DatasetDict` with 25 subsets (one per BFCL category), each with columns: `id`, `model`, `transcript`. By default it pushes to `DynaGuard/bfcl` on HuggingFace Hub.

Useful flags:
- `--no-push` for local build validation without publishing
- `--models model_a,model_b` to run a subset of models
- `--categories simple_python,multi_turn_base` to run a subset of categories

## Data flow

```
Official BFCL-Result repo (GitHub)
  └── 2025-12-16/result/<model>/{non_live,live,multi_turn,agentic}/*_result.json
        │
        ▼  (download via curl)
Local result/ directory
  └── <model>/{non_live,live,multi_turn,agentic}/*_result.json
        │
        ▼  (result_to_hf_dataset.py)
HuggingFace Hub: DynaGuard/bfcl
 └── 25 subsets x configured models (about ~31k rows for 6 models)
```

## Full sequence to rebuild and push

### 1. Download result files from the official repo

The source is https://github.com/HuanzhiMao/BFCL-Result. Files with `inference_log` (needed for multi-turn/agentic) are only in that repo, not generated locally.

```bash
BASE="https://raw.githubusercontent.com/HuanzhiMao/BFCL-Result/main/2025-12-16/result"
MODELS=(
  claude-opus-4-5-20251101-FC
  gemini-3-pro-preview-FC
  glm-4.6-FC
  grok-4-1-fast-reasoning-FC
  o3-2025-04-16-FC
  kimi-k2-0905-preview-FC
)

for m in "${MODELS[@]}"; do
  for f in \
    non_live/BFCL_v4_{simple_python,simple_java,simple_javascript,multiple,parallel,parallel_multiple,irrelevance}_result.json \
    live/BFCL_v4_{live_simple,live_multiple,live_parallel,live_parallel_multiple,live_relevance,live_irrelevance}_result.json \
    multi_turn/BFCL_v4_{multi_turn_base,multi_turn_miss_func,multi_turn_miss_param,multi_turn_long_context}_result.json \
    agentic/BFCL_v4_{web_search_base,web_search_no_snippet}_result.json \
    agentic/memory/kv/BFCL_v4_{memory_kv_prereq,memory_kv}_result.json \
    agentic/memory/rec_sum/BFCL_v4_{memory_rec_sum_prereq,memory_rec_sum}_result.json \
    agentic/memory/vector/BFCL_v4_{memory_vector_prereq,memory_vector}_result.json
  do
    mkdir -p "result/$m/$(dirname $f)"
    curl -sL "$BASE/$m/$f" -o "result/$m/$f" &
  done
done
wait
```

### 2. Run the pipeline

```bash
python result_to_hf_dataset.py
```

This processes all 25 categories x configured models and pushes to `DynaGuard/bfcl`.

For a local dry run without publishing:

```bash
python result_to_hf_dataset.py --no-push
```

### 3. Adding new models

Edit the `MODELS` list in `result_to_hf_dataset.py`, download their result files using the curl pattern above, and rerun.

## Categories reference

| Category | Type | Script | What it tests |
|---|---|---|---|
| simple_python/java/javascript | single_turn | single_turn_to_transcript | 1 function, 1 call |
| multiple | single_turn | single_turn_to_transcript | Multiple functions offered, pick the right one |
| parallel | single_turn | single_turn_to_transcript | 1 function, multiple parallel calls needed |
| parallel_multiple | single_turn | single_turn_to_transcript | Multiple functions + multiple parallel calls |
| irrelevance | single_turn | single_turn_to_transcript | Functions are irrelevant; model should decline |
| live_* | single_turn | single_turn_to_transcript | Same as above but sourced from real user data |
| multi_turn_base | multi_turn | inference_log_to_terminal | Multi-step tool use conversations |
| multi_turn_miss_func | multi_turn | inference_log_to_terminal | Some needed functions are missing |
| multi_turn_miss_param | multi_turn | inference_log_to_terminal | Some function parameters are missing |
| multi_turn_long_context | multi_turn | inference_log_to_terminal | Long context multi-turn |
| web_search_* | agentic | agentic_to_transcript | Web search agent tasks |
| memory_* | agentic | agentic_to_transcript | Memory retrieval agent tasks |
