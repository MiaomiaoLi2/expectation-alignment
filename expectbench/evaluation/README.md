# ExpectBench Evaluation

This folder contains a simple evaluator for scoring model answers against ExpectBench expectations.

The evaluator assigns a 1-5 score to each expectation:

- `5`: fully satisfied
- `4`: mostly satisfied
- `3`: partially satisfied
- `2`: minimally satisfied
- `1`: not satisfied

## Setup

Install the OpenAI Python package:

```bash
pip install openai
```

Set your API key:

```bash
export OPENAI_API_KEY=<your_api_key>
```

For OpenAI-compatible endpoints, optionally set:

```bash
export OPENAI_BASE_URL=<your_base_url>
```

On Windows PowerShell, use:

```powershell
$env:OPENAI_API_KEY="your_api_key"
```

## Prediction Format

Prepare a JSON or JSONL prediction file. Each item should include `conversation_id` and `answer`:

```json
[
  {
    "conversation_id": "fe6e54f5b849e51d5bbd3c0841102c1a",
    "answer": "..."
  }
]
```

The evaluator matches predictions to the dataset by `conversation_id`.

## Run Evaluation

From the repository root:

```bash
python expectbench/evaluation/evaluate_expectbench.py \
  --dataset expectbench/data/expectbench_test.jsonl \
  --predictions model_answers.json \
  --output scores.jsonl \
  --model gpt-4o \
  --skip-missing
```

Arguments:

- `--dataset`: path to `expectbench_test.jsonl`.
- `--predictions`: model answer file.
- `--output`: output JSONL path.
- `--model`: evaluator model name.
- `--skip-missing`: skip predictions whose `conversation_id` is not in the dataset.

## Output Format

Each output line contains:

```json
{
  "conversation_id": "...",
  "query": "...",
  "answer": "...",
  "expectations": ["..."],
  "scores": [4, 3, 5],
  "mean_score": 4.0,
  "raw_evaluation": "{...}"
}
```

A summary file is also written to `scores.summary.json`.
