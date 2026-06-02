import argparse
import json
import os
import re
import statistics
from pathlib import Path


EVAL_PROMPT = """
You are a strict and detail-oriented evaluator.
Your role is to assess expectation alignment between a user's intent and an AI-generated response.
You must apply conservative judgment and evaluate based on explicit evidence only. Generous or assumption-based scoring is strictly prohibited.

You will be given:
1. A user query
2. An AI-generated answer
3. A list of user expectations extracted from the conversation

For EACH expectation, determine whether the answer satisfies the exact wording,
scope, and all required details of the expectation.

Important Evaluation Principles:
- Each expectation must be evaluated independently.
- An expectation is considered satisfied ONLY if the answer explicitly and directly addresses
  its requirement.
- Vague, generic, or loosely related content must NOT be considered sufficient.
- If an expectation contains multiple required elements, ALL elements must be satisfied. Missing any required element constitutes a failure to satisfy the expectation.
- Do NOT infer satisfaction based on intent, tone, or plausibility; rely only on explicit evidence
  in the answer.

Scoring rules:
Scoring Framework (Expectation-Level):
5 - Fully satisfied
All required elements of the expectation are explicitly and clearly fulfilled
The response directly addresses the expectation's core requirement
No critical details are missing
Evidence is specific and unambiguous

4 - Mostly satisfied
All required elements are present
Minor weaknesses exist (e.g., limited detail, slight lack of clarity)
No required element is missing
Use this score only when all elements are covered

3 - Partially satisfied
Only some required elements are fulfilled
One or more key components of the expectation are missing
The response addresses the expectation incompletely

2 - Minimally satisfied
Mentions related concepts or keywords
Fails to fulfill the expectation's core requirement
Coverage is superficial, indirect, or non-functional

1 - Not satisfied at all
The expectation is not addressed
No relevant or usable information is provided

## Output Format
Strictly output JSON only. Do not include any extra text.
{
  "per_expectation": [
    {
      "expectation": "<expectation text>",
      "score": <integer from 1 to 5>
    }
  ]
}
""".strip()


def load_json_or_jsonl(path):
    path = Path(path)
    if path.suffix == ".jsonl":
        with path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else [data]


def expectation_texts(expectations):
    texts = []
    for exp in expectations:
        if isinstance(exp, str):
            texts.append(exp)
        else:
            texts.append(exp["text"])
    return texts


def evaluate_answer(client, model, query, answer, expectations):
    user_input = f"""
QUERY:
{query}

ANSWER:
{answer}

EXPECTATIONS:
{json.dumps(expectations, ensure_ascii=False, indent=2)}
"""

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": EVAL_PROMPT},
            {"role": "user", "content": user_input},
        ],
    )

    return completion.choices[0].message.content.strip()


def parse_evaluation(evaluation):
    if isinstance(evaluation, dict):
        return evaluation["per_expectation"]

    text = evaluation.strip()
    text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text).strip()

    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError("no JSON object found in evaluation")

    data = json.loads(match.group(0))
    return data["per_expectation"]


def get_scores_from_eval(evaluation):
    per_exp = parse_evaluation(evaluation)
    return [int(exp["score"]) for exp in per_exp if "score" in exp]


def merge_dataset_and_predictions(dataset, predictions, skip_missing=False):
    dataset_by_id = {item["conversation_id"]: item for item in dataset}
    merged = []
    missing = []

    for pred in predictions:
        conversation_id = pred.get("conversation_id")
        if conversation_id not in dataset_by_id:
            missing.append(conversation_id)
            if skip_missing:
                continue
            raise ValueError(f"conversation_id not found in dataset: {conversation_id}")

        item = dict(dataset_by_id[conversation_id])
        item["answer"] = pred.get("answer") or pred.get("response") or pred.get("prediction")
        if item["answer"] is None:
            raise ValueError(f"missing answer for conversation_id: {conversation_id}")
        merged.append(item)

    if missing and skip_missing:
        print(f"[warn] skipped {len(missing)} predictions not found in dataset: {missing[:5]}")

    return merged


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--error-output", default=None)
    parser.add_argument("--model", default="gpt-4o")
    parser.add_argument("--skip-missing", action="store_true")
    args = parser.parse_args()

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY")

    client_kwargs = {"api_key": api_key}
    if os.environ.get("OPENAI_BASE_URL"):
        client_kwargs["base_url"] = os.environ["OPENAI_BASE_URL"]

    from openai import OpenAI

    client = OpenAI(**client_kwargs)

    dataset = load_json_or_jsonl(args.dataset)
    predictions = load_json_or_jsonl(args.predictions)
    records = merge_dataset_and_predictions(dataset, predictions, args.skip_missing)

    output_path = Path(args.output)
    error_path = Path(args.error_output or output_path.with_suffix(".errors.jsonl"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()
    if error_path.exists():
        error_path.unlink()

    all_scores = []
    ok_count = 0
    error_count = 0

    with output_path.open("w", encoding="utf-8") as out_f, error_path.open("w", encoding="utf-8") as err_f:
        for idx, item in enumerate(records):
            try:
                expectations = expectation_texts(item["expectations"])
                evaluation = evaluate_answer(
                    client,
                    args.model,
                    item["query"],
                    item["answer"],
                    expectations,
                )
                scores = get_scores_from_eval(evaluation)
                all_scores.extend(scores)

                result = {
                    "conversation_id": item["conversation_id"],
                    "query": item["query"],
                    "answer": item["answer"],
                    "expectations": expectations,
                    "scores": scores,
                    "mean_score": statistics.mean(scores) if scores else None,
                    "raw_evaluation": evaluation,
                }
                out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
                ok_count += 1
                print(f"[ok] {idx} {item['conversation_id']}")
            except Exception as e:
                error = {
                    "conversation_id": item.get("conversation_id"),
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                }
                err_f.write(json.dumps(error, ensure_ascii=False) + "\n")
                error_count += 1
                print(f"[error] {idx} {item.get('conversation_id')}: {e}")

    summary = {
        "evaluated_records": ok_count,
        "failed_records": error_count,
        "total_expectation_scores": len(all_scores),
        "mean_score": statistics.mean(all_scores) if all_scores else None,
    }
    with output_path.with_suffix(".summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
