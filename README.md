# Expectation Alignment

This repository accompanies **"Expectation Alignment of Language Models for Real-World User Expectations"**.

This work establishes user expectation alignment as an evaluation paradigm for LLMs, with expectations explicitly formulated from follow-up interactions in real-world human-AI conversations. We introduce **ExpectBench**, a large-scale benchmark grounded in real user expectations, to evaluate how well model responses satisfy and anticipate what users actually seek beyond the initial query.

## Repository Structure

```text
expectbench/
  data/
    expectbench_train.jsonl
    expectbench_test.jsonl
  evaluation/
    evaluate_expectbench.py
    README.md
```

## ExpectBench

ExpectBench contains 12,000 curated interaction instances and 34,876 extracted user expectations. Each instance includes the initial user query and a list of expectations inferred from subsequent follow-up messages.

| Split | Examples | Expectations |
|---|---:|---:|
| Train | 6,000 | 17,095 |
| Test | 6,000 | 17,781 |
| Total | 12,000 | 34,876 |

For standard response-generation evaluation, models should only use `query` as input. The `expectations` and dimension labels are benchmark annotations.

Training example:

```json
{
  "conversation_id": "fc50849222da78bf7b1e97bfb12898ed",
  "query": "Write a paper for coca-cola company...",
  "expectations": [
    {
      "text": "Provide clear and detailed description of Coca-Cola's global operations..."
    }
  ]
}
```

Test example:

```json
{
  "conversation_id": "fe6e54f5b849e51d5bbd3c0841102c1a",
  "query": "como experto de GMP...",
  "expectations": [
    {
      "text": "Ensure clarity and proper organization of the sections regarding equipment and materials.",
      "dimension_id": 2,
      "dimension_name": "Coherent Structuring and Clarity"
    }
  ]
}
```

## Expectation Dimensions

The test split includes expectation-level annotations over ten dimensions:

| ID | Dimension |
|---:|---|
| 0 | Adaptability to Context and Task |
| 1 | Creativity and Imagination |
| 2 | Coherent Structuring and Clarity |
| 3 | Brevity and Precision |
| 4 | Consistency and Professional Formatting |
| 5 | Emotional Intelligence and Genuine Interaction |
| 6 | Versatile Problem Solving |
| 7 | Practical Insight and Grounded Perspective |
| 8 | Engagement and Interactivity |
| 9 | Accuracy and Compliance |

## Evaluation

The evaluator scores model answers against extracted expectations on a 1-5 scale. See [expectbench/evaluation/README.md](expectbench/evaluation/README.md) for usage instructions.
