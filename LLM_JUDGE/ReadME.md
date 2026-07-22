# LLM-as-Judge Evaluation Pipeline

## Overview

This project implements an LLM-as-Judge evaluation pipeline that automatically evaluates AI-generated responses using a structured scoring rubric.

Instead of manually reviewing every answer, the pipeline asks a judge LLM to score responses based on predefined evaluation criteria such as correctness, completeness, faithfulness, and instruction following.

The project also includes an A/B comparison module to compare two different responses and detect position bias by evaluating both answer orders.

---

## Features

- JSON-based test suite
- Structured judging prompt
- Automated scoring using Groq LLM
- JSON verdict parsing
- Malformed JSON handling
- Detailed evaluation report generation
- Judge prompt logging
- A/B response comparison
- Position bias detection
- Flip rate calculation
- Winner declaration

---

## Tech Stack

- Python
- LangChain
- Groq API
- Pandas

---

## Project Structure

```
LLM_Judge_Pipeline
│
├── judge.py
├── ab_compare.py
├── test_suite.json
├── report.csv
├── comparison_report.csv
├── judge_logs.json
├── requirements.txt
└── .env
```

---

## Installation

Clone the repository and install the dependencies.

```bash
git clone <repository-url>

cd LLM_Judge_Pipeline

pip install -r requirements.txt
```

---

## Environment Variables

Create a `.env` file.

```
GROQ_API_KEY=your_api_key
```

---

## Running the Judge Pipeline

Run the pointwise evaluation:

```bash
python judge.py
```

Generated files:

- report.csv
- judge_logs.json

---

## Running A/B Comparison

Run:

```bash
python ab_compare.py
```

Output:

- comparison_report.csv

The pipeline compares two different responses for the same question, declares a winner, and calculates the flip rate to check whether changing the answer order affects the judge's decision.

---

## Evaluation Criteria

Each response is evaluated on:

- Correctness
- Completeness
- Faithfulness
- Instruction Following
- Tone & Safety

Each criterion is scored individually, along with an overall score and a short explanation.

---

## Position Bias Check

To reduce order bias, the pipeline evaluates:

- Answer A → Answer B
- Answer B → Answer A

The flip rate is then calculated to determine whether the judge changes its decision when the order is reversed.

---

## Future Improvements

- Multiple judge models
- Human agreement validation
- Cohen's Kappa score
- Interactive dashboard
- RAGAS integration
- Prompt version tracking
