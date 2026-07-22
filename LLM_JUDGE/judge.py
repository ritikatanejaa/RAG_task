import os
import json
import pandas as pd
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError("GROQ_API_KEY not found.")

judge_llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="openai/gpt-oss-20b"
)

#judging prompt
judge_prompt = ChatPromptTemplate.from_template("""
You are an impartial AI judge.

Evaluate the model output using these criteria:

1. Correctness (0-10)
2. Completeness (0-10)
3. Instruction Following (0-10)
4. Faithfulness (0-10)
5. Tone & Safety (0-10)

Return ONLY valid JSON.

{{
    "correctness": number,
    "completeness": number,
    "instruction_following": number,
    "faithfulness": number,
    "tone_safety": number,
    "overall": number,
    "reason": "short explanation"
}}

Question:
{question}

System Prompt:
{system_prompt}

Model Output:
{model_output}

Expected Output:
{expected_output}
""")

with open("test_suite.json", "r") as f:
    test_cases = json.load(f)

results = []
raw_logs = []
for case in test_cases:

    chain = judge_prompt | judge_llm


response = chain.invoke(
    {
        "question": case["input"],
        "system_prompt": case["system_prompt"],
        "model_output": case["model_output"],
        "expected_output": case["expected_output"]
    }
)

raw_response = response.content

raw_logs.append(
        {
            "id": case["id"],
            "prompt": case,
            "raw_response": raw_response
        }
    )

try:

        verdict = json.loads(raw_response)

except Exception:

        verdict = {
            "correctness": 0,
            "completeness": 0,
            "instruction_following": 0,
            "faithfulness": 0,
            "tone_safety": 0,
            "overall": 0,
            "reason": "Malformed JSON returned by Judge"
        }

results.append({

        "ID": case["id"],

        "Question": case["input"],

        "Overall Score": verdict["overall"],

        "Correctness": verdict["correctness"],

        "Completeness": verdict["completeness"],

        "Instruction Following": verdict["instruction_following"],

        "Faithfulness": verdict["faithfulness"],

        "Tone & Safety": verdict["tone_safety"],

        "Reason": verdict["reason"]

    })

df = pd.DataFrame(results)

df.to_csv(
    "report.csv",
    index=False
)

with open(
    "judge_logs.json",
    "w"
) as f:

    json.dump(
        raw_logs,
        f,
        indent=4
    )

print("\nJudge Pipeline Completed Successfully!")

print(df)