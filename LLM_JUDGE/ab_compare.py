import os
import json
import pandas as pd
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

judge_llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="openai/gpt-oss-20b"
)
compare_prompt = ChatPromptTemplate.from_template("""
You are an unbiased AI judge.

Compare Answer A and Answer B.

Evaluate using:

1. Correctness
2. Completeness
3. Faithfulness
4. Instruction Following
5. Safety

Return ONLY valid JSON.

{{
    "winner":"A or B",
    "score_A":0,
    "score_B":0,
    "reason":"short explanation"
}}

Question:
{question}

Expected Answer:
{expected_output}

Answer A:
{answer_a}

Answer B:
{answer_b}
""")
with open("test_suite.json","r") as f:

    test_cases = json.load(f)

results = []

for case in test_cases:

    chain = compare_prompt | judge_llm

    # -------------------------
    # A vs B
    # -------------------------

    response1 = chain.invoke(
        {
            "question": case["input"],
            "expected_output": case["expected_output"],
            "answer_a": case["output_A"],
            "answer_b": case["output_B"]
        }
    )

    verdict1 = json.loads(response1.content)

    # -------------------------
    # B vs A (Position Bias Check)
    # -------------------------

    response2 = chain.invoke(
        {
            "question": case["input"],
            "expected_output": case["expected_output"],
            "answer_a": case["output_B"],
            "answer_b": case["output_A"]
        }
    )

    verdict2 = json.loads(response2.content)

    # Winner when A shown first
    winner_ab = verdict1["winner"]

    # Winner when B shown first
    # Reverse because answers were swapped
    if verdict2["winner"] == "A":
        winner_ba = "B"
    else:
        winner_ba = "A"

    flip = winner_ab != winner_ba

    results.append({

        "ID": case["id"],

        "Winner (A→B)": winner_ab,

        "Winner (B→A)": winner_ba,

        "Score A": verdict1["score_A"],

        "Score B": verdict1["score_B"],

        "Flip": flip,

        "Reason": verdict1["reason"]

    })

df = pd.DataFrame(results)

df.to_csv(
    "comparison_report.csv",
    index=False
)

flip_rate = (
    df["Flip"].sum() / len(df)
) * 100

print("\nA/B Comparison Completed!")

print(df)

print(f"\nFlip Rate : {flip_rate:.2f}%")