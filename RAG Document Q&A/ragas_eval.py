import pandas as pd
from datasets import Dataset

df = pd.read_csv("evaluation_results.csv")

dataset = Dataset.from_dict({
    "question": df["Question"].tolist(),
    "answer": df["Generated Answer"].tolist(),
    "ground_truth": df["Expected Answer"].tolist(),
})

print(dataset)