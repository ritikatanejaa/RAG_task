import os
import json
import time
import pandas as pd

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains import create_retrieval_chain

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="openai/gpt-oss-20b"
)

prompt = ChatPromptTemplate.from_template(
"""
You are an AI assistant.

Answer ONLY using the provided context.

Rules:

1. Never make up answers.
2. If the answer isn't present in the context, reply:
"I couldn't find this information in the provided documents."
3. Keep answers concise.
4. Mention the document source whenever possible.

<context>

{context}

</context>

Question:

{input}
"""
)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k":5}
)
document_chain = create_stuff_documents_chain(
    llm,
    prompt
)

retrieval_chain = create_retrieval_chain(
    retriever,
    document_chain
)

#loading ques now
with open("test_ques.json","r") as f:

    questions = json.load(f)

results = []

for item in questions:

    question = item["question"]

    start = time.perf_counter()

    response = retrieval_chain.invoke(
        {"input": question}
    )

    latency = time.perf_counter() - start

    retrieved_chunks = len(response["context"])

    answer = response["answer"]

    results.append({
    "Question": question,
    "Expected Answer": item.get("expected_answer", ""),
    "Generated Answer": answer,
    "Contexts": [doc.page_content for doc in response["context"]],
    "Latency(sec)": round(latency, 3),
    "Retrieved Chunks": retrieved_chunks
})

    print(f"Completed: {question}")

    df = pd.DataFrame(results)

df.to_csv(
    "evaluation_results.csv",
    index=False
)

print("\nEvaluation Complete!")
print(df)