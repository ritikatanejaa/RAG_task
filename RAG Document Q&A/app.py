import os
import time
import streamlit as st
import tiktoken

from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.prompts import ChatPromptTemplate

from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain
)

from langchain_classic.chains import (
    create_retrieval_chain
)

# --------------------------------------------------
# Load Environment Variables
# --------------------------------------------------

load_dotenv()

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.error("GROQ_API_KEY not found in .env")
    st.stop()

# --------------------------------------------------
# Streamlit Page Config
# --------------------------------------------------

st.set_page_config(
    page_title="Cost-Efficient RAG",
    layout="wide"
)

st.title("📄 Cost-Efficient RAG Document Q&A")

st.write(
    "Ask questions from your PDF documents using Retrieval-Augmented Generation."
)

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

st.sidebar.header("Search Settings")

selected_file = st.sidebar.text_input(
    "Filter by PDF filename (Optional)"
)

# --------------------------------------------------
# LLM
# --------------------------------------------------

llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="openai/gpt-oss-20b"
)

# --------------------------------------------------
# Prompt
# --------------------------------------------------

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
# Token Counter

def count_tokens(text):

    encoding = tiktoken.get_encoding("cl100k_base")

    return len(
        encoding.encode(text)
    )
# Create Vector Database
def create_vector_database():

    if "vectors" in st.session_state:
        return

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Load existing Chroma database

    if os.path.exists("chroma_db") and os.listdir("chroma_db"):

        st.info("Loading Existing Vector Database...")

        vectorstore = Chroma(
            persist_directory="chroma_db",
            embedding_function=embeddings
        )

        st.session_state.embeddings = embeddings
        st.session_state.vectors = vectorstore

        return

    # Create New Database

    st.info("Creating Vector Database...")

    loader = PyPDFDirectoryLoader(
        "research_papers"
    )

    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    final_documents = splitter.split_documents(docs)

    # Add Metadata

    for idx, doc in enumerate(final_documents):

        doc.metadata["chunk_id"] = idx

        doc.metadata["filename"] = os.path.basename(
            doc.metadata["source"]
        )

    st.info(
        f"Total Chunks Created : {len(final_documents)}"
    )

    vectorstore = Chroma.from_documents(
        documents=final_documents,
        embedding=embeddings,
        persist_directory="chroma_db"
    )

    st.session_state.embeddings = embeddings
    st.session_state.vectors = vectorstore

# Button
if st.button("Create Vector Database"):

    create_vector_database()

    st.success("Vector Database Ready")

query = st.text_input("Enter your Question")

# Query Processing
if query:

    if "vectors" not in st.session_state:
        st.warning("Please create the Vector Database first.")
        st.stop()

    # Metadata Filter
    search_kwargs = {"k": 5}

    if selected_file.strip():
        search_kwargs["filter"] = {
            "filename": selected_file.strip()
        }

    retriever = st.session_state.vectors.as_retriever(
        search_kwargs=search_kwargs
    )

    document_chain = create_stuff_documents_chain(
        llm,
        prompt
    )

    retrieval_chain = create_retrieval_chain(
        retriever,
        document_chain
    )

    # Measure Latency
    start = time.perf_counter()

    response = retrieval_chain.invoke(
        {"input": query}
    )

    latency = time.perf_counter() - start

    # Token Count
    input_tokens = count_tokens(query)
    output_tokens = count_tokens(response["answer"])

    # Answerrr
    st.subheader("Generated Answer")

    st.success(response["answer"])

    
    # Metrics
    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Latency",
            f"{latency:.3f} sec"
        )

    with col2:
        st.metric(
            "Retrieved Chunks",
            len(response["context"])
        )

    col3, col4 = st.columns(2)

    with col3:
        st.metric(
            "Input Tokens",
            input_tokens
        )

    with col4:
        st.metric(
            "Output Tokens",
            output_tokens
        )
    # Retrieved Context
    with st.expander("Retrieved Context & Citations"):

        for i, doc in enumerate(
            response["context"],
            start=1
        ):

            st.markdown(f"## Chunk {i}")

            st.markdown(
                f"**📄 File:** "
                f"{os.path.basename(doc.metadata.get('source','Unknown'))}"
            )

            st.markdown(
                f"**📃 Page:** "
                f"{doc.metadata.get('page','N/A')}"
            )

            st.markdown(
                f"**🔖 Chunk ID:** "
                f"{doc.metadata.get('chunk_id','N/A')}"
            )

            st.write(doc.page_content)

            st.divider()

    # Query Log

    st.write("### Query Log")

    st.json(
        {
            "Question": query,
            "Latency (sec)": round(latency, 3),
            "Retrieved Chunks": len(response["context"]),
            "Input Tokens": input_tokens,
            "Output Tokens": output_tokens
        }
    )