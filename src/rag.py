import os
import re

from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_groq import ChatGroq


# Load environment variables
load_dotenv()


# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Load FAISS vector database
vectorstore = FAISS.load_local(
    "vectorstore/stripe_index",
    embeddings,
    allow_dangerous_deserialization=True
)


# Retriever
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 12,
        "lambda_mult": 0.7
    }
)


# Load Groq model
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant"
)


# Clean question into keywords
def extract_keywords(text):

    text = text.lower()

    words = re.findall(r'\w+', text)

    stopwords = {
        "how", "do", "i", "a", "the",
        "is", "in", "to", "of", "for",
        "and", "what"
    }

    keywords = [
        word for word in words
        if word not in stopwords
    ]

    return keywords


# Score documents
def score_document(doc, keywords):

    score = 0

    endpoint = doc.metadata.get("endpoint", "").lower()
    summary = doc.metadata.get("summary", "").lower()

    combined = endpoint + " " + summary

    for keyword in keywords:

        if keyword in combined:
            score += 3

        elif keyword in doc.page_content.lower():
            score += 1

    return score


# Main QA function
def get_answer(question):

    # Retrieve docs
    docs = retriever.invoke(question)

    # Extract keywords
    keywords = extract_keywords(question)

    # Rerank docs
    docs = sorted(
        docs,
        key=lambda doc: score_document(doc, keywords),
        reverse=True
    )

    # Keep top 2 only
    docs = docs[:2]

    # Build context
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    # Prompt
    prompt = f"""
You are Docster, an API documentation assistant.

Answer the user's question ONLY using the provided context.

Rules:
- Prioritize the most relevant endpoint.
- Avoid unrelated endpoints.
- Be concise and developer-focused.
- Use proper API terminology.
- If answer is unavailable, say:
  "I could not find this in the documentation."

Context:
{context}

Question:
{question}
"""

    # Generate answer
    response = llm.invoke(prompt)

    return {
        "answer": response.content,
        "sources": docs
    }


# Local testing
if __name__ == "__main__":

    question = "How do I create a payment intent in Stripe?"

    result = get_answer(question)

    print("\n================ ANSWER ================\n")

    print(result["answer"])

    print("\n================ SOURCES ================\n")

    for i, doc in enumerate(result["sources"]):

        endpoint = doc.metadata.get("endpoint", "Unknown")
        method = doc.metadata.get("method", "N/A")

        print(f"\nSOURCE {i+1}")
        print(f"{method} {endpoint}\n")

        print(doc.page_content[:500])