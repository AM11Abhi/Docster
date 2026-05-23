import json

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# Load OpenAPI JSON
with open("data/stripe_openapi.json", "r", encoding="utf-8") as f:
    spec = json.load(f)


# Extract API paths
paths = spec.get("paths", {})

print(f"Loaded {len(paths)} API paths")


# Text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)


# Store all chunked documents
chunked_documents = []


# Process endpoints
for endpoint, methods in paths.items():

    for method, details in methods.items():

        summary = details.get("summary", "")
        description = details.get("description", "")

        # Build readable API documentation text
        text = f"""
Endpoint: {method.upper()} {endpoint}

Summary:
{summary}

Description:
{description}
"""

        # Create chunks with metadata
        chunks = text_splitter.create_documents(
            [text],
            metadatas=[
                {
                    "endpoint": endpoint,
                    "method": method.upper(),
                    "summary": summary
                }
            ]
        )

        # Add chunks to final list
        chunked_documents.extend(chunks)


print(f"Created {len(chunked_documents)} chunks")


# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# Create FAISS vector database
vectorstore = FAISS.from_documents(
    chunked_documents,
    embeddings
)


# Save vector database
vectorstore.save_local("vectorstore/stripe_index")


print("FAISS index saved successfully!")