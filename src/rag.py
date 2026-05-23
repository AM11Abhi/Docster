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


# Retriever — fetch more candidates for better reranking
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 6,        # return top 6 (up from 4)
        "fetch_k": 20, # consider more candidates
        "lambda_mult": 0.65  # slightly more diversity
    }
)


# Load Groq model
llm = ChatGroq(
    groq_api_key=os.getenv("GROQ_API_KEY"),
    model_name="llama-3.1-8b-instant"
)


# ── Intent detection ──────────────────────────────────────────────────────────

# Map action words to HTTP methods to prefer matching endpoints
INTENT_METHOD_MAP = {
    "create":   "POST",
    "add":      "POST",
    "make":     "POST",
    "new":      "POST",
    "submit":   "POST",
    "send":     "POST",
    "get":      "GET",
    "fetch":    "GET",
    "list":     "GET",
    "retrieve": "GET",
    "show":     "GET",
    "find":     "GET",
    "search":   "GET",
    "update":   "POST",
    "modify":   "POST",
    "change":   "POST",
    "edit":     "POST",
    "delete":   "DELETE",
    "remove":   "DELETE",
    "cancel":   "DELETE",
}

def detect_intent_method(text):
    """Return the HTTP method most likely intended by the question."""
    text = text.lower()
    for word, method in INTENT_METHOD_MAP.items():
        if word in text:
            return method
    return None


# ── Keyword extraction ────────────────────────────────────────────────────────

STOPWORDS = {
    "how", "do", "i", "a", "an", "the", "is", "in", "to", "of", "for",
    "and", "what", "can", "use", "with", "my", "me", "from", "on", "at",
    "this", "that", "it", "be", "are", "was", "were", "will", "would",
    "which", "when", "where", "who", "does", "should", "could", "using",
    "via", "please", "show", "tell", "explain", "about", "get", "set",
    "you", "we", "they", "have", "has", "had", "not", "by", "or",
}

def extract_keywords(text):
    text = text.lower()
    words = re.findall(r'\w+', text)
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


# ── Scoring ───────────────────────────────────────────────────────────────────

def score_document(doc, keywords, intent_method=None):
    """
    Score a retrieved document for relevance.

    Scoring breakdown:
      +5 per keyword found in the endpoint path
      +3 per keyword found in the summary
      +1 per keyword found in the body text
      +2 if the document's HTTP method matches the detected intent
    """
    score = 0

    endpoint = doc.metadata.get("endpoint", "").lower()
    summary  = doc.metadata.get("summary", "").lower()
    method   = doc.metadata.get("method", "")
    content  = doc.page_content.lower()

    for keyword in keywords:
        if keyword in endpoint:
            score += 5
        if keyword in summary:
            score += 3
        if keyword in content:
            score += 1

    # Boost if HTTP method matches the user's intent
    if intent_method and method == intent_method:
        score += 2

    return score


# ── Main QA function ──────────────────────────────────────────────────────────

def get_answer(question):

    # Retrieve docs via MMR
    docs = retriever.invoke(question)

    # Detect what HTTP method the user likely wants
    intent_method = detect_intent_method(question)

    # Extract keywords from the question
    keywords = extract_keywords(question)

    # Rerank by relevance score
    docs = sorted(
        docs,
        key=lambda doc: score_document(doc, keywords, intent_method),
        reverse=True
    )

    # Keep top 4 enriched docs (up from 2)
    docs = docs[:4]

    # Build context
    context = "\n\n---\n\n".join([doc.page_content for doc in docs])

    # Prompt
    prompt = f"""You are Docster, an expert API documentation assistant for the Stripe API.

Answer the developer's question using ONLY the provided documentation context below.

Guidelines:
- Be concise and developer-focused.
- Lead with the most relevant endpoint (METHOD /path).
- Mention required parameters and important optional ones when relevant.
- Describe the response briefly when useful.
- Use proper API terminology and markdown formatting.
- If the answer cannot be found in the context, say: "I could not find this in the Stripe documentation."

Documentation Context:
{context}

Developer Question:
{question}
"""

    # Generate answer
    response = llm.invoke(prompt)

    return {
        "answer": response.content,
        "sources": docs
    }


# ── Local testing ─────────────────────────────────────────────────────────────

if __name__ == "__main__":

    question = "How do I create a payment intent in Stripe?"

    result = get_answer(question)

    print("\n================ ANSWER ================\n")
    print(result["answer"])

    print("\n================ SOURCES ================\n")
    for i, doc in enumerate(result["sources"]):
        endpoint = doc.metadata.get("endpoint", "Unknown")
        method   = doc.metadata.get("method", "N/A")
        print(f"\nSOURCE {i+1}: {method} {endpoint}")
        print(doc.page_content[:600])