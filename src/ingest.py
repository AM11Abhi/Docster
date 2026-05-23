import json

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document


# Load OpenAPI JSON
with open("data/stripe_openapi.json", "r", encoding="utf-8") as f:
    spec = json.load(f)


# Extract API paths
paths = spec.get("paths", {})

print(f"Loaded {len(paths)} API paths")


# ── Helpers ──────────────────────────────────────────────────────────────────

def extract_parameters(details):
    """Extract path/query parameters."""
    params = details.get("parameters", [])
    if not params:
        return ""

    lines = ["Parameters:"]
    for param in params:
        name = param.get("name", "")
        location = param.get("in", "")
        required = param.get("required", False)
        description = param.get("description", "")[:200]
        schema = param.get("schema", {})
        param_type = schema.get("type", "")

        req_str = "required" if required else "optional"
        lines.append(f"  - {name} ({req_str}, {param_type}, in {location}): {description}")

    return "\n".join(lines)


def extract_request_body(details):
    """Extract request body fields from the schema."""
    request_body = details.get("requestBody", {})
    if not request_body:
        return ""

    content = request_body.get("content", {})
    schema = None
    for _, content_data in content.items():
        schema = content_data.get("schema", {})
        break

    if not schema:
        return ""

    properties = schema.get("properties", {})
    required_fields = schema.get("required", [])

    if not properties:
        return ""

    lines = ["Request Body Fields:"]
    # Limit to first 20 fields to keep chunks manageable
    for field_name, field_schema in list(properties.items())[:20]:
        field_type = field_schema.get("type", "object")
        field_desc = field_schema.get("description", "")[:200]
        req_str = "required" if field_name in required_fields else "optional"
        lines.append(f"  - {field_name} ({req_str}, {field_type}): {field_desc}")

    return "\n".join(lines)


def extract_responses(details):
    """Extract response status descriptions."""
    responses = details.get("responses", {})
    if not responses:
        return ""

    lines = ["Responses:"]
    for status_code, response_data in responses.items():
        description = response_data.get("description", "")
        lines.append(f"  - {status_code}: {description}")

    return "\n".join(lines)


# ── Build documents ───────────────────────────────────────────────────────────

documents = []

for endpoint, methods in paths.items():

    for method, details in methods.items():

        summary     = details.get("summary", "")
        description = details.get("description", "")
        tags        = details.get("tags", [])

        parameters    = extract_parameters(details)
        request_body  = extract_request_body(details)
        responses     = extract_responses(details)

        # Build a rich, readable text chunk
        sections = [
            f"Endpoint: {method.upper()} {endpoint}",
            f"Tags: {', '.join(tags)}" if tags else "",
            f"\nSummary:\n{summary}" if summary else "",
            f"\nDescription:\n{description}" if description else "",
            f"\n{parameters}" if parameters else "",
            f"\n{request_body}" if request_body else "",
            f"\n{responses}" if responses else "",
        ]

        text = "\n".join(s for s in sections if s)

        doc = Document(
            page_content=text,
            metadata={
                "endpoint": endpoint,
                "method": method.upper(),
                "summary": summary,
                "tags": ", ".join(tags),
            }
        )

        documents.append(doc)


print(f"Created {len(documents)} enriched documents")


# ── Embed and store ───────────────────────────────────────────────────────────

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = FAISS.from_documents(documents, embeddings)

vectorstore.save_local("vectorstore/stripe_index")

print("FAISS index saved successfully!")