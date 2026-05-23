import requests


# Fetch all available documentation tools from DevDocs
def get_available_docs():
    url = "https://devdocs.io/docs.json"

    response = requests.get(url)

    if response.status_code == 200:
        return response.json()
    else:
        print("Failed to fetch docs list")
        return []


# Find the matching tool
def find_tool(tool_name):
    docs = get_available_docs()

    for doc in docs:
        slug = doc.get("slug", "").lower()

        if slug == tool_name.lower():
            return slug

    return None


# Fetch documentation pages
def fetch_docs(tool_name):
    tool_slug = find_tool(tool_name)

    if not tool_slug:
        print(f"Tool '{tool_name}' not found")
        return []

    print(f"Found tool: {tool_slug}")

    # Fetch tool index
    index_url = f"https://documents.devdocs.io/{tool_slug}/index.json"

    response = requests.get(index_url)

    if response.status_code != 200:
        print("Failed to fetch tool index")
        return []

    index_data = response.json()

    documents = []

    # Fetch only first 10 pages for now
    entries = index_data[:10]

    for entry in entries:
        page_path = entry.get("path")

        if not page_path:
            continue

        page_url = f"https://documents.devdocs.io/{tool_slug}/{page_path}.json"

        try:
            page_response = requests.get(page_url)

            if page_response.status_code == 200:
                page_data = page_response.json()

                text = page_data.get("content", "")

                if text:
                    documents.append(text)

                    print(f"Fetched: {page_path}")

        except Exception as e:
            print(f"Error fetching {page_path}: {e}")

    return documents


# Test
if __name__ == "__main__":
    docs = get_available_docs()

    for doc in docs[:20]:
        print(doc)

    print("\n========================")
    print(f"Fetched {len(docs)} documents")
    print("========================\n")

    if docs:
        print(docs[0][:1000])