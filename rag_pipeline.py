import os
from groq import Groq
from vector_store import build_collection, search
from dotenv import load_dotenv

load_dotenv()

# Confidence threshold — results above this distance are too uncertain
DISTANCE_THRESHOLD = 1.2


def format_context(results: list[dict]) -> str:
    """
    Convert search results into structured context for the AI model.
    Returns formatted string ready for prompt injection.
    """
    if not results:
        return "No relevant products found in the catalogue."

    lines = ["Here are the relevant products from our catalogue:\n"]
    for i, r in enumerate(results, 1):
        # Map distance to human-readable confidence
        if r["distance"] < 0.8:
            confidence = "Very High"
        elif r["distance"] < 1.0:
            confidence = "High"
        else:
            confidence = "Moderate"

        lines.append(f"Product {i}:")
        lines.append(f"  Description: {r['product']}")
        lines.append(f"  Category: {r['category']}")
        lines.append(f"  Price: ${r['price']}")
        lines.append(f"  Relevance: {confidence}")
        lines.append("")

    return "\n".join(lines)


def generate_answer(query: str, context: str) -> str:
    """
    Send query + context to Claude and return grounded answer.
    """
    client = Groq(api_key=os.getenv("API_KEY"))

    prompt = f"""You are a helpful product assistant for an e-commerce store.
    
    Answer the customer's question using ONLY the products provided below.
    If the products don't match the question well, say so honestly.
    Always mention the specific product name and price in your answer.
    Keep your answer concise — 2-3 sentences maximum.

    {context}

    Customer question: {query}

    Answer:"""

    message = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300
    )
    return message.choices[0].message.content


def rag_query(collection, query: str, filters: dict = None) -> dict:
    """
    Full RAG pipeline — retrieve, filter, format, generate.
    Returns answer with source attribution.
    """
    # Step 1 — Retrieve
    raw_results = search(collection, query, n_results=5, filters=filters)

    # Step 2 — Filter by confidence threshold
    relevant = [r for r in raw_results if r["distance"] < DISTANCE_THRESHOLD]

    # Step 3 — Format context
    context = format_context(relevant)

    # Step 4 — Generate
    answer = generate_answer(query, context)

    return {
        "query": query,
        "answer": answer,
        "sources": [r["product"] for r in relevant],
        "products_retrieved": len(raw_results),
        "products_used": len(relevant)
    }


if __name__ == "__main__":
    # Build collection
    collection = build_collection()

    # Test queries
    queries = [
        ("What should I buy for a morning run under $50?",
         {"price": {"$lt": 50}}),
        ("I need something for cold weather",
         None),
        ("What gaming equipment do you have?",
         {"category": {"$eq": "electronics"}}),
        ("Do you have anything for a formal business setting?",
         None),
    ]

    for query, filters in queries:
        print("\n" + "="*60)
        result = rag_query(collection, query, filters)
        print(f"Q: {result['query']}")
        print(f"A: {result['answer']}")
        print(f"Sources: {result['sources']}")
        print(
            f"Retrieved: {result['products_retrieved']} | Used: {result['products_used']}")
