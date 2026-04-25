import chromadb
from  sentence_transformers import SentenceTransformer

# Your product catalogue with metadata
products = [
    {"id": "p1", "text": "Lightweight backpack perfect for laptops and daily commute",
     "category": "bags", "price": 49.99},
    {"id": "p2", "text": "Slim fit cotton t-shirt for casual wear",
     "category": "clothing", "price": 22.99},
    {"id": "p3", "text": "Waterproof winter jacket with thermal lining",
     "category": "clothing", "price": 89.99},
    {"id": "p4", "text": "Gold bracelet with diamond encrusting, luxury jewellery",
     "category": "jewellery", "price": 695.00},
    {"id": "p5", "text": "Budget wireless headphones with noise cancellation",
     "category": "electronics", "price": 29.99},
    {"id": "p6", "text": "High performance gaming laptop with RTX graphics",
     "category": "electronics", "price": 999.99},
    {"id": "p7", "text": "Affordable running shoes for everyday training",
     "category": "footwear", "price": 44.99},
    {"id": "p8", "text": "Premium leather handbag for professional settings",
     "category": "bags", "price": 189.99},
    {"id": "p9", "text": "Mechanical keyboard with RGB lighting for gamers",
     "category": "electronics", "price": 89.99},
    {"id": "p10", "text": "Silver ring with minimalist design",
     "category": "jewellery", "price": 9.99},
]

def  build_collection() -> chromadb.Collection:
    """Create and populate ChromaDB collection"""
    client = chromadb.Client()
    collection = client.create_collection(name="products")
    collection.add(
        documents=[p["text"] for p in products],
        metadatas=[{"category": p["category"], "price": p["price"]} for p in products],
        ids=[p["id"] for p in products]
    )
    return collection

# Never use a mutable object — list, dict, set — as a default argument. Always use None.
# Python creates mutable default arguments once at function definition time, not each time the function is called. 
# Every call shares the same object. 
def search(
        collection: chromadb.Collection,
        query: str,
        n_results: int = 3,
        filters: dict = None
) -> list[dict]:
    """
    semantic search with  optional metadata filters.
    Returns clean list of results.
    """
    kwargs = {"query_texts": [query], "n_results": n_results}
    if filters:
        kwargs["where"] = filters

    raw = collection.query(**kwargs)

    # clean upthe nested ChromaDB response structure
    results = []
    for i, doc in enumerate(raw["documents"][0]):
        results.append({
            "product": doc,
            "category": raw["metadatas"][0][i]["category"],
            "price": raw["metadatas"][0][i]["price"],
            "distance": round(raw["distances"][0][i], 3)
        })
    
    return results

def print_results(query: str, results: list[dict]) -> None:
    """Pretty print search results"""
    print(f"\nQuery: '{query}'")
    print("-" * 50)
    for i, r in enumerate(results, 1):
        print(f"{i}. [{r['distance']}] {r['product']}")
        print(f"   Category: {r['category']} | Price: ${r['price']}")

if __name__ == "__main__":
    collection = build_collection()

    # pure semantic search
    results = search(collection, "something affordable for my morning run")
    print_results("something affordable for my morning run", results)

    # hybrid with price filter
    results = search(
        collection,
        "something affordable for my morning run",
        filters={"price": {"$lt": 50}}
    )
    print_results("affordable morning run (under $50)", results)

    #category filter
    results = search(
        collection,
        "something to keep me warm",
        filters={"category": {"$eq": "clothing"}}
    )
    print_results("something to keep me warm (clothing only)", results)
