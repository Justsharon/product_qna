from sentence_transformers import SentenceTransformer
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Load a lightweight embedding model
# Downloads ~90MB on first run — subsequent runs use cache
model =  SentenceTransformer('all-MiniLM-L6-v2')

# Your product catalogue — same categories as Phase 1
products = [
    "Lightweight backpack perfect for laptops and daily commute",
    "Slim fit cotton t-shirt for casual wear",
    "Waterproof winter jacket with thermal lining",
    "Gold bracelet with diamond encrusting, luxury jewellery",
    "Budget wireless headphones with noise cancellation",
    "High performance gaming laptop with RTX graphics",
    "Affordable running shoes for everyday training",
    "Premium leather handbag for professional settings",
    "Mechanical keyboard with RGB lighting for gamers",
    "Silver ring with minimalist design",
]

# Convert every product description to a vector
print("Generating embeddings...")
embeddings = model.encode(products)

print(f"Shape: {embeddings.shape}")
print(f"Each product is now: {embeddings.shape[1]} numbers")
print(f"First product vector (first 5 numbers): {embeddings[0][:5]}")

# Search query — note: no exact words match any product description
query = "something affordable for my morning run"

# Convert query to vector
query_embedding = model.encode([query])

# Calculate similarity between query and every product
similarities = cosine_similarity(query_embedding, embeddings)[0]

# Rank products by similarity
results = sorted(
    zip(products, similarities),
    key=lambda x: x[1],
    reverse=True
)

print(f"\nQuery: '{query}'\n")
print("Results ranked by semantic similarity:")
for i, (product, score) in enumerate(results, 1):
    print(f"{i}. [{score:.3f}] {product}")