# Practice Problems: Vector Databases and Embeddings

**Module:** Vector Databases and Embeddings  
**Estimated Time:** 30-35 minutes  
**Difficulty:** Intermediate

---

## Overview

These practice problems reinforce your understanding of embeddings, semantic search, vector databases, and similarity mechanics. Part B includes code exercises using the OpenAI API and ChromaDB.

**Prerequisites:**
- OpenAI API key (for embedding generation)
- `pip install openai chromadb numpy`

---

## Part A: Conceptual Understanding

### Problem 1: Keyword vs Semantic Search

For each query and document pair, determine whether **keyword search** would find the document. Then determine whether **semantic search** would find it.

| Query | Document | Keyword Match? | Semantic Match? |
|-------|----------|----------------|-----------------|
| "laptop overheating" | "My computer is running hot and the fan is loud" | ___ | ___ |
| "Python tutorial" | "Learn Python programming step by step" | ___ | ___ |
| "affordable apartments" | "Budget-friendly housing options in the city" | ___ | ___ |
| "how to fix bug" | "Debugging techniques for software developers" | ___ | ___ |
| "machine learning basics" | "Introduction to ML fundamentals" | ___ | ___ |
| "team productivity tips" | "Boost your team's productivity with these strategies" | ___ | ___ |

---

### Problem 2: Embedding Similarity Prediction

Without running code, predict which pairs of texts would have **high similarity** (>0.8) vs **low similarity** (<0.5) when embedded.

| Text A | Text B | Predicted Similarity |
|--------|--------|---------------------|
| "The quick brown fox" | "A fast auburn fox" | ___ (high/low) |
| "Machine learning tutorial" | "Deep learning course" | ___ (high/low) |
| "How to bake a cake" | "Python programming basics" | ___ (high/low) |
| "Customer support FAQ" | "Help desk questions" | ___ (high/low) |
| "Vector database performance" | "The weather is nice today" | ___ (high/low) |
| "Affordable housing" | "Low-cost apartments for rent" | ___ (high/low) |

---

### Problem 3: Similarity Metric Selection

For each use case, recommend whether to use **Cosine Similarity**, **Euclidean Distance**, or **Dot Product**. Explain your choice.

**Use Case A:**  
Comparing document embeddings where documents vary significantly in length (some are 100 words, some are 10,000 words).

Metric: _______________  
Why: _______________________________________________

**Use Case B:**  
Finding the nearest neighbor in a recommendation system where all vectors are already normalized to unit length.

Metric: _______________  
Why: _______________________________________________

**Use Case C:**  
Measuring the absolute distance between image embeddings for duplicate detection.

Metric: _______________  
Why: _______________________________________________

---

### Problem 4: ANN Trade-offs

A vector database has 10 million documents. Complete the table comparing exact search vs approximate nearest neighbor (ANN) search.

| Aspect | Exact Search | ANN Search |
|--------|--------------|------------|
| Query time | ___ seconds | ___ milliseconds |
| Accuracy (recall) | ___% | ___% |
| Use case fit | _______________ | _______________ |

**Question:** When would you choose exact search over ANN?

Answer: _______________________________________________

---

### Problem 5: Vector Database Selection

For each scenario, recommend the best vector database: **ChromaDB**, **Pinecone**, or **Milvus**.

**Scenario A:**  
You're building a prototype semantic search for a hackathon. You have 5,000 documents and need to demo in 2 days.

Database: _______________  
Why: _______________________________________________

**Scenario B:**  
Your company needs to search 50 million product embeddings with 99.9% uptime. You have a dedicated DevOps team.

Database: _______________  
Why: _______________________________________________

**Scenario C:**  
You're building a production RAG application for a startup. You need managed infrastructure with minimal ops overhead and have 500K documents.

Database: _______________  
Why: _______________________________________________

---

### Problem 6: Chunking Strategy

A 10,000-word technical document needs to be embedded for semantic search. Evaluate each chunking strategy.

**Strategy A:** One embedding for the entire document (10,000 words)

Pros: _______________________________________________  
Cons: _______________________________________________

**Strategy B:** Fixed-size chunks of 500 words with 50-word overlap

Pros: _______________________________________________  
Cons: _______________________________________________

**Strategy C:** Split by section headings (variable size chunks)

Pros: _______________________________________________  
Cons: _______________________________________________

**Which strategy would you recommend for a FAQ search system?**

Answer: _______________________________________________

---

### Problem 7: When NOT to Use Vector Databases

For each scenario, determine if a vector database is appropriate. If not, suggest an alternative.

| Scenario | Use Vector DB? | Alternative (if no) |
|----------|----------------|---------------------|
| Search by exact product SKU (e.g., "SKU-12345") | ___ | ___ |
| Find documents with similar meaning to a query | ___ | ___ |
| Query structured data (e.g., "sales > 1000 AND region = 'West'") | ___ | ___ |
| Recommend similar articles based on content | ___ | ___ |
| Full-text search with boolean operators (AND, OR, NOT) | ___ | ___ |
| Find near-duplicate images in a dataset | ___ | ___ |

---

## Part B: Code Exercises

### Problem 8: Generate Embeddings

Complete the code to generate embeddings using the OpenAI API.

```python
from openai import OpenAI
import numpy as np

client = OpenAI(api_key="your-api-key")

def get_embedding(text: str, model: str = "text-embedding-3-small") -> list:
    """
    Generate an embedding for the given text.
    
    Args:
        text: The text to embed
        model: The embedding model to use
    
    Returns:
        A list of floats representing the embedding
    """
    # TODO: Call the OpenAI embeddings API
    response = client.embeddings.create(
        model=_______________,
        input=_______________
    )
    
    # TODO: Extract and return the embedding
    return _______________


# Test
embedding = get_embedding("Hello, world!")
print(f"Embedding dimensions: {len(embedding)}")
print(f"First 5 values: {embedding[:5]}")
```

---

### Problem 9: Calculate Cosine Similarity

Complete the cosine similarity function and use it to compare texts.

```python
import numpy as np

def cosine_similarity(vec_a: list, vec_b: list) -> float:
    """
    Calculate cosine similarity between two vectors.
    
    Args:
        vec_a: First vector
        vec_b: Second vector
    
    Returns:
        Cosine similarity score (-1 to 1)
    """
    a = np.array(vec_a)
    b = np.array(vec_b)
    
    # TODO: Calculate cosine similarity
    # Formula: dot(a, b) / (norm(a) * norm(b))
    return _______________


# Test with sample embeddings
texts = [
    "The quick brown fox jumps over the lazy dog",
    "A fast brown fox leaps over a sleepy dog",  # Similar meaning
    "Python is a programming language",  # Different topic
]

embeddings = [get_embedding(text) for text in texts]

print(f"Similarity (text 0 vs 1): {cosine_similarity(embeddings[0], embeddings[1]):.4f}")
print(f"Similarity (text 0 vs 2): {cosine_similarity(embeddings[0], embeddings[2]):.4f}")
```

---

### Problem 10: Build a ChromaDB Collection

Complete the code to create a ChromaDB collection and add documents.

```python
import chromadb
from chromadb.utils import embedding_functions

# Initialize ChromaDB client
client = chromadb.Client()

# Create embedding function using OpenAI
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key="your-api-key",
    model_name="text-embedding-3-small"
)

# TODO: Create a collection named "knowledge_base" with the embedding function
collection = client.create_collection(
    name=_______________,
    embedding_function=_______________
)

# Documents to add
documents = [
    "Python is a high-level programming language known for its simplicity",
    "Machine learning models require large amounts of training data",
    "Vector databases store embeddings for similarity search",
    "Natural language processing enables computers to understand text",
    "Deep learning uses neural networks with many layers",
]

# Metadata for each document
metadatas = [
    {"category": "programming", "difficulty": "beginner"},
    {"category": "ml", "difficulty": "intermediate"},
    {"category": "databases", "difficulty": "intermediate"},
    {"category": "nlp", "difficulty": "advanced"},
    {"category": "ml", "difficulty": "advanced"},
]

# IDs for each document
ids = ["doc1", "doc2", "doc3", "doc4", "doc5"]

# TODO: Add documents to the collection
collection.add(
    documents=_______________,
    metadatas=_______________,
    ids=_______________
)

print(f"Added {collection.count()} documents to collection")
```

---

### Problem 11: Query ChromaDB

Complete the code to query the ChromaDB collection with semantic search and metadata filtering.

```python
# Query 1: Simple semantic search
query = "How do neural networks learn?"

# TODO: Query the collection for the 3 most similar documents
results = collection.query(
    query_texts=_______________,
    n_results=_______________
)

print("Query 1: How do neural networks learn?")
print("Results:")
for i, doc in enumerate(results['documents'][0]):
    print(f"  {i+1}. {doc}")
    print(f"     Distance: {results['distances'][0][i]:.4f}")

print()

# Query 2: Semantic search with metadata filter
# Find ML-related documents only

# TODO: Query with a metadata filter for category="ml"
filtered_results = collection.query(
    query_texts=["training machine learning models"],
    n_results=3,
    where=_______________
)

print("Query 2: ML documents about training models")
print("Results:")
for i, doc in enumerate(filtered_results['documents'][0]):
    print(f"  {i+1}. {doc}")
```

---

### Problem 12: Complete Semantic Search Pipeline

Build a complete semantic search system using the provided product data.

```python
import chromadb
from chromadb.utils import embedding_functions

# Product catalog
products = [
    {"id": "p1", "name": "Wireless Bluetooth Headphones", "description": "High-quality wireless headphones with noise cancellation and 30-hour battery life"},
    {"id": "p2", "name": "USB-C Charging Cable", "description": "Fast charging cable compatible with all USB-C devices, 6 feet long"},
    {"id": "p3", "name": "Mechanical Gaming Keyboard", "description": "RGB backlit mechanical keyboard with Cherry MX switches for gaming"},
    {"id": "p4", "name": "Portable Power Bank", "description": "20000mAh portable charger for phones and tablets, supports fast charging"},
    {"id": "p5", "name": "Noise Cancelling Earbuds", "description": "Compact wireless earbuds with active noise cancellation and touch controls"},
    {"id": "p6", "name": "4K Webcam", "description": "Ultra HD webcam with autofocus and built-in microphone for video calls"},
    {"id": "p7", "name": "Laptop Stand", "description": "Adjustable aluminum laptop stand for ergonomic viewing angles"},
    {"id": "p8", "name": "Wireless Mouse", "description": "Ergonomic wireless mouse with adjustable DPI and silent clicks"},
]

# TODO: Complete the semantic search system

# Step 1: Initialize ChromaDB and create collection
client = chromadb.Client()
openai_ef = embedding_functions.OpenAIEmbeddingFunction(
    api_key="your-api-key",
    model_name="text-embedding-3-small"
)

collection = client.create_collection(
    name="products",
    embedding_function=openai_ef
)

# Step 2: Add products to collection
# Combine name and description for better search
# TODO: Create documents list combining name and description
documents = _______________

# TODO: Add to collection
collection.add(
    documents=documents,
    metadatas=[{"name": p["name"]} for p in products],
    ids=[p["id"] for p in products]
)

# Step 3: Test semantic search
test_queries = [
    "I need something to listen to music wirelessly",  # Should find headphones/earbuds
    "charge my phone on the go",  # Should find power bank/cable
    "better posture while working on laptop",  # Should find laptop stand
]

for query in test_queries:
    results = collection.query(
        query_texts=[query],
        n_results=2
    )
    
    print(f"\nQuery: '{query}'")
    print("Top results:")
    for i, (doc, metadata) in enumerate(zip(results['documents'][0], results['metadatas'][0])):
        print(f"  {i+1}. {metadata['name']}")
```

---

## Part C: Concept Check (Multiple Choice)

### Question 1
What is the primary advantage of embeddings over keyword search?

- [ ] A. Embeddings are faster to compute
- [ ] B. Embeddings understand semantic meaning, not just exact word matches
- [ ] C. Embeddings require less storage space
- [ ] D. Embeddings work only with English text

### Question 2
Why do vector databases use Approximate Nearest Neighbor (ANN) algorithms instead of exact search?

- [ ] A. ANN gives better accuracy
- [ ] B. ANN is easier to implement
- [ ] C. ANN trades small accuracy loss for massive speed improvements
- [ ] D. Exact search is not possible with vectors

### Question 3
When should you NOT use a vector database?

- [ ] A. When building a semantic search system
- [ ] B. When finding similar documents
- [ ] C. When querying by exact product SKU or ID
- [ ] D. When building a recommendation system

### Question 4
What does cosine similarity measure?

- [ ] A. The length of vectors
- [ ] B. The angle between two vectors (regardless of magnitude)
- [ ] C. The sum of vector components
- [ ] D. The number of dimensions in vectors

---

## Submission

Complete these practice problems and check your answers against the solutions before proceeding to the lab.

**What you learned in practice:**
- Keyword vs semantic search differences
- Embedding similarity and interpretation
- Vector database selection and configuration
- ChromaDB queries with filtering

**What the lab adds:**
- Building a complete semantic search application
- Working with real document data
- Comparing search quality metrics
- Production patterns (chunking, hybrid search)
