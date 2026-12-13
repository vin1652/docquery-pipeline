from embedding_service import (
    generate_document_embeddings,
    generate_query_embedding,
)

documents = [
    "The company generated $10 million in revenue in 2024.",
    "Operating expenses increased by 12% during the financial year.",
]

document_embeddings = generate_document_embeddings(documents)

query_embedding = generate_query_embedding(
    "How much revenue did the company generate?"
)

print("Document embeddings:", len(document_embeddings))
print("Dimensions:", len(document_embeddings[0]))
print("Query dimensions:", len(query_embedding))