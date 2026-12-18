
from app.agent.retrieval import retrieve_relevant_chunks

chunks = [
    "The book costs £17.93.",
    "The book is available in stock.",
    "Victoria Woodhull was the first woman to run for US President.",
    "The product type is Books.",
]

question = "What is the price of the book?"

results = retrieve_relevant_chunks(
    question=question,
    chunks=chunks,
    top_k=3,
)

for result in results:
    print(f"Chunk index: {result['chunk_index']}")
    print(f"Similarity: {result['score']:.4f}")
    print(f"Text: {result['chunk']}")
    print("-" * 40)
