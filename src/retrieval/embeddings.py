
from chunking import load_all_documents
from chunking import create_all_chunks
from sentence_transformers import SentenceTransformer


# 1. Load the embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("\nLoading embedding model...")

model = SentenceTransformer(MODEL_NAME)


# 2. Generate embeddings for all chunks
def generate_embeddings(chunks):

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


# 3. Run the embedding pipeline
if __name__ == "__main__":

    print("\nLoading tourism documents...")

    documents = load_all_documents()

    print("\nCreating text chunks...")

    chunks = create_all_chunks(documents)

    print("\nGenerating embeddings...")

    embeddings = generate_embeddings(chunks)

    print("\n========== EMBEDDING SUMMARY ==========")

    print("Total documents:", len(documents))
    print("Total chunks:", len(chunks))
    print("Embedding shape:", embeddings.shape)

    print("\nFirst embedding sample:")
    print(embeddings[0][:10])

    print("\n========== EMBEDDINGS COMPLETED ==========")
