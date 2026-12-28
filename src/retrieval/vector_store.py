
import chromadb

from src.retrieval.chunking import load_all_documents, create_all_chunks
from src.retrieval.embeddings import generate_embeddings
from src.utils.paths import CHROMA_DB_PATH

# The app and ingestion pipeline share one persistent vector-store path.
CHROMA_PATH = CHROMA_DB_PATH

COLLECTION_NAME = "india_tourism"


# 2. Initialize ChromaDB
client = chromadb.PersistentClient(
    path=str(CHROMA_PATH)
)


# 3. Create or reset the collection
def create_collection(reset=False):

    if reset:
        try:
            client.delete_collection(name=COLLECTION_NAME)
        except chromadb.errors.NotFoundError:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return collection


# 4. Store chunks, metadata and embeddings
def store_embeddings(collection, chunks, embeddings):

    for index, chunk in enumerate(chunks):

        collection.add(
            ids=[chunk["chunk_id"]],

            documents=[chunk["text"]],

            embeddings=[embeddings[index].tolist()],

            metadatas=[{
                "destination_id": chunk["destination_id"],
                "destination_name": chunk["destination_name"],
                "region": chunk["region"],
                "state": chunk["state"],
                "source_url": chunk["source_url"],
                "chunk_number": chunk["chunk_number"]
            }]
        )

    print("\nAll embeddings stored successfully!")


# 5. Execute the vector database pipeline
if __name__ == "__main__":

    print("\nLoading tourism documents...")

    documents = load_all_documents()

    print("\nCreating text chunks...")

    chunks = create_all_chunks(documents)

    print("\nGenerating embeddings...")

    embeddings = generate_embeddings(chunks)

    print("\nCreating ChromaDB collection...")

    collection = create_collection(reset=True)

    print("\nStoring embeddings in ChromaDB...")

    store_embeddings(
        collection,
        chunks,
        embeddings
    )

    print("\n========== CHROMADB SUMMARY ==========")

    print("Collection:", COLLECTION_NAME)

    print("Stored records:", collection.count())

    print("Database location:", CHROMA_PATH)

    print("\n========== VECTOR STORE COMPLETED ==========")
