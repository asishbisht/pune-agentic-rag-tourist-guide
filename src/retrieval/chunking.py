
from ingest import load_all_documents


# Initial chunking configuration
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


# 1. Divide one document into smaller chunks
def split_text(text):

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(start + CHUNK_SIZE, text_length)

        # Try to end at a paragraph or sentence boundary
        if end < text_length:
            boundary = text.rfind("\n", start + int(CHUNK_SIZE * 0.7), end)

            if boundary == -1:
                boundary = text.rfind(". ", start + int(CHUNK_SIZE * 0.7), end)

            if boundary != -1:
                end = boundary + 1

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        # Move forward while retaining overlap
        start = max(start + 1, end - CHUNK_OVERLAP)

    return chunks


# 2. Create chunks for all tourism documents
def create_all_chunks(documents):

    all_chunks = []

    for document in documents:

        text_chunks = split_text(document["text"])

        for index, chunk_text in enumerate(text_chunks):

            chunk = {
                "chunk_id": (
                    f"{document['destination_id']}_chunk_{index + 1}"
                ),
                "destination_id": document["destination_id"],
                "destination_name": document["destination_name"],
                "region": document["region"],
                "state": document["state"],
                "source_url": document["source_url"],
                "chunk_number": index + 1,
                "text": chunk_text
            }

            all_chunks.append(chunk)

    return all_chunks


# 3. Run the chunking pipeline
if __name__ == "__main__":

    print("\nLoading tourism documents...")

    documents = load_all_documents()

    print("\nCreating text chunks...")

    chunks = create_all_chunks(documents)

    print("\n========== CHUNKING SUMMARY ==========")

    print("Documents loaded:", len(documents))
    print("Total chunks created:", len(chunks))

    print("\n========== SAMPLE CHUNKS ==========")

    for chunk in chunks[:3]:

        print("\nChunk ID:", chunk["chunk_id"])
        print("Destination:", chunk["destination_name"])
        print("Region:", chunk["region"])
        print("Chunk length:", len(chunk["text"]), "characters")

        print("\nChunk text:")
        print(chunk["text"][:500])
        print("\n-----------------------------------")

    print("\n========== CHUNKING COMPLETED ==========")
