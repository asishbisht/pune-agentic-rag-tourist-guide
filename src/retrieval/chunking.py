
from src.retrieval.ingest import load_all_documents


# Chunking configuration
CHUNK_SIZE = 2500
CHUNK_OVERLAP = 200
MIN_CHUNK_SIZE = 300


# 1. Find a readable boundary near the target end
def find_boundary(text, start, target_end):

    # Prefer paragraph breaks
    boundary = text.rfind(
        "\n\n",
        start + int(CHUNK_SIZE * 0.5),
        target_end
    )

    if boundary != -1:
        return boundary

    # Next, prefer single line breaks
    boundary = text.rfind(
        "\n",
        start + int(CHUNK_SIZE * 0.5),
        target_end
    )

    if boundary != -1:
        return boundary

    # Next, prefer sentence endings
    for punctuation in [". ", "? ", "! "]:
        boundary = text.rfind(
            punctuation,
            start + int(CHUNK_SIZE * 0.5),
            target_end
        )

        if boundary != -1:
            return boundary + 1

    # Finally, prefer a space to avoid splitting words
    boundary = text.rfind(
        " ",
        start + int(CHUNK_SIZE * 0.5),
        target_end
    )

    if boundary != -1:
        return boundary

    # Hard cut only if no readable boundary exists
    return target_end


# 2. Split one document into readable chunks

def split_text(text):

    text = text.strip()

    # Short documents stay intact for better context
    if len(text) <= CHUNK_SIZE:
        return [text]

    paragraphs = [
        paragraph.strip()
        for paragraph in text.split("\n\n")
        if paragraph.strip()
    ]

    chunks = []
    current_chunk = ""

    for paragraph in paragraphs:

        # If paragraph itself is too large, split it separately
        if len(paragraph) > CHUNK_SIZE:

            if current_chunk:
                chunks.append(current_chunk.strip())
                current_chunk = ""

            start = 0

            while start < len(paragraph):

                end = min(start + CHUNK_SIZE, len(paragraph))

                if end < len(paragraph):
                    boundary = paragraph.rfind(
                        ". ",
                        start + int(CHUNK_SIZE * 0.5),
                        end
                    )

                    if boundary != -1:
                        end = boundary + 1
                    else:
                        boundary = paragraph.rfind(
                            " ",
                            start + int(CHUNK_SIZE * 0.5),
                            end
                        )

                        if boundary != -1:
                            end = boundary

                chunk = paragraph[start:end].strip()

                if chunk:
                    chunks.append(chunk)

                if end >= len(paragraph):
                    break

                start = max(start + 1, end - CHUNK_OVERLAP)

            continue

        # Add paragraph to current chunk if it fits
        if len(current_chunk) + len(paragraph) + 2 <= CHUNK_SIZE:

            if current_chunk:
                current_chunk += "\n\n" + paragraph
            else:
                current_chunk = paragraph

        else:
            if current_chunk:
                chunks.append(current_chunk.strip())

            current_chunk = paragraph

    if current_chunk:
        chunks.append(current_chunk.strip())

    return chunks



# 3. Create chunks for all tourism documents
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


# 4. Run the chunking pipeline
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
