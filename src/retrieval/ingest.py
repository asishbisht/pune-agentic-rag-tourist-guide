
import re
from src.utils.paths import PROCESSED_DOCUMENTS_DIR

# Documents live under the single project-root data directory.
PROCESSED_DIR = PROCESSED_DOCUMENTS_DIR


# 2. Clean document text
def clean_text(text):

    text = text.replace("\r\n", "\n")

    lines = [line.strip() for line in text.split("\n")]

    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


# 3. Extract metadata from document
def extract_metadata(text):

    metadata = {}

    for line in text.splitlines():

        if ":" in line:

            key, value = line.split(":", 1)

            metadata[key.strip()] = value.strip()

    return metadata


# 4. Load and validate all documents
def load_all_documents():

    documents = []

    files = list(PROCESSED_DIR.rglob("*.txt"))

    print("\nTotal files found:", len(files))

    for file_path in files:

        try:

            # Extract ID from filename
            match = re.match(
                r"^(IN-[A-Z]{2}-\d{3})",
                file_path.name
            )

            if not match:
                print("INVALID FILENAME:", file_path.name)
                continue

            filename_id = match.group(1)

            # Read original document
            with open(
                file_path, "r", encoding="utf-8"
            ) as file:

                original_text = file.read()

            # Clean document
            cleaned_text = clean_text(original_text)

            # Extract metadata
            metadata = extract_metadata(cleaned_text)

            document_id = metadata.get("DESTINATION_ID")
            destination_name = metadata.get("DESTINATION")
            region = metadata.get("REGION")
            state = metadata.get("STATE_UT")
            source_url = metadata.get("SOURCE_URL")

            # Validate filename ID and document ID
            if filename_id != document_id:

                print(
                    "ID MISMATCH:",
                    file_path.name,
                    "| Internal ID:",
                    document_id
                )

                continue

            # Basic required-field validation prevents malformed records
            # from silently entering the knowledge base.
            required_fields = {
                "DESTINATION": destination_name,
                "REGION": region,
                "STATE_UT": state,
                "SOURCE_URL": source_url,
            }
            missing_fields = [key for key, value in required_fields.items() if not value]
            if missing_fields:
                print("MISSING REQUIRED METADATA:", file_path.name, "|", ", ".join(missing_fields))
                continue

            # Store validated document
            documents.append({
                "destination_id": document_id,
                "destination_name": destination_name,
                "region": region,
                "state": state,
                "source_url": source_url,
                "text": cleaned_text,
                "file_path": str(file_path)
            })

            print(
                "SUCCESS:",
                destination_name,
                "|",
                document_id
            )

        except Exception as error:

            print(
                "ERROR:",
                file_path.name,
                "|",
                error
            )

    return documents


# 5. Execute ingestion
if __name__ == "__main__":

    all_documents = load_all_documents()

    print("\n========== INGESTION SUMMARY ==========")

    print("Total documents loaded:", len(all_documents))

    print(
        "Total characters:",
        sum(len(doc["text"]) for doc in all_documents)
    )

    print("\n========== DESTINATION DETAILS ==========")

    for doc in all_documents:

        print(
            doc["destination_id"],
            "-",
            doc["destination_name"],
            "-",
            doc["region"]
        )

    print("\n========== INGESTION COMPLETED ==========")
