
import re
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# =====================================================
# 1. CONFIGURE DATABASE AND MODEL
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHROMA_PATH = PROJECT_ROOT / "data" / "chroma_db"

COLLECTION_NAME = "india_tourism"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


# =====================================================
# 2. LAZY LOAD CHROMADB AND EMBEDDING MODEL
# =====================================================

_client = None
_collection = None
_model = None
_destination_metadata = None


def get_collection():
    """Open the persistent collection only when retrieval is requested."""
    global _client, _collection, _destination_metadata
    if _collection is None:
        if not CHROMA_PATH.exists():
            raise RuntimeError(
                f"Tourism vector store is missing at {CHROMA_PATH}. "
                "Build it with: python -m src.retrieval.vector_store"
            )
        _client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        try:
            _collection = _client.get_collection(name=COLLECTION_NAME)
        except Exception as exc:
            raise RuntimeError(
                f"ChromaDB collection '{COLLECTION_NAME}' is unavailable. "
                "Build it with: python -m src.retrieval.vector_store"
            ) from exc
        _destination_metadata = _collection.get(include=["metadatas"])["metadatas"]
    return _collection


def get_embedding_model():
    """Load the embedding model on first use, not at module import."""
    global _model
    if _model is None:
        print("Loading tourism embedding model on first retrieval...")
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def get_destination_metadata():
    get_collection()
    return _destination_metadata or []


# =====================================================
# 4. DESTINATION NAME NORMALIZATION
# =====================================================

def normalize_text(text):
    """
    Normalize text for reliable destination-name matching.

    Converts text to lowercase and removes special characters.
    """

    return " ".join(
        re.sub(r"[^a-z0-9]+", " ", text.lower()).split()
    )


def detect_destination(query):
    """
    Detect a single known destination explicitly mentioned
    in the user's query.

    Supports canonical names and aliases inside parentheses.

    Returns:
        Canonical destination name if exactly one is detected.
        None if no destination or multiple destinations are found.
    """

    normalized_query = f" {normalize_text(query)} "

    matches = set()

    for metadata in get_destination_metadata():

        name = metadata.get("destination_name", "")

        if not name:
            continue

        # Include canonical name, name without parenthetical
        # aliases, and aliases inside parentheses.
        variants = [
            name,
            re.sub(r"\([^)]*\)", "", name)
        ]

        variants.extend(
            re.findall(r"\(([^)]+)\)", name)
        )

        for variant in variants:

            normalized_name = normalize_text(variant)

            if normalized_name and (
                f" {normalized_name} " in normalized_query
            ):

                matches.add(name)

    if len(matches) == 1:
        return matches.pop()

    return None


# =====================================================
# 6. STATE AND REGION MAPPING
# =====================================================

STATE_REGION_MAP = {

    # NORTH INDIA
    "Uttar Pradesh": "NORTH",
    "Delhi": "NORTH",
    "Rajasthan": "NORTH",
    "Punjab": "NORTH",
    "Jammu and Kashmir": "NORTH",

    # SOUTH INDIA
    "Karnataka": "SOUTH",
    "Tamil Nadu": "SOUTH",
    "Kerala": "SOUTH",
    "Telangana": "SOUTH",

    # EAST INDIA
    "Odisha": "EAST",
    "West Bengal": "EAST",
    "Bihar": "EAST",
    "Assam": "EAST",
    "Arunachal Pradesh": "EAST",

    # WEST INDIA
    "Maharashtra": "WEST",
    "Gujarat": "WEST",
    "Goa": "WEST"
}


REGION_KEYWORDS = {

    "NORTH": [
        "north india",
        "northern india"
    ],

    "SOUTH": [
        "south india",
        "southern india"
    ],

    "EAST": [
        "east india",
        "eastern india"
    ],

    "WEST": [
        "west india",
        "western india"
    ]
}


# =====================================================
# 7. AUTOMATIC LOCATION DETECTION
# =====================================================

def detect_location(query):
    """
    Detect state and region from the user's query.
    """

    query_lower = query.lower()

    detected_state = None
    detected_region = None

    # Detect state.
    # Longer state names are checked first.
    for state in sorted(
        STATE_REGION_MAP,
        key=len,
        reverse=True
    ):

        if state.lower() in query_lower:

            detected_state = state

            detected_region = STATE_REGION_MAP[state]

            break

    # Detect region if state was not identified.
    if detected_region is None:

        for region, keywords in REGION_KEYWORDS.items():

            if any(
                keyword in query_lower
                for keyword in keywords
            ):

                detected_region = region

                break

    return detected_state, detected_region


# =====================================================
# 8. SEMANTIC RETRIEVAL FUNCTION
# =====================================================

def retrieve_information(
    query,
    top_k=3,
    region=None,
    state=None,
    min_similarity=0.45,
    destination_name=None
):
    """
    Retrieve relevant tourism information from ChromaDB.

    Features:
    - Input validation
    - Automatic state and region detection
    - Destination-aware metadata filtering
    - Semantic similarity ranking
    - Minimum similarity filtering

    Args:
        query: User's tourism question.
        top_k: Maximum number of results to retrieve.
        region: Optional region filter.
        state: Optional state filter.
        min_similarity: Minimum accepted cosine similarity.

    Returns:
        List of relevant tourism documents.
        Returns an empty list if no documents meet the threshold.
    """

    # -------------------------------------------------
    # 1. VALIDATE INPUT
    # -------------------------------------------------

    if not isinstance(query, str) or not query.strip():

        raise ValueError(
            "Please provide a valid tourism question."
        )

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k < 1
    ):

        raise ValueError(
            "top_k must be a positive integer."
        )

    if (
        isinstance(min_similarity, bool)
        or not isinstance(min_similarity, (int, float))
        or not -1 <= min_similarity <= 1
    ):

        raise ValueError(
            "min_similarity must be between -1 and 1."
        )

    # -------------------------------------------------
    # 2. CHECK DATABASE
    # -------------------------------------------------

    active_collection = get_collection()
    total_records = active_collection.count()

    if total_records == 0:
        return []

    # -------------------------------------------------
    # 3. DETECT LOCATION
    # -------------------------------------------------

    detected_state, detected_region = detect_location(query)

    # Manual filters take priority.
    if state is None:
        state = detected_state

    if region is None:
        region = detected_region
    # -------------------------------------------------
    # 4. VALIDATE EXPLICIT DESTINATION
    # -------------------------------------------------

    if destination_name is not None:

        if not isinstance(destination_name, str):
            raise ValueError(
                "destination_name must be a string or None."
            )

        if destination_name.strip():

            detected_destination = detect_destination(
                destination_name
            )

            # Reject explicitly requested unknown destinations.
            if detected_destination is None:
                return []

        else:
            # Empty destination means a general query.
            detected_destination = detect_destination(query)

    else:
        # Backward compatibility for existing callers.
        detected_destination = detect_destination(query)

    # -------------------------------------------------
    # 5. GENERATE QUERY EMBEDDING
    # -------------------------------------------------

    query_embedding = get_embedding_model().encode(
        query,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    # -------------------------------------------------
    # 6. PREPARE SEARCH OPTIONS
    # -------------------------------------------------

    search_options = {

        "query_embeddings": [
            query_embedding.tolist()
        ],

        "n_results": min(
            top_k,
            total_records
        ),

        "include": [
            "documents",
            "metadatas",
            "distances"
        ]
    }

    # -------------------------------------------------
    # 7. BUILD METADATA FILTERS
    # -------------------------------------------------

    filters = []

    if region:

        filters.append({
            "region": region.upper()
        })

    if state:

        filters.append({
            "state": state
        })

    if detected_destination:

        filters.append({
            "destination_name": detected_destination
        })

    # Apply metadata filters.
    if len(filters) == 1:

        search_options["where"] = filters[0]

    elif len(filters) > 1:

        search_options["where"] = {
            "$and": filters
        }

    # -------------------------------------------------
    # 8. PERFORM SEMANTIC SEARCH
    # -------------------------------------------------

    results = active_collection.query(
        **search_options
    )

    retrieved_data = []

    # -------------------------------------------------
    # 9. PROCESS AND FILTER RESULTS
    # -------------------------------------------------

    for index in range(len(results["ids"][0])):

        metadata = results["metadatas"][0][index]

        distance = results["distances"][0][index]

        # Collection uses cosine distance.
        similarity = 1 - distance

        # Reject weak matches.
        if similarity < min_similarity:
            continue

        retrieved_data.append({

            "chunk_id": results["ids"][0][index],

            "destination": metadata["destination_name"],

            "region": metadata["region"],

            "state": metadata["state"],

            "source_url": metadata["source_url"],

            "similarity": round(
                similarity,
                4
            ),

            "text": results["documents"][0][index]
        })

    # -------------------------------------------------
    # 10. RETURN RELEVANT RESULTS
    # -------------------------------------------------

    return retrieved_data


# =====================================================
# 9. TEST SEMANTIC RETRIEVAL
# =====================================================

if __name__ == "__main__":

    print(
        "\n========== TOURISM SEMANTIC SEARCH =========="
    )

    user_query = input(
        "\nEnter your tourism question: "
    ).strip()

    # Optional manual filters.
    user_region = input(
        "\nEnter region (NORTH/SOUTH/EAST/WEST) "
        "or press Enter for automatic detection: "
    ).strip()

    user_state = input(
        "\nEnter state name or press Enter "
        "for automatic detection: "
    ).strip()

    # Detect location.
    detected_state, detected_region = detect_location(
        user_query
    )

    print("\n========== LOCATION DETECTION ==========")

    print(
        "Detected State:",
        detected_state or "Not detected"
    )

    print(
        "Detected Region:",
        detected_region or "Not detected"
    )

    print(
        "Detected Destination:",
        detect_destination(user_query) or "Not detected"
    )

    # Retrieve information.
    try:

        results = retrieve_information(

            query=user_query,

            top_k=5,

            region=user_region if user_region else None,

            state=user_state if user_state else None
        )

        print(
            "\n========== RETRIEVED RESULTS =========="
        )

        if not results:

            print(
                "No sufficiently relevant tourism information was found."
            )

        for result in results:

            print(
                "\nDestination:",
                result["destination"]
            )

            print(
                "Region:",
                result["region"]
            )

            print(
                "State:",
                result["state"]
            )

            print(
                "Similarity:",
                result["similarity"]
            )

            print(
                "Source:",
                result["source_url"]
            )

            print("\nRetrieved information:")

            print(result["text"])

            print("\n------------------------------------")

    except Exception as error:

        print("\nRetrieval error:", error)

    print(
        "\n========== SEARCH COMPLETED =========="
    )
