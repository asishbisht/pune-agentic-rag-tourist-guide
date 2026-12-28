import logging

logger = logging.getLogger(__name__)

from langchain.tools import tool

from src.tools.tool_result import success, failure


@tool
def search_tourism_knowledge(
    query: str,
    destination_name: str
) -> str:
    """
    Search the tourism knowledge base using semantic similarity.

    destination_name:
    - Provide the explicitly requested destination name
      when the question concerns a specific destination.
    - Use an empty string for general tourism questions.
    """

    if not isinstance(query, str) or not query.strip():
        return failure(
            "invalid_input",
            "Please provide a valid tourism question."
        )

    if not isinstance(destination_name, str):
        return failure(
            "invalid_input",
            "Destination name must be a string."
        )

    try:
        from src.retrieval.retriever import retrieve_information

        results = retrieve_information(
            query=query,
            top_k=3,
            destination_name=destination_name
        )

        if not results:
            return success({
                "count": 0,
                "results": [],
                "message": "No relevant tourism information was found."
            })

        return success({
            "count": len(results),
            "results": results
        })


    except ValueError as error:
        return failure("invalid_input", str(error))

    except Exception as error:
        logger.exception("Tourism RAG retrieval failed")

        return failure(
            "retrieval_error",
            f"Tourism retrieval failed: {type(error).__name__}: {error}"
        )
