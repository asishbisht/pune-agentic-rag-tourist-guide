from pathlib import Path
import sqlite3

from langchain.tools import tool

from src.tools.tool_result import success, failure


# =====================================================
# 1. DATABASE CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATABASE_PATH = PROJECT_ROOT / "data" / "india_tourism.db"


# =====================================================
# 2. DATABASE CONNECTION
# =====================================================

def get_connection():

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row

    return connection


# =====================================================
# 3. SEARCH DESTINATIONS
# =====================================================

@tool
def search_destinations(query: str) -> str:
    """Search tourist destinations by name, description, state or region."""

    if not isinstance(query, str) or not query.strip():
        return failure("invalid_input", "Please provide a valid search query.")

    try:
        search_term = f"%{query.strip()}%"

        with get_connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    destination_id,
                    destination_name,
                    region,
                    state,
                    district_or_area,
                    destination_type,
                    description,
                    source_url
                FROM tourist_destinations
                WHERE destination_name LIKE ?
                   OR description LIKE ?
                   OR state LIKE ?
                   OR region LIKE ?
                ORDER BY destination_name
                LIMIT 10
                """,
                (search_term, search_term, search_term, search_term)
            ).fetchall()

        results = [dict(row) for row in rows]

        return success({
            "count": len(results),
            "results": results
        })

    except sqlite3.Error:
        return failure("database_error", "Unable to search the tourism database.")


# =====================================================
# 4. GET DESTINATIONS BY STATE
# =====================================================

@tool
def get_destinations_by_state(state: str) -> str:
    """Find all tourist destinations in a specified Indian state."""

    if not isinstance(state, str) or not state.strip():
        return failure("invalid_input", "Please provide a valid state name.")

    try:
        with get_connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    destination_id,
                    destination_name,
                    region,
                    state,
                    district_or_area,
                    destination_type,
                    description,
                    source_url
                FROM tourist_destinations
                WHERE LOWER(state) = LOWER(?)
                ORDER BY destination_name
                """,
                (state.strip(),)
            ).fetchall()

        results = [dict(row) for row in rows]

        return success({
            "state": state.strip(),
            "count": len(results),
            "results": results
        })

    except sqlite3.Error:
        return failure("database_error", "Unable to retrieve destinations by state.")


# =====================================================
# 5. GET DESTINATIONS BY REGION
# =====================================================

@tool
def get_destinations_by_region(region: str) -> str:
    """Find tourist destinations in NORTH, SOUTH, EAST or WEST India."""

    valid_regions = {"NORTH", "SOUTH", "EAST", "WEST"}

    if not isinstance(region, str) or region.strip().upper() not in valid_regions:
        return failure(
            "invalid_input",
            "Region must be NORTH, SOUTH, EAST or WEST."
        )

    try:
        with get_connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    destination_id,
                    destination_name,
                    region,
                    state,
                    district_or_area,
                    destination_type,
                    description,
                    source_url
                FROM tourist_destinations
                WHERE UPPER(region) = UPPER(?)
                ORDER BY destination_name
                """,
                (region.strip(),)
            ).fetchall()

        results = [dict(row) for row in rows]

        return success({
            "region": region.strip().upper(),
            "count": len(results),
            "results": results
        })

    except sqlite3.Error:
        return failure("database_error", "Unable to retrieve destinations by region.")



# =====================================================
# 6. GET A SPECIFIC DESTINATION
# =====================================================

@tool
def get_destination_details(destination_name: str) -> str:
    """
    Retrieve destination details and available visitor information.

    If visitor information is unavailable, the corresponding
    fields will explicitly contain None.
    """

    if not isinstance(destination_name, str) or not destination_name.strip():
        return failure("invalid_input", "Please provide a destination name.")

    try:
        with get_connection() as connection:
            row = connection.execute(
                """
                SELECT
                    d.destination_id,
                    d.destination_name,
                    d.region,
                    d.state,
                    d.district_or_area,
                    d.destination_type,
                    d.description,
                    d.source_url,

                    v.visitor_info_id,
                    v.opening_time,
                    v.closing_time,
                    v.entry_fee,
                    v.best_time_to_visit,
                    v.visitor_guidelines

                FROM tourist_destinations AS d

                LEFT JOIN visitor_information AS v
                    ON d.destination_id = v.destination_id

                WHERE LOWER(d.destination_name) = LOWER(?)
                """,
                (destination_name.strip(),)
            ).fetchone()

        if row is None:
            return success({
                "found": False,
                "message": "Destination not found in the database."
            })

        result = dict(row)

        # Explicitly identify whether visitor information exists.
        result["visitor_information_available"] = (
            result["visitor_info_id"] is not None
        )

        # Remove the internal visitor information ID.
        result.pop("visitor_info_id", None)

        return success({
            "found": True,
            "result": result
        })

    except sqlite3.Error:
        return failure(
            "database_error",
            "Unable to retrieve destination details."
        )

# =====================================================
# 7. TOOL REGISTRY FOR TOURISM SQL
# =====================================================

tourism_sql_tools = [
    search_destinations,
    get_destinations_by_state,
    get_destinations_by_region,
    get_destination_details
]