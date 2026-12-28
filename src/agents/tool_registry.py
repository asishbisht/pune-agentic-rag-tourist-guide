# =====================================================
# 1. EXISTING LIVE API TOOLS
# =====================================================

from src.tools.weather import get_weather
from src.tools.maps import get_route


# =====================================================
# 2. SQLITE TOURISM TOOLS
# =====================================================

from src.tools.tourism_sql import (
    search_destinations,
    get_destinations_by_state,
    get_destinations_by_region,
    get_destination_details
)


# =====================================================
# 3. CHROMADB RAG TOOL
# =====================================================

from src.tools.tourism_rag import search_tourism_knowledge


# =====================================================
# 4. CENTRAL TOOL REGISTRY
# =====================================================

tools = [

    # Live information
    get_weather,
    get_route,

    # Structured tourism database
    search_destinations,
    get_destinations_by_state,
    get_destinations_by_region,
    get_destination_details,

    # Semantic tourism retrieval
    search_tourism_knowledge

]