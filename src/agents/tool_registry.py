from src.tools.weather import get_weather 
from src.tools.maps import get_route

# Central registry of tools available to our AI agent
tools = [
    get_weather,
    get_route
]
