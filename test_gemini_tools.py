import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool

load_dotenv()

@tool
def get_weather(city: str) -> str:
    """Get a simple weather status for a city."""
    return f"Weather lookup completed for {city}."

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
)

response = llm.bind_tools([get_weather]).invoke(
    "Use the get_weather tool for Pune. Do not answer without calling it."
)

print("\n--- TOOL CALLS ---")
print(response.tool_calls)

print("\n--- FULL RESPONSE ---")
print(response)
