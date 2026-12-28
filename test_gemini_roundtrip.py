import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.tools import tool
from langchain_core.messages import ToolMessage

load_dotenv()

@tool
def get_weather(city: str) -> str:
    """Get a simple weather status for a city."""
    return f"Weather lookup completed for {city}."

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
)

model = llm.bind_tools([get_weather])

messages = [
    ("human", "Use the get_weather tool for Pune and then summarize its result.")
]

response = model.invoke(messages)

print("First call:", response.tool_calls)

tool_call = response.tool_calls[0]

tool_result = ToolMessage(
    content=get_weather.invoke(tool_call["args"]),
    tool_call_id=tool_call["id"],
)

messages = messages + [response, tool_result]

final_response = model.invoke(messages)

print("\nSecond call succeeded!")
print(final_response.content)
