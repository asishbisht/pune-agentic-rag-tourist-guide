
from langchain_core.messages import HumanMessage, ToolMessage

from src.utils.llm import get_llm
from src.tools.weather import get_weather


# 1. Initialise Gemini
llm = get_llm()

# 2. Make the real weather tool available to Gemini
llm_with_tools = llm.bind_tools([get_weather])

# 3. Ask Gemini a question
question = "What is the current weather in Pune?"

print("Sending question to Gemini...")

response = llm_with_tools.invoke(question)

print("\nGemini's tool requests:")
print(response.tool_calls)

# 4. Execute the tool requests using Python
tool_messages = []

for tool_call in response.tool_calls:

    if tool_call["name"] == "get_weather":

        print("\nExecuting real OpenWeather tool...")

        tool_result = get_weather.invoke(tool_call["args"])

        print("\nActual weather data:")
        print(tool_result)

        tool_messages.append(
            ToolMessage(
                content=tool_result,
                tool_call_id=tool_call["id"]
            )
        )

# 5. Send the original question, Gemini's request,
#    and Python's tool result back to Gemini
if tool_messages:

    final_response = llm_with_tools.invoke([
        HumanMessage(content=question),
        response,
        *tool_messages
    ])

    print("\nGemini's final answer:")
    print(final_response.text)

else:
    print("\nGemini did not request a weather tool.")
    print("Gemini's response:")
    print(response.text)
