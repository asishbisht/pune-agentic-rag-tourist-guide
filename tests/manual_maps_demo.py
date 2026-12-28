
from langchain_core.messages import HumanMessage, ToolMessage

from src.utils.llm import get_llm
from src.tools.maps import get_route


# 1. Initialise Gemini
llm = get_llm()

# 2. Make the route tool available to Gemini
llm_with_tools = llm.bind_tools([get_route])

# 3. Ask a question
question = (
    "Find the driving route from Shaniwar Wada "
    "to Aga Khan Palace in Pune."
)

print("Sending request to Gemini...")

response = llm_with_tools.invoke(question)

print("\nGemini's tool requests:")
print(response.tool_calls)


# 4. Execute the requested tools
tool_messages = []

for tool_call in response.tool_calls:

    if tool_call["name"] == "get_route":

        print("\nExecuting Google Maps route tool...")

        tool_result = get_route.invoke(tool_call["args"])

        print("\nActual route data:")
        print(tool_result)

        tool_messages.append(
            ToolMessage(
                content=tool_result,
                tool_call_id=tool_call["id"]
            )
        )


# 5. Send tool results back to Gemini
if tool_messages:

    final_response = llm_with_tools.invoke([
        HumanMessage(content=question),
        response,
        *tool_messages
    ])

    print("\nGemini's final answer:")
    print(final_response.text)

else:

    print("\nGemini did not request the route tool.")
    print("Gemini's response:")
    print(response.text)
