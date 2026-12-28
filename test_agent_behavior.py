from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from src.agents.graph import graph

result = graph.invoke({
    "messages": [
        HumanMessage(
           content=(
    "Check the current weather in Pune and calculate "
    "the driving route from Shaniwar Wada Pune "
    "to Aga Khan Palace Pune."
)
        )
    ],
    "fallback_required": False
})

print("\n========== TOOL EXECUTION TRACE ==========\n")

for message in result["messages"]:
    if isinstance(message, AIMessage) and message.tool_calls:
        for call in message.tool_calls:
            print("TOOL CALLED:", call["name"])
            print("ARGUMENTS:", call["args"])

    elif isinstance(message, ToolMessage):
        print("TOOL RESULT:", message.name)
        print(message.content)

print("\n========== FINAL RESPONSE ==========\n")

for message in reversed(result["messages"]):
    if isinstance(message, AIMessage) and not message.tool_calls:
        print(message.text)
        break
from langchain_core.messages import HumanMessage

from src.agents.graph import origin_was_provided_by_user

messages = [
    HumanMessage(content="Find a driving route to Aga Khan Palace.")
]

print("\n========== ORIGIN GUARD TEST ==========\n")

print(
    "Invented origin:",
    origin_was_provided_by_user("Pune Railway Station", messages)
)

print(
    "Provided origin:",
    origin_was_provided_by_user("Shaniwar Wada Pune", [
        HumanMessage(
            content="Find a route from Shaniwar Wada Pune to Aga Khan Palace Pune."
        )
    ])
)