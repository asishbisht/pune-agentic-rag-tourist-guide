
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.graph import graph
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

def extract_text(content):
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "\n".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict)
        )

    return ""


def run_agent(question):

    print("\n" + "=" * 60)
    print("USER:", question)
    print("=" * 60)

    result = graph.invoke({
        "messages": [HumanMessage(content=question)],
        "fallback_required": False
    })

    print("\nEXECUTION TRACE:")

    for message in result["messages"]:

        if isinstance(message, AIMessage) and message.tool_calls:
            for call in message.tool_calls:
                print("Tool requested:", call["name"])
                print("Arguments:", call["args"])

        elif isinstance(message, ToolMessage):
            print("Tool executed:", message.name)
            print("Tool result:", message.content)

    final_message = next(
        (
            message for message in reversed(result["messages"])
            if isinstance(message, AIMessage) and not message.tool_calls
        ),
        None
    )

    print("\nFINAL AGENT RESPONSE:")

    if final_message:
        print(extract_text(final_message.content))
    else:
        print("No final response generated.")


def run_follow_up_test():

    print("\n" + "=" * 60)
    print("CONVERSATION MEMORY TEST")
    print("=" * 60)

    messages = []

    # First question
    question1 = "Tell me about Ajanta Caves."

    messages.append(HumanMessage(content=question1))

    result1 = graph.invoke({
        "messages": messages,
        "fallback_required": False
    })

    messages = result1["messages"]

    print("\nUSER:", question1)
    print("\nAGENT:", extract_text(messages[-1].content))

    # Follow-up question
    question2 = "Which state is it located in?"

    messages.append(HumanMessage(content=question2))

    result2 = graph.invoke({
        "messages": messages,
        "fallback_required": False
    })

    messages = result2["messages"]

    print("\nUSER:", question2)
    print("\nAGENT:", extract_text(messages[-1].content))



if __name__ == "__main__":

    # TEST 1: Known destination
    run_agent(
        "Tell me about Ajanta Caves."
    )

    # TEST 2: Unknown destination
    run_agent(
        "Tell me about Aga Khan Palace."
    )

    # TEST 3: Follow-up conversation
def run_follow_up_test():
    print("\n" + "=" * 60)
    print("MULTI-TURN CONTEXT TEST")
    print("=" * 60)

    messages = []

    questions = [
        "Tell me about Ajanta Caves.",
        "What about Ellora Caves?",
        "Compare their architecture.",
        "Which state is the second one located in?"
    ]

    for question in questions:
        print("\n" + "-" * 60)
        print("USER:", question)

        messages.append(HumanMessage(content=question))

        result = graph.invoke({
            "messages": messages,
            "fallback_required": False
        })

        messages = result["messages"]

        final_message = next(
            (
                message for message in reversed(messages)
                if isinstance(message, AIMessage)
                and not message.tool_calls
            ),
            None
        )

        print("\nAGENT:")
        if final_message:
            print(extract_text(final_message.content))
        else:
            print("No final response generated.")
