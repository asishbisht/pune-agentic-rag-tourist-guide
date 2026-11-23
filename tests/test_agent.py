
from src.agents.graph import graph
from langchain_core.messages import HumanMessage


def test_agent(question):

    print("\nUser:", question)

    result = graph.invoke({
        "messages": [
            HumanMessage(content=question)
        ]
    })

    print("\nAgent response:")
    print(result["messages"][-1].content)


if __name__ == "__main__":

    test_agent(
        "What is the current weather in Pune?"
    )

    test_agent(
        "Find the driving route from Shaniwar Wada to Aga Khan Palace in Pune."
    )

    test_agent(
        "Check the current weather in Pune and find the driving route from Shaniwar Wada to Aga Khan Palace."
    )
