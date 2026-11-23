
from typing import TypedDict, Annotated

from langchain_core.messages import AnyMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from src.agents.tool_registry import tools


# 1. Define the agent's shared state
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


# 2. Initialise Gemini and make our tools available
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    request_timeout=60,
    max_retries=0
)

llm_with_tools = llm.bind_tools(tools)


# 3. Define the assistant node
def assistant(state: AgentState):

    response = llm_with_tools.invoke(state["messages"])

    return {"messages": [response]}


# 4. Create the graph
builder = StateGraph(AgentState)

builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "assistant")

builder.add_conditional_edges(
    "assistant",
    tools_condition
)

builder.add_edge("tools", "assistant")


# 5. Compile the graph
graph = builder.compile()
