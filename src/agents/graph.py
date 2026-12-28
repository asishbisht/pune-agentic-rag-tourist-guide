import os
from dotenv import load_dotenv

load_dotenv()
import re
import json
import logging

logger = logging.getLogger(__name__)

from langchain_core.messages import (
    AnyMessage,
    AIMessage,
    ToolMessage,
    SystemMessage,
    HumanMessage
)

from src.agents.response_formatters import (
    FORMATTER_REGISTRY,
    format_generic
)
from typing import TypedDict, Annotated
from langchain_google_genai import ChatGoogleGenerativeAI

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from src.agents.tool_registry import tools


# 1. Define the agent's shared state
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    fallback_required: bool


# 2. Initialise Gemini and make our tools available
api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

if not api_key or api_key == "your_gemini_api_key_here":
    raise RuntimeError(
        "Gemini API key is missing. Check your .env file."
    )

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=api_key,
    request_timeout=60,
    max_retries=0
)

llm_with_tools = llm.bind_tools(tools)

SYSTEM_INSTRUCTIONS = SystemMessage(content="""
You are an intelligent tourism exploration assistant.

Follow these rules strictly:
1. ROUTE PLANNING
- Never invent or assume a starting location.
- Use only origins explicitly provided by the user
  in the current or previous conversation.
- Preserve the user's exact origin wording when calling
  get_route. Do not add unprovided location details.
- If the origin is missing, ask the user for it.
- Do not call get_route until both locations are known.
- For a route-only request, do not call tourism SQL
  or RAG tools. Use get_route for route calculations.

2. VISITOR INFORMATION
- Use database and retrieved source information as evidence.
- Never invent opening hours, closing times, entry fees,
  ticket prices or visitor guidelines.
- If visitor_information_available is false, clearly tell
  the user that these details are unavailable in the
  current tourism database.
- A None or missing value means the information is
  unavailable, not that you should fill it from memory.
- Never attribute an unsupported value to an official source.

3. TOOL SELECTION
- When calling search_tourism_knowledge:
  - Always provide both query and destination_name.
  - For a question about a specific destination,
    destination_name must contain the destination requested
    by the user.
  - For general tourism questions, use an empty string
    for destination_name.
  - Never replace an unknown destination with a known one.
- Use SQL tools for destination records and database searches.
- Use the tourism knowledge tool for historical, cultural
  and descriptive information.
- Use weather and route tools only when relevant.
- Avoid calling unrelated tools.
- Do not call multiple tools merely to appear comprehensive.

- DESTINATION VALIDATION
- When a user asks about a specific destination, use
  get_destination_details or search_destinations to
  establish whether that destination exists in the database.
- If get_destination_details returns found: false and
  search_destinations returns no matching destination,
  do not use unrelated semantic retrieval results as
  information about the requested destination.
- Never substitute another destination when the requested
  destination is not available.
- Clearly communicate that the requested destination
  is not currently available in the tourism database.



4. ACCURACY AND SOURCE GROUNDING
- For historical, architectural and cultural questions,
  prioritize information returned by search_tourism_knowledge.
- Treat retrieved documents as the factual evidence for
  your answer.
- Do not introduce additional historical dates, dynasties,
  events, architectural features, names or claims from
  your general model knowledge as established facts.
- Do not invent details to make an answer more comprehensive.
- If retrieved evidence does not establish a requested fact,
  explicitly state that the available source does not provide it.
- Preserve the meaning and limitations of retrieved information.
- Never claim that a source supports information it does not contain.
- If the destination is absent from the tourism database
  and knowledge base, clearly communicate that limitation.
- Never substitute a different destination for the one requested.


5. CONVERSATION CONTEXT
- Resolve follow-up questions using relevant earlier messages.
- Do not ask users to repeat information already established.
""")
def invoke_model(messages):
    return llm_with_tools.invoke(
        [SYSTEM_INSTRUCTIONS] + messages
    )
# 3. Define the assistant node


def origin_was_provided_by_user(origin, messages):
    """
    Confirm that the proposed origin matches a location
    explicitly stated as the starting point by the user.

    Allows Gemini to append a city name when the user
    provided the same landmark without the city.
    """

    if not isinstance(origin, str) or not origin.strip():
        return False

    def normalize(text):
        text = re.sub(r"[^a-z0-9 ]", " ", text.lower())
        return " ".join(text.split())

    proposed_origin = normalize(origin)

    # Look for locations explicitly expressed as origins.
    patterns = [
        r"\bfrom\s+(.+?)(?=\s+\bto\b|[,;.!?]|$)",
        r"\bstarting\s+(?:location\s+)?(?:from|at|is)\s+(.+?)(?=\s+\bto\b|[,;.!?]|$)",
        r"\bstart\s+(?:from|at)\s+(.+?)(?=\s+\bto\b|[,;.!?]|$)",
        r"\bmy location is\s+(.+?)(?=[,;.!?]|$)",
        r"\bi am at\s+(.+?)(?=[,;.!?]|$)",
    ]

    for message in messages:
        if not isinstance(message, HumanMessage):
            continue

        if not isinstance(message.content, str):
            continue

        user_text = normalize(message.content)

        for pattern in patterns:
            match = re.search(pattern, user_text)

            if not match:
                continue

            stated_origin = normalize(match.group(1))

            if not stated_origin:
                continue

            # Exact match is always acceptable.
            if proposed_origin == stated_origin:
                return True

            # Allow Gemini to append a city or area qualifier.
            # A one-word location must match exactly.
            stated_words = stated_origin.split()

            if (
                len(stated_words) >= 2
                and proposed_origin.startswith(stated_origin + " ")
            ):
                return True

    return False


def assistant(state: AgentState):

    try:
        response = invoke_model(state["messages"])

        # Check every proposed route tool call.
        for tool_call in response.tool_calls:

            if tool_call["name"] == "get_route":

                proposed_origin = tool_call["args"].get("origin", "")

                if not origin_was_provided_by_user(
                    proposed_origin,
                    state["messages"]
                ):

                    logger.warning("Route blocked: origin was not explicitly provided by the user")

                    return {
                        "messages": [
                            AIMessage(
                                content=(
                                    "I can help you calculate that route. "
                                    "What is your starting location?"
                                )
                            )
                        ],
                        "fallback_required": False
                    }

        return {
            "messages": [response],
            "fallback_required": False
        }

    except Exception as error:

        logger.exception("Gemini invocation failed")

        return {
            "fallback_required": True
        }


# 4. Convert available tool results into readable text


def extract_tool_result(content):
    """Convert and validate tool message content."""

    # Handle empty responses.
    if content is None or content == "":
        return {
            "ok": False,
            "data": None,
            "error": {
                "code": "empty_tool_output",
                "message": "Tool returned an empty response."
            }
        }

    # Convert JSON string into Python data.
    if isinstance(content, str):
        try:
            content = json.loads(content)

        except json.JSONDecodeError:
            return {
                "ok": False,
                "data": None,
                "error": {
                    "code": "invalid_tool_output",
                    "message": "Tool returned invalid JSON."
                }
            }

    # Ensure the decoded result is a dictionary.
    if not isinstance(content, dict):
        return {
            "ok": False,
            "data": None,
            "error": {
                "code": "unsupported_output",
                "message": "Tool result must be a JSON object."
            }
        }

    # Validate the status field.
    if not isinstance(content.get("ok"), bool):
        return {
            "ok": False,
            "data": None,
            "error": {
                "code": "invalid_tool_structure",
                "message": "Tool result is missing a valid boolean status."
            }
        }

    # Validate successful results.
    if content["ok"] is True:

        if not isinstance(content.get("data"), dict):
            return {
                "ok": False,
                "data": None,
                "error": {
                    "code": "invalid_tool_structure",
                    "message": "Successful tool result must contain dictionary data."
                }
            }

    # Validate failed results.
    else:

        error = content.get("error")

        if not isinstance(error, dict):
            return {
                "ok": False,
                "data": None,
                "error": {
                    "code": "invalid_tool_structure",
                    "message": "Failed tool result must contain an error object."
                }
            }

        if not isinstance(error.get("code"), str) or not isinstance(error.get("message"), str):
            return {
                "ok": False,
                "data": None,
                "error": {
                    "code": "invalid_tool_structure",
                    "message": "Error object must contain string code and message fields."
                }
            }

    return content


def format_fallback_response(messages):
    """Format tool results from the current user turn only."""

    # Earlier tool outputs belong to earlier turns and must not be reused.
    latest_human_index = max(
        (index for index, message in enumerate(messages) if isinstance(message, HumanMessage)),
        default=-1,
    )
    current_turn_messages = messages[latest_human_index + 1:]
    results = []

    for message in current_turn_messages:

        if not isinstance(message, ToolMessage):
            continue

        result = extract_tool_result(message.content)
        tool_name = message.name or "Unknown tool"

        if result.get("ok") is True:

            data = result.get("data") or {}

            # Select the appropriate formatter from the registry.
                        # Use specialized formatters only when their expected fields exist.
            formatter = FORMATTER_REGISTRY.get(tool_name)

            if tool_name == "get_weather":
                required_fields = {"city", "condition", "temperature_c"}
            elif tool_name == "get_route":
                required_fields = {
                    "origin",
                    "destination",
                    "distance_km",
                    "duration_minutes",
                    "travel_mode",
                }
            else:
                required_fields = set()

            if formatter and required_fields.issubset(data.keys()):
                formatted_data = formatter(data)
            else:
                formatted_data = format_generic(data)

            results.append(
                f"[SUCCESS] {tool_name}\n{formatted_data}"
            )

        else:

            error = result.get("error") or {}

            results.append(
                f"[FAILED] {tool_name}\n"
                f"Error code: {error.get('code', 'unknown')}\n"
                f"Reason: {error.get('message', 'Unknown error')}"
            )

    if not results:
        return (
            "The AI response service is unavailable, "
            "and no tool results are available."
        )

    return (
        "The AI response service is unavailable.\n\n"
        "Here is the information retrieved by the system:\n\n"
        + "\n\n".join(results)
    )


# 5. Define the Python fallback node
def generate_fallback_response(state: AgentState):

    response = format_fallback_response(state["messages"])

    return {
        "messages": [AIMessage(content=response)],
        "fallback_required": False
    }
# 6. Decide where the graph should go after the assistant
def route_after_assistant(state: AgentState):

    if state.get("fallback_required", False):
        return "fallback"

    return tools_condition(state)


# 7. Create the graph
builder = StateGraph(AgentState)

builder.add_node("assistant", assistant)
builder.add_node("tools", ToolNode(tools))
builder.add_node("fallback", generate_fallback_response)

builder.add_edge(START, "assistant")

builder.add_conditional_edges(
    "assistant",
    route_after_assistant,
    {
        "tools": "tools",
        "fallback": "fallback",
        END: END
    }
)

builder.add_edge("tools", "assistant")
builder.add_edge("fallback", END)


# 8. Compile the graph
graph = builder.compile()
