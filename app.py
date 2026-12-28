
import streamlit as st

from dotenv import load_dotenv
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)


# =====================================================
# 1. LOAD ENVIRONMENT VARIABLES
# =====================================================

load_dotenv()


# =====================================================
# 2. STREAMLIT CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Pune Tourist Explorer",
    page_icon="🗺️",
    layout="wide"
)


# =====================================================
# 3. LOAD LANGGRAPH AGENT
# =====================================================

@st.cache_resource
def load_agent():
    from src.agents.graph import graph
    return graph


# =====================================================
# 4. EXTRACT TEXT FROM GEMINI RESPONSE
# =====================================================

def extract_text(content):

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        parts = []

        for block in content:

            if isinstance(block, dict):

                text_content = block.get("text")

                if isinstance(text_content, str):
                    parts.append(text_content)

            elif isinstance(block, str):
                parts.append(block)

        return "\n".join(parts)

    return ""


# =====================================================
# 5. INITIALIZE SESSION STATE
# =====================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "graph_messages" not in st.session_state:
    st.session_state.graph_messages = []


# =====================================================
# 6. APPLICATION HEADER
# =====================================================

st.title("🗺️ Pune Tourist Explorer")

st.markdown(
    "Plan smarter journeys, discover destinations, and explore verified cultural context."
)
st.caption("An agentic tourism assistant combining structured data, retrieval and live travel APIs.")

st.caption(
    "Powered by Gemini, LangGraph, RAG and live travel APIs"
)


# =====================================================
# 7. SIDEBAR
# =====================================================

with st.sidebar:

    st.header("Travel Assistant")

    st.write(
        "Ask about tourist destinations, history, "
        "weather and travel routes."
    )

    st.divider()

    if st.button("New Conversation", use_container_width=True):

        st.session_state.chat_history = []
        st.session_state.graph_messages = []

        st.rerun()

    st.caption(
        f"Messages in conversation: "
        f"{len(st.session_state.chat_history)}"
    )

    show_debug_trace = st.checkbox("Show developer execution trace", value=False)


# =====================================================
# 8. DISPLAY CONVERSATION HISTORY
# =====================================================

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# =====================================================
# 9. HANDLE USER INPUT
# =====================================================

with st.container():
    st.markdown("**Try asking**")
    sample_cols = st.columns(3)
    sample_prompts = [
        "Tell me the history of Ajanta Caves",
        "Find heritage destinations in Maharashtra",
        "What is the route from Shaniwar Wada to Aga Khan Palace?",
    ]
    for col, sample in zip(sample_cols, sample_prompts):
        col.caption(sample)

prompt = st.chat_input(
    "Ask about destinations, history, weather or routes..."
)


if prompt:

    # -------------------------------------------------
    # Display and save user message
    # -------------------------------------------------

    st.session_state.chat_history.append({
        "role": "user",
        "content": prompt
    })

    with st.chat_message("user"):
        st.markdown(prompt)


    try:

        # -------------------------------------------------
        # Load agent
        # -------------------------------------------------

        agent = load_agent()


        # -------------------------------------------------
        # Prepare conversation history
        # -------------------------------------------------

        updated_messages = (
            st.session_state.graph_messages
            + [HumanMessage(content=prompt)]
        )


        # -------------------------------------------------
        # Invoke LangGraph agent
        # -------------------------------------------------

        with st.chat_message("assistant"):

            with st.spinner(
                "Exploring destinations and gathering information..."
            ):

                result = agent.invoke(
                    {
                        "messages": updated_messages,
                        "fallback_required": False,
                    },
                    config={"recursion_limit": 12},
                )


            # -------------------------------------------------
            # DEVELOPER DEBUG: AGENT EXECUTION TRACE
            # -------------------------------------------------

            if show_debug_trace:
                with st.expander(
                    "Developer Debug: Agent Execution Trace",
                    expanded=True,
                ):

                    messages = result.get("messages", [])

                    tool_call_count = 0
                    tool_result_count = 0

                    for index, message in enumerate(messages):

                        st.markdown(f"**Message {index + 1}**")

                        st.write(
                            "Message type:",
                            type(message).__name__
                        )


                        # -----------------------------------------
                        # Display Gemini tool requests
                        # -----------------------------------------

                        if isinstance(message, AIMessage):

                            if message.tool_calls:

                                st.markdown("**Requested tool calls:**")

                                for tool_call in message.tool_calls:

                                    tool_call_count += 1

                                    st.json(tool_call)

                            elif extract_text(message.content).strip():

                                st.markdown("**Assistant response:**")

                                st.write(
                                    extract_text(message.content)
                                )


                        # -----------------------------------------
                        # Display actual tool execution results
                        # -----------------------------------------

                        if isinstance(message, ToolMessage):

                            tool_result_count += 1

                            st.markdown("**Executed tool:**")

                            st.write(message.name)

                            st.markdown("**Tool result:**")

                            st.code(
                                str(message.content),
                                language="json"
                            )

                        st.divider()


                    # -----------------------------------------
                    # Execution summary
                    # -----------------------------------------

                    st.markdown("### Execution Summary")

                    col1, col2 = st.columns(2)

                    with col1:
                        st.metric(
                            "Tool calls requested",
                            tool_call_count
                        )

                    with col2:
                        st.metric(
                            "Tool results received",
                            tool_result_count
                        )


            # -------------------------------------------------
            # PRESERVE LANGGRAPH CONVERSATION
            # -------------------------------------------------

            st.session_state.graph_messages = result["messages"]


            # -------------------------------------------------
            # EXTRACT FINAL ASSISTANT RESPONSE
            # -------------------------------------------------

            response = ""

            for message in reversed(result["messages"]):

                if (
                    isinstance(message, AIMessage)
                    and not message.tool_calls
                ):

                    response = extract_text(message.content)

                    if response.strip():
                        break


            # -------------------------------------------------
            # DISPLAY FINAL RESPONSE
            # -------------------------------------------------

            if response.strip():

                st.markdown(response)

                st.session_state.chat_history.append({

                    "role": "assistant",

                    "content": response

                })

            else:

                st.error(
                    "The agent did not generate a response. "
                    "Please try again."
                )


    except Exception as error:

        st.error(
            "Something went wrong while processing your request. "
            "Please try again."
        )

        # Technical error details remain in the terminal.
        print(f"Application error: {error}")


# =====================================================
# 10. FOOTER
# =====================================================

st.divider()

st.caption(
    "Pune Tourist Explorer | "
    "Agentic RAG-Based Intelligent Tourist Exploration System"
)
