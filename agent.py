
import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import AnyMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# Import your existing utility tools
from tools import (
    km_to_miles,
    count_text,
    current_date_time,
    percentage_calculator,
    lookup_utility_information
)


# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()

required_variables = [
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "AZURE_OPENAI_DEPLOYMENT_NAME"
]

missing_variables = [
    variable for variable in required_variables
    if not os.getenv(variable)
]

if missing_variables:
    raise ValueError(
        f"Missing environment variables: {missing_variables}"
    )


# --------------------------------------------------
# 2. Initialize Microsoft Foundry LLM
# --------------------------------------------------

llm = ChatOpenAI(
    model=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_BASE_URL"),
    temperature=0
)


# --------------------------------------------------
# 3. Define utility tools
# --------------------------------------------------

tools = [
    km_to_miles,
    count_text,
    current_date_time,
    percentage_calculator,
    lookup_utility_information
]


# Bind tools to LLM
llm_with_tools = llm.bind_tools(tools)


# --------------------------------------------------
# 4. Define Agent State
# --------------------------------------------------

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


# --------------------------------------------------
# 5. System Prompt
# --------------------------------------------------

SYSTEM_PROMPT = """
You are a Smart Utility Tool Assistant.

Your responsibility is to help users with:

1. Distance conversion (kilometers to miles).
2. Text counting.
3. Current date and time.
4. Percentage calculations.
5. Utility information lookup.

Instructions:

- Understand the user's request carefully.
- Use the appropriate tool whenever required.
- Do not calculate manually when an appropriate tool is available.
- Provide clear and accurate answers.
- If a tool is not required, answer normally.
- Never invent tool results.
"""


# --------------------------------------------------
# 6. Assistant Node
# --------------------------------------------------

def call_model(state: AgentState):

    messages = state["messages"]

    # Add system prompt
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [
            SystemMessage(content=SYSTEM_PROMPT)
        ] + messages

    # Call LLM
    response = llm_with_tools.invoke(messages)

    return {
        "messages": [response]
    }


# --------------------------------------------------
# 7. Conditional Routing
# --------------------------------------------------

def should_continue(state: AgentState):

    messages = state["messages"]

    last_message = messages[-1]

    # If LLM requests a tool, execute tools node
    if last_message.tool_calls:
        return "tools"

    # Otherwise finish execution
    return END


# --------------------------------------------------
# 8. Create Tool Node
# --------------------------------------------------

tool_node = ToolNode(tools)


# --------------------------------------------------
# 9. Build LangGraph Workflow
# --------------------------------------------------

builder = StateGraph(AgentState)

# Add nodes
builder.add_node("assistant", call_model)
builder.add_node("tools", tool_node)

# Define entry point
builder.set_entry_point("assistant")

# Conditional edges
builder.add_conditional_edges(
    "assistant",
    should_continue,
    {
        "tools": "tools",
        END: END
    }
)

# Return from tools to assistant
builder.add_edge("tools", "assistant")


# --------------------------------------------------
# 10. Compile Graph
# --------------------------------------------------

graph = builder.compile()
