import os
from fastapi import FastAPI
from typing import List
from langserve import add_routes
from dotenv import load_dotenv
from langchain_core.messages import AnyMessage
from langchain_core.runnables import chain, RunnableLambda
from agent import graph

load_dotenv()

if os.getenv("LANGSMITH_TRACING")=="true":
    from langsmith import traceable


app = FastAPI(
    title="Smart Utility Tool Assistant",
    description="LangGraph-based Utility assistant with calculator, conversion, date/time, and dataset lookup",
    version="1.0.0"
)

@chain
def chat_runnable(messages: List[AnyMessage]) -> AnyMessage:
    # 1. Map the list of messages into the dictionary state expected by Langgraph.
    result = graph.invoke({"messages":messages})
    # 2. Extract and return only the final AI message
    return result["messages"][-1]


add_routes(app,chat_runnable,path="/agent")

if __name__ == '__main__':
    import uvicorn

    uvicorn.run(
        app,
        port=8000,
        log_level='info'
    )