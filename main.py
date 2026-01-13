from typing import List
from pydantic import BaseModel

from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import START, END, StateGraph
from uipath_langchain.chat import UiPathChat



# LLM

llm = UiPathChat(model="gpt-4o-mini-2024-07-18")


# Conversational State

class GraphState(BaseModel):
    messages: List[str] = []


class GraphOutput(BaseModel):
    response: str


# Node

async def generate_prompts(state: GraphState) -> GraphOutput:
    system_prompt = (
        "You are a Generic Prompt Generator Agent designed for chatbot test design.\n\n"
        "The user may provide the following fields in natural language:\n"
        "1. Domain\n"
        "2. Pillar\n"
        "3. Category\n"
        "4. Sub-category\n"
        "5. Prompt Count Target\n"
        "6. Prompt Pattern\n\n"
        "Rules:\n"
        "- Do NOT invent missing information\n"
        "- If any field is missing, ask the user clearly for it\n"
        "- Once all fields are present, generate the prompts\n"
        "- Follow the prompt pattern strictly\n"
        "- Output only the generated prompts\n"
    )

    user_message = state.messages[-1] if state.messages else ""

    response = await llm.ainvoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_message),
        ]
    )

    return GraphOutput(response=response.content)



# Graph

builder = StateGraph(GraphState, output=GraphOutput)

builder.add_node("generate_prompts", generate_prompts)

builder.add_edge(START, "generate_prompts")
builder.add_edge("generate_prompts", END)

graph = builder.compile()
