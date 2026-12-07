"""Demo 6: Your first LangGraph agent (Module 4).

The same tool-using agent as before, but as a graph: state, nodes, edges.
Each part of the loop is now an explicit, inspectable piece.

Run:  python demo06_langgraph_agent.py
"""
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from common.llm import get_chat_model
from common.tools import SAFE_TOOLS

SYSTEM = SystemMessage(
    content=(
        "You are a property-management assistant. Check the lease, create a work "
        "order with the right priority, check vendor availability, then reply to "
        "the tenant briefly."
    )
)

model = get_chat_model().bind_tools(SAFE_TOOLS)


# NODE 1: the model decides what to do next.
def agent(state: MessagesState):
    return {"messages": [model.invoke([SYSTEM] + state["messages"])]}


# BUILD THE GRAPH: state flows between nodes along edges.
builder = StateGraph(MessagesState)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(SAFE_TOOLS))      # NODE 2: runs requested tools

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)  # tools requested? -> "tools", else END
builder.add_edge("tools", "agent")                       # always return to the model

graph = builder.compile()

print("GRAPH (paste into https://mermaid.live to draw it)")
print(graph.get_graph().draw_mermaid())

print("RUN, streamed node by node")
request = "Unit 4B: the toilet is overflowing onto the bathroom floor!"
for update in graph.stream(
    {"messages": [HumanMessage(content=request)]}, stream_mode="updates"
):
    for node, payload in update.items():
        last = payload["messages"][-1]
        if node == "agent" and last.tool_calls:
            names = [tc["name"] for tc in last.tool_calls]
            print(f"[agent] asks for tools: {names}")
        elif node == "agent":
            print(f"[agent] final answer:\n{last.content}")
        else:
            for m in payload["messages"]:
                print(f"[tools] {m.name} returned: {m.content}")

print("\nTalking point: same loop as Demo 2, but now each step is a node we can")
print("pause, log, branch, or replace. Next demo adds a human to the loop.")
