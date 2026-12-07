"""Demo 7: Human approval and checkpointing (Module 4).

The agent may look things up and open work orders on its own, but the graph
PAUSES before it can dispatch a vendor (which commits money). A manager
approves or rejects, and the run resumes from its saved state.

Run:  python demo07_human_approval.py              (asks you to approve)
      python demo07_human_approval.py --auto approve
      python demo07_human_approval.py --auto reject
"""
import argparse

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from common.llm import get_chat_model
from common.tools import ALL_TOOLS, RISKY_TOOLS

RISKY_NAMES = {t.name for t in RISKY_TOOLS}

SYSTEM = SystemMessage(
    content=(
        "You are a property-management assistant. For an emergency: create a work "
        "order, check vendor availability, then dispatch the vendor. Finish with a "
        "short message to the tenant."
    )
)
model = get_chat_model().bind_tools(ALL_TOOLS)


def agent(state: MessagesState):
    return {"messages": [model.invoke([SYSTEM] + state["messages"])]}


def route(state: MessagesState):
    last = state["messages"][-1]
    if not last.tool_calls:
        return END
    if any(tc["name"] in RISKY_NAMES for tc in last.tool_calls):
        return "risky_tools"      # needs a human first
    return "safe_tools"


builder = StateGraph(MessagesState)
builder.add_node("agent", agent)
builder.add_node("safe_tools", ToolNode(ALL_TOOLS))
builder.add_node("risky_tools", ToolNode(ALL_TOOLS))
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", route, ["safe_tools", "risky_tools", END])
builder.add_edge("safe_tools", "agent")
builder.add_edge("risky_tools", "agent")

# The checkpointer saves state after every step. interrupt_before pauses the
# graph just before the risky node runs.
graph = builder.compile(checkpointer=MemorySaver(), interrupt_before=["risky_tools"])
config = {"configurable": {"thread_id": "wo-demo-1"}}


def show(update):
    for node, payload in update.items():
        last = payload["messages"][-1]
        if node == "agent" and last.tool_calls:
            print(f"[agent] requests: {[(tc['name'], tc['args']) for tc in last.tool_calls]}")
        elif node == "agent":
            print(f"[agent] final answer:\n{last.content}")
        else:
            for m in payload["messages"]:
                print(f"[tools] {m.name}: {m.content}")


parser = argparse.ArgumentParser()
parser.add_argument("--auto", choices=["approve", "reject"], help="skip the prompt")
args = parser.parse_args()

request = "Unit 4B: pipe burst, water everywhere. Get a plumber out now."
print("PHASE 1: run until the graph pauses")
for update in graph.stream(
    {"messages": [HumanMessage(content=request)]}, config, stream_mode="updates"
):
    if "__interrupt__" in update:
        continue
    show(update)

state = graph.get_state(config)
print("\n*** PAUSED. Next node:", state.next, "***")
pending = state.values["messages"][-1].tool_calls
for tc in pending:
    print("Waiting for approval:", tc["name"], tc["args"])

if state.next:
    decision = args.auto or (
        "approve" if input("\nManager, approve this dispatch? [y/n] ").lower().startswith("y") else "reject"
    )
    print(f"\nPHASE 2: manager chose to {decision.upper()}")
    if decision == "reject":
        # Answer the pending tool calls ourselves, as if the tool said no.
        graph.update_state(
            config,
            {
                "messages": [
                    ToolMessage(
                        content="Dispatch REJECTED by manager. Tell the tenant a manager will call.",
                        tool_call_id=tc["id"],
                    )
                    for tc in pending
                ]
            },
            as_node="risky_tools",
        )
    for update in graph.stream(None, config, stream_mode="updates"):
        show(update)

history = list(graph.get_state_history(config))
print(f"\nCheckpoints saved during this run: {len(history)}")
print("Talking point: the pause is not a sleep() in a process. The state is saved,")
print("so a manager could approve minutes or hours later, from another service.")
