"""Demo 8: When the loop goes wrong (Module 4, sets up Day 2 guardrails).

Three failure modes and the guard for each:
  A) Endless loop      -> hard recursion limit (the safety net)
  B) Flaky tool        -> errors returned to the model, which retries
  C) Wasted effort     -> our own step counter that escalates to a human

Run:  python demo08_loop_guards.py              (all parts)
      python demo08_loop_guards.py --part a     (or b, or c)
"""
import argparse

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from common.llm import get_chat_model


# --- Tools that misbehave on purpose ---------------------------------------
@tool
def check_vendor_slots(trade: str) -> str:
    """Check vendor appointment slots for a trade. Read-only."""
    return "No slots available yet. Check again."   # never succeeds


_quote_calls = {"n": 0}


@tool
def get_vendor_quote(trade: str) -> str:
    """Get a repair quote from a vendor for a trade."""
    _quote_calls["n"] += 1
    if _quote_calls["n"] == 1:
        raise TimeoutError("Vendor quote service timed out")  # fails once
    return f"Quote for {trade}: $240, valid 7 days."


def build(tools, system_text, max_steps=None):
    """A small agent graph. If max_steps is set, a counter escalates to a human."""
    model = get_chat_model().bind_tools(tools)

    class State(MessagesState):
        steps: int

    def agent(state: State):
        reply = model.invoke([SystemMessage(content=system_text)] + state["messages"])
        return {"messages": [reply], "steps": state.get("steps", 0) + 1}

    def escalate(state: State):
        return {
            "messages": [
                AIMessage(
                    content=f"ESCALATED TO HUMAN: no result after {state['steps']} model "
                    "steps. A manager will follow up."
                )
            ]
        }

    def route(state: State):
        if not state["messages"][-1].tool_calls:
            return END
        if max_steps and state["steps"] >= max_steps:
            return "escalate"
        return "tools"

    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    g.add_node("escalate", escalate)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, ["tools", "escalate", END])
    g.add_edge("tools", "agent")
    g.add_edge("escalate", END)
    return g.compile()


def part_a():
    print("=" * 70)
    print("A) ENDLESS LOOP: the agent is told to keep checking, the tool never helps")
    print("=" * 70)
    graph = build(
        [check_vendor_slots],
        "Keep calling check_vendor_slots for 'plumbing' until a slot is available. "
        "Never give up and never answer without a slot.",
    )
    try:
        graph.invoke(
            {"messages": [HumanMessage(content="Find a plumber slot for unit 4B.")]},
            {"recursion_limit": 8},
        )
    except GraphRecursionError as exc:
        print("STOPPED BY THE FRAMEWORK:", str(exc).splitlines()[0])
    print("Lesson: always set a hard limit. It is a safety net, but it fails ugly.")


def part_b():
    print("\n" + "=" * 70)
    print("B) FLAKY TOOL: the first call fails; the error goes back to the model")
    print("=" * 70)
    _quote_calls["n"] = 0
    graph = build(
        [get_vendor_quote],
        "Get a plumbing quote with get_vendor_quote. If a call fails, try again, "
        "then report the quote.",
    )
    for update in graph.stream(
        {"messages": [HumanMessage(content="I need a plumbing quote for 4B.")]},
        {"recursion_limit": 12},
        stream_mode="updates",
    ):
        for node, payload in update.items():
            last = payload["messages"][-1]
            if node == "tools":
                print(f"[tools] {last.content}")
            elif last.tool_calls:
                print(f"[agent] calls {last.tool_calls[0]['name']}")
            else:
                print(f"[agent] final: {last.content}")
    print("Lesson: return errors as data so the model can recover. Retry is cheap.")


def part_c():
    print("\n" + "=" * 70)
    print("C) GRACEFUL GUARD: our own step counter hands over to a human")
    print("=" * 70)
    graph = build(
        [check_vendor_slots],
        "Keep calling check_vendor_slots for 'plumbing' until a slot is available.",
        max_steps=3,
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="Find a plumber slot for unit 4B.")]},
        {"recursion_limit": 25},
    )
    print("steps used:", result["steps"])
    print(result["messages"][-1].content)
    print("Lesson: a budget you control beats a framework crash. Fail to a human.")


parser = argparse.ArgumentParser()
parser.add_argument("--part", choices=["a", "b", "c", "all"], default="all")
args = parser.parse_args()
for name, fn in [("a", part_a), ("b", part_b), ("c", part_c)]:
    if args.part in (name, "all"):
        fn()

print("\nBridge to Day 2: limits and escalation are guardrails. We add security")
print("guardrails (prompt injection, tool abuse) and monitoring next.")
