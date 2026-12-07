"""Demo 5: Tool calling in LangChain (Module 3).

Shows the key idea in slow motion: the model only REQUESTS a tool call.
Your code runs the tool and sends the result back.

Run:  python demo05_tool_calling.py
"""
from langchain_core.messages import HumanMessage, ToolMessage

from common.llm import get_chat_model
from common.tools import create_work_order, lookup_lease

tools = [lookup_lease, create_work_order]
by_name = {t.name: t for t in tools}
model = get_chat_model().bind_tools(tools)

# What the model is told about each tool (name, description, input schema).
print("TOOL SCHEMAS THE MODEL SEES")
for t in tools:
    print(f"- {t.name}: {t.description.splitlines()[0]}")
    print(f"  args: {list(t.args)}")

messages = [
    HumanMessage(
        content=(
            "Unit 7A: the heating has been off for two days. "
            "Check who is responsible and open a work order."
        )
    )
]

print("\nSTEP 1: the model replies with tool REQUESTS, not results")
ai = model.invoke(messages)
messages.append(ai)
print("content   :", repr(ai.content))
for tc in ai.tool_calls:
    print("tool call :", tc["name"], tc["args"])

print("\nSTEP 2: our code runs the tools and returns the results")
for tc in ai.tool_calls:
    result = by_name[tc["name"]].invoke(tc["args"])
    print(f"ran {tc['name']} -> {result}")
    messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

print("\nSTEP 3: the model reads the results and answers (it may ask for more tools)")
final = model.invoke(messages)
print("content   :", final.content or "(more tool calls requested)")
for tc in final.tool_calls:
    print("tool call :", tc["name"], tc["args"])

print("\nTalking point: if the model requests a tool, nothing has happened yet.")
print("That gap is where validation, approval, and logging belong.")
