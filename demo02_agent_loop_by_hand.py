"""Demo 2: The agent loop by hand (Module 2, loop engineering).

No LangChain, no LangGraph. Just the raw API and a while-style loop so every
moving part is visible: model call, tool request, tool run, observation,
repeat, and a hard step cap.

Run:  python demo02_agent_loop_by_hand.py
"""
import json

from langchain_core.utils.function_calling import convert_to_openai_tool

from common.llm import MODEL, get_raw_client
from common.tools import create_work_order, lookup_lease

MAX_STEPS = 6  # the loop guard: an agent must never run forever

TOOLS = [lookup_lease, create_work_order]
TOOL_SCHEMAS = [convert_to_openai_tool(t) for t in TOOLS]   # what the model sees
REGISTRY = {t.name: t for t in TOOLS}                        # what we can run

client = get_raw_client()

messages = [
    {
        "role": "system",
        "content": (
            "You are a property-management assistant. Check the lease, create a "
            "work order with the right priority, then reply to the tenant in two "
            "sentences. Mention the work order number."
        ),
    },
    {
        "role": "user",
        "content": "Unit 4B here. The ceiling in my bathroom is dripping water.",
    },
]

for step in range(1, MAX_STEPS + 1):
    print(f"\n--- Step {step}: call the model ---")
    response = client.chat.completions.create(
        model=MODEL, messages=messages, tools=TOOL_SCHEMAS
    )
    msg = response.choices[0].message

    # Keep the model's turn in the history so it can see what it asked for.
    assistant_turn = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        assistant_turn["tool_calls"] = [
            {
                "id": c.id,
                "type": "function",
                "function": {"name": c.function.name, "arguments": c.function.arguments},
            }
            for c in msg.tool_calls
        ]
    messages.append(assistant_turn)

    if not msg.tool_calls:
        print("Model gave a final answer (no tool requested):")
        print(msg.content)
        break

    for call in msg.tool_calls:
        args = json.loads(call.function.arguments)
        print(f"ACTION      : {call.function.name}({args})")
        try:
            observation = REGISTRY[call.function.name].invoke(args)
        except Exception as exc:
            observation = f"ERROR: {exc}"
        print(f"OBSERVATION : {observation}")
        messages.append(
            {"role": "tool", "tool_call_id": call.id, "content": str(observation)}
        )
else:
    print(f"\nStopped: hit the {MAX_STEPS}-step cap without a final answer.")

print("\nTalking point: the model never ran a tool. It only asked. Our code ran it,")
print("fed the result back, and decided when to stop. That is the whole agent loop.")
