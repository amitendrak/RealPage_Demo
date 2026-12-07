"""Demo 3: Pattern comparison (Module 2).

One task, three patterns: ReAct, plan-and-execute, and reflection.
We compare LLM calls, tokens, and time, then read each answer.

Run:  python demo03_pattern_comparison.py
"""
from typing import List

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from common.llm import get_chat_model
from common.loop import run_tool_loop
from common.meter import Meter
from common.tools import SAFE_TOOLS

TASK = (
    "Tenant in unit 4B reports a burst pipe flooding the bathroom. Check the lease "
    "to see who is responsible, create a work order with the right priority, and "
    "write a short reply to the tenant that includes the work order number."
)
SYSTEM = SystemMessage(content="You are a careful property-management assistant.")

model = get_chat_model()
results = {}


# 1) ReAct: think, act, observe, repeat. One flexible loop.
def react():
    m = Meter()
    answer, _ = run_tool_loop(
        model, SAFE_TOOLS, [SYSTEM, HumanMessage(content=TASK)], meter=m, verbose=False
    )
    return answer, m


# 2) Plan-and-execute: make a plan first, then carry out each step.
class Plan(BaseModel):
    steps: List[str] = Field(description="2 to 4 short, ordered steps")


def plan_and_execute():
    m = Meter()
    planner = model.with_structured_output(Plan, include_raw=True, method="function_calling")
    plan = m.call(
        planner,
        [SYSTEM, HumanMessage(content=f"Break this task into steps:\n{TASK}")],
    )["parsed"]
    notes, last = [], ""
    for i, step in enumerate(plan.steps, 1):
        prompt = (
            f"Overall task: {TASK}\n\nProgress so far:\n" + "\n".join(notes)
            + f"\n\nNow do ONLY this step: {step}\nIf it is the last step, give the "
            "final tenant reply."
        )
        last, _ = run_tool_loop(
            model, SAFE_TOOLS, [SYSTEM, HumanMessage(content=prompt)],
            max_steps=4, meter=m, verbose=False,
        )
        notes.append(f"Step {i} ({step}): {last}")
    return last, m, plan.steps


# 3) Reflection: draft, critique, revise.
def reflection():
    m = Meter()
    draft, _ = run_tool_loop(
        model, SAFE_TOOLS, [SYSTEM, HumanMessage(content=TASK)], meter=m, verbose=False
    )
    critique = m.call(
        model,
        [
            SYSTEM,
            HumanMessage(
                content=(
                    "Critique this tenant reply in 3 bullets. Check tone, accuracy "
                    f"against the lease, and whether the next steps are clear.\n\n{draft}"
                )
            ),
        ],
    ).content
    final = m.call(
        model,
        [
            SYSTEM,
            HumanMessage(
                content=f"Rewrite the reply using this critique.\n\nReply:\n{draft}\n\nCritique:\n{critique}"
            ),
        ],
    ).content
    return final, m


for name, fn in [("ReAct", react), ("Plan-and-execute", plan_and_execute), ("Reflection", reflection)]:
    print(f"\nRunning {name} ...")
    out = fn()
    answer, meter = out[0], out[1]
    results[name] = (answer, meter, out[2] if len(out) > 2 else None)

print("\n" + "=" * 70)
print(f"{'Pattern':<20}{'LLM calls':>10}{'Tokens':>10}{'Seconds':>10}")
print("-" * 50)
for name, (_, meter, _) in results.items():
    print(f"{name:<20}{meter.calls:>10}{meter.tokens:>10}{meter.seconds:>10}")

for name, (answer, _, steps) in results.items():
    print("\n" + "=" * 70)
    print(name)
    if steps:
        print("Plan:", steps)
    print(answer)

print("\nTalking point: more structure costs more calls. Ask the room when the extra")
print("cost is worth it (plan: long tasks; reflection: customer-facing text).")
