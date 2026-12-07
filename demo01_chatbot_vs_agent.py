"""Demo 1: Chatbot versus agent (Module 1).

The same tenant message is handled twice:
  A) as a single LLM call (a chatbot), and
  B) as an agent that can look things up and take action with tools.

Run:  python demo01_chatbot_vs_agent.py
"""
from langchain_core.messages import HumanMessage, SystemMessage

from common.llm import get_chat_model
from common.loop import run_tool_loop
from common.tools import create_work_order, lookup_lease

MESSAGE = (
    "Hi, this is Priya in unit 4B. The kitchen sink has been leaking since last "
    "night and water is starting to reach the floor. Can someone sort this out?"
)

model = get_chat_model()

print("=" * 70)
print("A) CHATBOT: one LLM call, no tools")
print("=" * 70)
print(model.invoke(MESSAGE).content)

print()
print("=" * 70)
print("B) AGENT: the model can use tools and decide what to do next")
print("=" * 70)
messages = [
    SystemMessage(
        content=(
            "You are a property-management assistant. Use your tools to check the "
            "lease and create a work order, then reply briefly to the tenant. "
            "Say which work order number you created."
        )
    ),
    HumanMessage(content=MESSAGE),
]
answer, _ = run_tool_loop(model, [lookup_lease, create_work_order], messages)
print("\nFinal reply to tenant:\n" + answer)

print()
print("Talking point: the chatbot could only advise. The agent checked the lease,")
print("chose a priority, and changed the world by creating a work order.")
