"""Demo 4: A first LCEL chain (Module 3).

Part 1: prompt | model | parser, the pipe that gives LCEL its name.
Part 2: the same idea, but the output is a typed object, not free text.

Run:  python demo04_lcel_chain.py
"""
from typing import Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from common.llm import get_chat_model

model = get_chat_model()

# --- Part 1: the pipe -------------------------------------------------------
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a property-management assistant. Be brief."),
        ("human", "Summarise this tenant message in one sentence: {message}"),
    ]
)
chain = prompt | model | StrOutputParser()

print("PART 1: prompt | model | parser")
print(chain.invoke({"message": "The heating in 7A has been off for two days and it's freezing."}))


# --- Part 2: structured output ---------------------------------------------
class MaintenanceRequest(BaseModel):
    category: Literal["plumbing", "electrical", "hvac", "appliance", "pest", "other"]
    urgency: Literal["low", "normal", "urgent", "emergency"]
    summary: str = Field(description="One short sentence")
    needs_vendor: bool = Field(description="True if a tradesperson is required")


classify_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Classify tenant maintenance messages. Flooding, gas smell, fire, or no "
            "heat in winter are emergencies.",
        ),
        ("human", "{message}"),
    ]
)
classifier = classify_prompt | model.with_structured_output(MaintenanceRequest, method="function_calling")

messages = [
    {"message": "There's water pouring through my bathroom ceiling right now!"},
    {"message": "One of the hallway bulbs is flickering, no rush."},
    {"message": "I can smell gas near the stove."},
    {"message": "The dishwasher in 2C makes a loud noise during the rinse cycle."},
]

print("\nPART 2: structured output, run as a batch")
for msg, result in zip(messages, classifier.batch(messages)):
    print(f"\n> {msg['message']}")
    print(f"  {result.model_dump()}")

print("\nTalking point: the output is a Python object we can route on")
print("(if result.urgency == 'emergency': ...). That is what makes it agent-ready.")
