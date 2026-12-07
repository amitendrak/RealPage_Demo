# Day 1 Demos: Agentic AI for Developers (OpenAI version)

Eight hands-on demos for Day 1 (Modules 1 to 4). All demos use one running
example, a property-management assistant, with mock tools and fake data, so
nothing real is touched. The agent you see here is the one Day 2 extends and
Day 3 connects to Claude Code components.

LLM provider: **OpenAI** (default model `gpt-4o-mini`).
A Groq version of this project is available as a separate folder.

## Setup (10 minutes, do this the day before)

1. Open this folder in VS Code.
2. Create a virtual environment and install packages:
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and add your key (OPENAI_API_KEY).
4. Check it works: `python check_setup.py`

Never commit `.env`. Use a throwaway key with a spend limit for classes.

## The demos

| # | File | Module | Min | Command |
| --- | --- | --- | --- | --- |
| 1 | `demo01_chatbot_vs_agent.py` | 1 | 15 | `python demo01_chatbot_vs_agent.py` |
| 2 | `demo02_agent_loop_by_hand.py` | 2 | 20 | `python demo02_agent_loop_by_hand.py` |
| 3 | `demo03_pattern_comparison.py` | 2 | 20 | `python demo03_pattern_comparison.py` |
| 4 | `demo04_lcel_chain.py` | 3 | 15 | `python demo04_lcel_chain.py` |
| 5 | `demo05_tool_calling.py` | 3 | 15 | `python demo05_tool_calling.py` |
| 6 | `demo06_langgraph_agent.py` | 4 | 30 | `python demo06_langgraph_agent.py` |
| 7 | `demo07_human_approval.py` | 4 | 30 | `python demo07_human_approval.py` |
| 8 | `demo08_loop_guards.py` | 4 | 20 | `python demo08_loop_guards.py` |

Shared code lives in `common/`: `tools.py` (the mock tools), `llm.py` (the
only file that knows the provider), `loop.py` (a small tool loop), `meter.py`
(counts calls and tokens).

## Facilitator notes per demo

### Demo 1: Chatbot versus agent (Module 1, 15 min)
- **Shows:** the same tenant message handled by one LLM call, then by a tool-using agent.
- **Say:** "The chatbot can only advise. The agent checked the lease and opened a work order."
- **Ask:** "What new risks appear the moment the model can act?" (wrong tool, wrong priority, repeated writes)
- **Note:** this demo uses a helper loop. Tell learners we open that box in Demo 2.

### Demo 2: The agent loop by hand (Module 2, 20 min)
- **Shows:** a raw-API loop: model call, tool request, our code runs the tool, observation, repeat, step cap.
- **Say:** "The model never runs a tool. It asks. Our code runs it and decides when to stop."
- **Do:** change `MAX_STEPS` to 1 and rerun to show the cap stopping the loop.
- **Ask:** "What would you log at each step in production?"

### Demo 3: Pattern comparison (Module 2, 20 min)
- **Shows:** ReAct, plan-and-execute and reflection on the same task, with LLM calls, tokens and time.
- **Say:** "More structure costs more calls. Is it worth it?"
- **Ask:** "Which pattern for a 12-step onboarding workflow? For a customer-facing reply?"
- **Note:** numbers vary between runs. Run it once beforehand so you know the rough range.

### Demo 4: A first LCEL chain (Module 3, 15 min)
- **Shows:** `prompt | model | parser`, then structured output that classifies requests into typed fields.
- **Say:** "A typed object lets code route on `urgency` instead of parsing prose."
- **Do:** add a fifth message of your own and see how it classifies.
- **Ask:** "What happens if the model returns an invalid category?" (the schema rejects it, so add retries)

### Demo 5: Tool calling in LangChain (Module 3, 15 min)
- **Shows:** the model returns tool requests; nothing runs until our code runs it.
- **Say:** "That gap is where validation, approval and logging belong."
- **Ask:** "Where would you put a permission check?"

### Demo 6: Your first LangGraph agent (Module 4, 30 min)
- **Shows:** the same agent as a graph: state, two nodes, a conditional edge, a loop back. Prints a Mermaid diagram.
- **Do:** paste the Mermaid output into mermaid.live and draw the graph live.
- **Say:** "Each step is now a node we can pause, log, branch or replace."
- **Ask:** "Which node would you add first for your own product?"

### Demo 7: Human approval and checkpointing (Module 4, 30 min)
- **Shows:** the graph pauses before `dispatch_vendor`. A manager approves or rejects, and the run resumes from saved state.
- **Run both ways:** `--auto approve` and `--auto reject`, or answer the prompt live.
- **Say:** "The pause is saved state, not a sleeping process. Approval can come hours later from another service."
- **Ask:** "Which of your tools should be behind a gate like this?"
- **Link:** this is the same idea as the approval hook in Day 3 Module 5.
- **Note:** `MemorySaver` keeps state in memory only. In production use a database checkpointer.

### Demo 8: When the loop goes wrong (Module 4, 20 min)
- **Shows:** (A) an endless loop stopped by a recursion limit, (B) a flaky tool whose error goes back to the model, (C) our own step counter escalating to a human.
- **Run parts:** `--part a`, `--part b`, `--part c`.
- **Say:** "A hard limit is a safety net. A budget you control fails gracefully."
- **Ask:** "What should an agent do when it gives up?"
- **Note:** model behaviour varies. In part A a model may sometimes stop early. Rerun if so.
- **Bridge:** limits and escalation are guardrails. Security guardrails and monitoring come on Day 2.

## Suggested 45-minute hands-on (after Demo 8)

Learners add one tool of their own to the Demo 7 graph (for example
`get_rent_balance`), mark it safe or risky, and run a request that uses it.
Deliverable: the new tool, a one-line contract (inputs, outputs, risk tier),
and a captured run.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `OPENAI_API_KEY is not set` | Create `.env` from `.env.example`; run commands from this folder. |
| `ModuleNotFoundError` | Activate the virtual environment and rerun `pip install -r requirements.txt`. |
| Authentication or 401 error | Check the key has no spaces or quotes and is active. |
| Rate limit or 429 | Wait a minute, or lower the number of learners running at once. |
| Model does not call a tool | Rerun once. If it persists, set `OPENAI_MODEL=gpt-4o` in `.env`. |
| Output differs from the notes | Normal. Models are not deterministic. Rehearse once and trim claims. |

## Safety notes

- All tools are mock functions. No real payments, messages or vendors.
- Keys go in `.env`, never in code or screenshots.
- Demo 8 part A intentionally loops until a limit. Keep the recursion limit low.
