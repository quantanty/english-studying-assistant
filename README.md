# English studying assistant

An LLM-based English vocabulary learning assistant that runs as a web app, helping users study new words through interactive AI-powered sessions.

## Objective

Help users learn English vocabulary by defining words and generating quizzes in real time, with full session history stored locally.

## Tech stack

- **Python 3.12**
- **FastAPI:** backend (chat endpoints)
- **PostgresQL:** database for chat sessions, messages, and quizzes
- **Langgraph:** LLM orchestration engine

## Key features

- **Real-time chat sessions:**  `/chat/stream` endpoint streams conversation between user and an AI model; each session is saved in PostgresQL with role (user/assistant), content status, and completion metadata.
- **Word definition & quiz generation:**  the LLM defines new English words from intent strings, generates quizzes (`quiz_tool_node`), and presents word definitions through a structured output pipeline.
- **Intent-driven workflow:**  `Orchestrator` class routes user intents (via IntentClassifier) to planners that select models/configs before invoking LLMs.

## Architecture

| Component | Role |
|---|---|
| `src/api/v1/chatbot.py` | FastAPI endpoints: `/chat/stream`, `/messages/{session_id}`, `/messages` |
| `src/graph/nodes/orchestrator.py` | State machine routing selects model, builds orchestrator messages, handles llama-cpp vs. structured-output paths |
| `src/graph/nodes/planner.py`, `presenter.py`, `quiz_tool_node.py`, `word_retriever.py` | LLM orchestration nodes for word definition and quiz generation |
| `src/services/database.py` | Database access |

### Why this project exists

This is not a production product. It's my personal exercise to practice writing code with Python 3.12, FastAPI, PostgresQL, and Langgraph. I over-engineered it slightly so I can focus on the skill rather than the output.
