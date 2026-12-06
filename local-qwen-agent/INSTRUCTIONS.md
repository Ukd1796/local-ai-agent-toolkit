# Local Qwen Agent: Project Guide

This document describes the current design, setup, and operating limits of the Local Qwen Agent. It is written for users and contributors evaluating the project as an open-source codebase.

> **Project status:** prototype. Workspace claim checking is model-assisted and has not been established as a correctness guarantee. Web search results are not fetched and claim-checked against their original pages.

## What it does

The project is an interactive Python assistant that uses an Ollama-hosted Qwen model and a set of local tools. The model selects tools from their descriptions; the Python agent dispatches those calls, returns bounded results to the model, and assembles the final turn.

Available capabilities include:

- Web search through the Tavily Search API.
- Current date and time for a requested IANA timezone.
- Arithmetic through a restricted calculator.
- Optional workspace listing, file reading, literal search, function lookup, file creation, and focused edits.
- In-memory conversation history and compact task state during a session.
- A structured, model-based claim review for answers that have successfully read workspace source.

The agent does not provide a shell or arbitrary command execution tool.

## Architecture

```mermaid
flowchart TD
    U[User prompt] --> A[Agent.ask]
    A --> T[Task state update]
    A --> C[Ollama chat with tool definitions]
    C -->|tool call| D[ToolDispatcher]
    D --> W[Workspace tools]
    D --> R[Tavily search, calculator, or clock]
    W --> E[Tool evidence trace]
    R --> S[Candidate research state or tool result]
    E --> C
    C -->|draft answer| F[Agent._finish_turn]
    F -->|read_file source available| V[Structured claim evaluator]
    V --> F
    F --> O[TurnResult and CLI output]
```

### Request lifecycle

1. `TaskStateManager` asks the configured model for a structured update to the current objective, subtask, constraints, and status. This state is held in memory.
2. The agent prepares the system prompt, task state, recent conversation, and—when granted—fresh workspace inventory.
3. Ollama streams a response. The response can contain text, a `Thinking:` channel, or tool calls.
4. `ToolDispatcher` checks tool access and routes each call to its handler. Tool responses are bounded before being sent back to the model. Oversized file responses remain valid JSON and are marked with `content_truncated`.
5. Workspace requests require a successful source read before a substantive answer can be finalized. Search matches help locate relevant lines; they are not treated as proof of surrounding behavior. If the model tries to answer after searching but before reading, the agent asks it to continue inspection.
6. When a successful `read_file` result exists, `_finish_turn` invokes a structured claim-evaluation call against the source text. The evaluator returns a revised answer and per-claim statuses. The answer includes the inspected path and line range, and the returned `TurnResult` includes tool results, evidence, and claim evaluations.

The claim evaluator uses the same configured Ollama model as the assistant. It is another model judgment, not a deterministic proof checker. Its output can be wrong even when it follows the requested schema.

## Requirements

- Python 3.11 or newer.
- Ollama installed and running.
- A Qwen model installed in Ollama that supports tool calling and structured JSON output. The default is `qwen3:8b`.
- A Tavily API key for web search. Workspace tools, calculator, and clock do not require it.
- `uv` is recommended; a standard Python virtual environment also works.

## Installation and configuration

Run commands from the `local-qwen-agent` directory:

```bash
uv venv
uv pip install --python .venv/bin/python -e .
cp .env.example .env
```

With Python's built-in virtual environment and pip instead:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
cp .env.example .env
```

Set your Tavily key and adjust settings in `.env`:

```dotenv
TAVILY_API_KEY=your-tavily-api-key
OLLAMA_MODEL=qwen3:8b
OLLAMA_HOST=http://localhost:11434
USER_TIMEZONE=Asia/Kolkata
WORKSPACE_ROOT=..
MAX_TOOL_ITERATIONS=5
MAX_HISTORY_TURNS=6
MAX_CONTEXT_CHARS=48000
MAX_TOOL_RESULT_CHARS=12000
VERBOSE=false
```

The `.env` file is ignored by Git. Do not commit API keys or other credentials. `WORKSPACE_ROOT` is resolved relative to the `local-qwen-agent` directory unless it is an absolute path. The default (`..`) points to the parent directory, making sibling project folders available if workspace access is granted.

| Setting | Default | Purpose |
| --- | --- | --- |
| `TAVILY_API_KEY` | empty | Tavily credential; required only for web search. |
| `OLLAMA_MODEL` | `qwen3:8b` | Model name already installed in Ollama. |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama API endpoint. |
| `USER_TIMEZONE` | `Asia/Kolkata` | Default timezone for the clock tool. |
| `WORKSPACE_ROOT` | `..` | Root directory available to workspace tools. |
| `MAX_TOOL_ITERATIONS` | `5` | Maximum model tool-call rounds per request; allowed range is 1–20. |
| `MAX_HISTORY_TURNS` | `6` | Number of recent turns retained in memory; allowed range is 1–50. |
| `MAX_CONTEXT_CHARS` | `48000` | Context-size budget used by the agent. |
| `MAX_TOOL_RESULT_CHARS` | `12000` | Maximum characters sent for each tool result. |
| `VERBOSE` | `false` | Enables debug-level task-state logging when true. |

## Run

Pull the configured model once, then start the interactive CLI:

```bash
ollama pull qwen3:8b
.venv/bin/python -m qwen_agent
```

The CLI asks whether to grant workspace access for that session. Without access, local file tools are unavailable. With access, the agent can list, read, search, create, and edit files within the configured root. It is instructed to make file changes only when asked.

Interactive commands:

- `/reset` clears conversation, task, and research state for the session.
- `/context` prints the latest request's approximate context breakdown.
- `/exit` or `/quit` ends the session.

The CLI may display model-generated `Thinking:` content. Treat it as generated text, not as a reliable audit log of tool calls or factual reasoning. The explicit `[tool]` events and returned answer are better indicators of what the harness did.

## Tools

| Tool | Behavior and boundaries |
| --- | --- |
| `web_search` | Searches Tavily for up to five results by default; returns titles, snippets, URLs, and publication dates. Search results remain candidate sources. The project does not fetch result pages or evaluate web claims against page text. |
| `get_current_time` | Returns local time for a valid IANA timezone. |
| `calculator` | Evaluates numeric arithmetic with a restricted AST; it does not evaluate arbitrary Python. |
| `list_files` | Lists workspace paths. Inventory is bounded; paths alone do not establish file contents. |
| `search_files` | Case-insensitive literal text search. Returns matching path, line, and a bounded excerpt; results are locators. |
| `find_function_or_method` | In one Python file, finds exact names, regex matches, or close-name suggestions. Suggestions are candidates, not confirmed matches. It does not search call sites or edit files. |
| `read_file` | Reads a UTF-8 file or an inclusive 1-based line range. Files over 256 KB are rejected. |
| `write_file` | Creates or replaces a workspace file when selected by the model after an explicit user request. |
| `edit_file` | Replaces one exact text block in an existing workspace file; the old text must match exactly once. |

Workspace path checks reject absolute paths, `..`, symlinks, excluded dependency/build directories, and `.env` secrets. The filesystem tools skip common generated directories and bound file listing and search operations.

## Data and permissions

- Workspace access is requested at startup and applies to the current session. The filesystem tools confine paths to `WORKSPACE_ROOT`; they do not provide shell access.
- Prompts and tool results are sent to the Ollama API at `OLLAMA_HOST`. The default host is local (`http://localhost:11434`), but a custom host may be remote. Treat workspace text accordingly.
- Web search sends the search query to Tavily over HTTPS. The API key is read from the environment or `.env` and is not printed by the client.
- The agent keeps conversation, task, and research state in process memory. `/reset` clears it; the state is not persisted by the agent across restarts.
- `write_file` and `edit_file` can change files under the workspace root. The agent is instructed to use them only for explicit change requests; review any proposed file changes.

## Evidence and answer checking

The agent distinguishes between a result that helps locate evidence and text that can support a claim:

- `list_files` provides paths only.
- `search_files` provides matching lines as locators; the agent should read relevant source before explaining behavior.
- `read_file` provides the source text used by the workspace claim evaluator.
- `web_search` provides candidate snippets and source metadata only. A snippet is not treated as a page that has been fetched and verified.

For workspace answers, the agent retains the full `read_file` result in its evidence trace for claim evaluation. The copy sent to the conversational model may be shortened to `MAX_TOOL_RESULT_CHARS`; when that happens, the JSON includes `content_truncated: true` and the prompt directs the model to read a narrower line range. The evaluator receives the full returned source text, subject to the file-size limit.

The evaluator produces `supported`, `contradicted`, or `insufficient_evidence` statuses and a grounded answer. This is intended as a guardrail against unsupported workspace claims, not a guarantee of correctness, security review, or test validation. The interactive CLI currently prints the final answer, not the full `TurnResult` or claim-evaluation records.

## Project layout

```text
qwen_agent/
  agent.py                 Conversation/tool loop and workspace claim review
  task_state.py            Structured in-memory task-state updates
  research_state.py        Candidate web-search state
  ollama_client.py         Async Ollama client wrapper
  config.py                Environment-backed settings
  tools/
    dispatcher.py          Tool registration and routing
    filesystem.py          Workspace-scoped file operations
    tavily_api.py          Direct Tavily Search API client
examples/                   Examples and live smoke check
tests/                      Automated unit tests
```

## Development and checks

Run the automated tests from this directory:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

The tests use fake model and dispatcher implementations for deterministic agent-flow checks. They do not measure real-model claim-evaluation accuracy. The live smoke check exercises Ollama and Tavily and makes network requests:

```bash
.venv/bin/python -m examples.smoke_test
```

Direct Tavily examples are available in `examples/tavily_example.py` and `examples/research_examples.py`.

## Current limitations and release notes

- Workspace claim evaluation is model-based and needs live-model evaluation against representative examples before reliability claims are made.
- Web search results are not fetched, so web claims do not pass through the workspace claim evaluator.
- The CLI does not present claim statuses or a browsable evidence report to the user.
- No license file is currently included. Choose and add a license before publishing if you want to define how others may use, modify, or redistribute the project.
- Review repository contents, credentials, dependency choices, and supported platforms before making a public release. `.env` is ignored locally, but contributors should still verify what is staged before pushing.

## Extending the tools

Register a handler with `ToolDispatcher.register_tool(...)` in `qwen_agent/tools/dispatcher.py`, including its description, JSON parameter schema, handler, and whether it requires workspace access. Add tests for tool routing and for how its results should be represented in evidence. Keep unverified search results distinct from source text that has actually been read.
