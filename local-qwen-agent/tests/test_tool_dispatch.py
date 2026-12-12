"""Tests for model-directed tool dispatch in the local agent harness."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from types import SimpleNamespace

from qwen_agent.agent import Agent
from qwen_agent.config import AGENT_DIR, Settings
from qwen_agent.models import LocalOllama, ModelClient
from qwen_agent.runtime import Runtime
from qwen_agent.research_state import ResearchStateManager
from qwen_agent.task_state import TASK_STATE_SCHEMA
from qwen_agent.tools import ToolDefinition, ToolDispatcher, ToolInterface
from qwen_agent.trace import RunTrace


def response(content: str = "", tool_calls=(), thinking: str = "") -> SimpleNamespace:
    message = SimpleNamespace(content=content, tool_calls=list(tool_calls), role="assistant", thinking=thinking)
    return SimpleNamespace(message=message, model="test-model")


def tool_call(name: str, arguments: dict) -> SimpleNamespace:
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


def settings() -> Settings:
    return Settings(
        workspace_root=AGENT_DIR,
        ollama_model="qwen3:8b",
        ollama_host="http://localhost:11434",
        timezone="Asia/Kolkata",
        max_tool_iterations=4,
        max_history_turns=6,
        max_context_chars=48000,
        max_tool_result_chars=12000,
        verbose=False,
    )


class FakeOllama:
    def __init__(self, answers: list[SimpleNamespace], task_updates: list[dict | str] | None = None) -> None:
        self.answers = iter(answers)
        self.task_updates = iter(task_updates or [])
        self.calls = []
        self.state_calls = []

    @property
    def model_name(self):
        return "fake-model"

    async def chat(self, messages, tools=None, *, think=True, format=None):
        self.state_calls.append({"messages": messages, "tools": tools, "think": think, "format": format})
        state_message = next(message for message in messages if message.get("content", "").startswith("Persistent Task State"))
        prior_state = json.loads(state_message["content"].split("\n", 1)[1])
        user_message = messages[-1]["content"]
        try:
            update = next(self.task_updates)
        except StopIteration:
            starting = prior_state["objective"] is None
            update = {
                "decision": "start" if starting else "continue",
                "objective_update": user_message if starting else "",
                "current_subtask": user_message,
                "constraints": [],
                "confidence": 0.95,
            }
        content = update if isinstance(update, str) else json.dumps(update)
        return SimpleNamespace(message=SimpleNamespace(content=content))

    async def stream_chat(self, messages, tools=None, *, think=True):
        self.calls.append({"messages": messages, "tools": tools, "think": think})
        answer = next(self.answers).message
        if answer.thinking:
            yield SimpleNamespace(message=SimpleNamespace(thinking=answer.thinking, content=None, tool_calls=[]))
        if answer.content:
            midpoint = max(1, len(answer.content) // 2)
            for piece in (answer.content[:midpoint], answer.content[midpoint:]):
                if piece:
                    yield SimpleNamespace(message=SimpleNamespace(thinking=None, content=piece, tool_calls=[]))
        if answer.tool_calls:
            yield SimpleNamespace(message=SimpleNamespace(thinking=None, content=None, tool_calls=answer.tool_calls))


class FakeDispatcher:
    tools = ("web_search", "calculator", "get_current_time")

    def __init__(self) -> None:
        self.calls = []
        self.workspace_access = False

    def workspace_inventory(self):
        return None

    def ollama_tool_definitions(self):
        return [
            {"type": "function", "function": {
                "name": "web_search", "description": "Search the web for useful information.",
                "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
            }},
            {"type": "function", "function": {
                "name": "calculator", "description": "Calculate arithmetic.",
                "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}},
            }},
        ]

    def list_tools(self):
        return [
            ToolDefinition(
                item["function"]["name"],
                item["function"]["description"],
                item["function"]["parameters"],
            )
            for item in self.ollama_tool_definitions()
        ]

    async def dispatch(self, name, arguments):
        self.calls.append((name, arguments))
        return json.dumps({"tool": name, "arguments": arguments, "result": "ok"})


class ResearchFakeDispatcher(FakeDispatcher):
    async def dispatch(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "web_search":
            return json.dumps({"results": [{
                "title": "Candidate source",
                "url": "https://example.test/research",
                "snippet": "Unverified search snippet",
            }]})
        return json.dumps({"tool": name, "arguments": arguments, "result": "ok"})


class WorkspaceFakeDispatcher(FakeDispatcher):
    def __init__(self) -> None:
        super().__init__()
        self.workspace_access = True

    def ollama_tool_definitions(self):
        return super().ollama_tool_definitions() + [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read workspace source.",
                "parameters": {"type": "object", "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                }, "required": ["path"]},
            },
        }, {
            "type": "function",
            "function": {
                "name": "search_files",
                "description": "Search workspace source.",
                "parameters": {"type": "object", "properties": {
                    "query": {"type": "string"},
                }, "required": ["query"]},
            },
        }]

    def list_tools(self):
        return [
            ToolDefinition(
                item["function"]["name"],
                item["function"]["description"],
                item["function"]["parameters"],
            )
            for item in self.ollama_tool_definitions()
        ]

    async def dispatch(self, name, arguments):
        self.calls.append((name, arguments))
        if name == "search_files":
            return json.dumps({"query": arguments.get("query", ""), "matches": [{
                "path": "qwen_agent/agent.py", "line": 90, "text": "self.history.append(messages)",
            }], "truncated": False})
        if name == "read_file":
            return json.dumps({
                "path": arguments["path"],
                "start_line": arguments.get("start_line", 1),
                "end_line": arguments.get("end_line", 3),
                "total_lines": 3,
                "content": "self.history = []\nself.history.append(messages)\nself.history.pop(0)",
            })
        return json.dumps({"tool": name, "arguments": arguments, "result": "ok"})


class ToolDispatchTests(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def task_state_from_call(call):
        message = next(
            message for message in call["messages"]
            if message.get("content", "").startswith("Persistent Task State")
        )
        return json.loads(message["content"].split("\n", 1)[1])

    @staticmethod
    def research_state_from_call(call):
        message = next(
            message for message in call["messages"]
            if message.get("content", "").startswith("Research Evidence State")
        )
        return json.loads(message["content"].split("\n", 1)[1])

    def test_research_results_follow_task_objective(self):
        research = ResearchStateManager()
        research.set_objective("Compare local model options")
        research.record_search("compare model sizes", json.dumps({"results": [{
            "title": "First source", "url": "https://example.test/first", "snippet": "First snippet",
        }]}))
        research.record_search("compare model costs", json.dumps({"results": [{
            "title": "Second source", "url": "https://example.test/second", "snippet": "Second snippet",
        }]}))

        self.assertEqual(research.state.objective, "Compare local model options")
        self.assertEqual(len(research.state.candidate_sources), 2)
        self.assertEqual(
            [item["query"] for item in research.state.candidate_snippets],
            ["compare model sizes", "compare model costs"],
        )

        research.set_objective("Plan a dinner")
        self.assertEqual(research.state.objective, "Plan a dinner")
        self.assertEqual(research.state.candidate_sources, [])
        self.assertEqual(research.state.candidate_snippets, [])

    async def test_agent_keeps_search_results_until_task_objective_changes(self):
        ollama = FakeOllama([
            response(tool_calls=[tool_call("web_search", {"query": "compare local models"})]),
            response("Here is a comparison."),
            response("Here are more details."),
            response("Let's plan dinner."),
        ], task_updates=[
            {"decision": "start", "objective_update": "Compare local model options", "current_subtask": "Compare local model options", "constraints": [], "confidence": 0.95},
            {"decision": "continue", "objective_update": "", "current_subtask": "Compare their context limits", "constraints": [], "confidence": 0.95},
            {"decision": "change", "objective_update": "Plan a dinner", "current_subtask": "Plan a dinner", "constraints": [], "confidence": 0.95},
        ])
        agent = Agent(settings(), ResearchFakeDispatcher(), ollama)

        await agent.ask("Compare local model options.")
        await agent.ask("What are their context limits?")
        await agent.ask("New task: plan a dinner.")

        follow_up_research = self.research_state_from_call(ollama.calls[2])
        new_task_research = self.research_state_from_call(ollama.calls[3])
        self.assertEqual(follow_up_research["objective"], "Compare local model options")
        self.assertEqual(len(follow_up_research["candidate_sources"]), 1)
        self.assertEqual(new_task_research["objective"], "Plan a dinner")
        self.assertEqual(new_task_research["candidate_sources"], [])

    async def test_workspace_answer_with_read_is_evaluated_and_adds_inspected_source(self):
        grounded_answer = "The agent stores turns in self.history, appends each turn, and removes the oldest when needed."
        ollama = FakeOllama([
            response(tool_calls=[tool_call("read_file", {
                "path": "qwen_agent/agent.py", "start_line": 75, "end_line": 98,
            })], thinking="I should inspect the source before answering."),
            response(grounded_answer),
        ])
        dispatcher = WorkspaceFakeDispatcher()
        agent = Agent(settings(), dispatcher, ollama)
        events = []

        result = await agent.ask(
            "How does the agent that we have in place store the historical conversation?",
            on_event=lambda event, text: events.append((event, text)),
        )

        expected_answer = grounded_answer + "\n\nInspected source: qwen_agent/agent.py:L75-L98"
        self.assertEqual(result.answer, expected_answer)
        self.assertEqual([name for name, _ in dispatcher.calls], ["read_file"])
        evidence_record = next(
            item for item in result.trace.tool_evidence if item.tool == "read_file"
        )
        self.assertEqual(evidence_record.source, "qwen_agent/agent.py")
        self.assertTrue(evidence_record.success)
        self.assertEqual(evidence_record.evidence_id, "E1")
        self.assertEqual(evidence_record.content, "self.history = []\nself.history.append(messages)\nself.history.pop(0)")
        self.assertIn(("thinking", "I should inspect the source before answering."), events)
        self.assertIn(("content", expected_answer), events)

    async def test_read_file_returns_requested_inclusive_line_range(self):
        dispatcher = ToolDispatcher(settings(), workspace_access=True)
        source_lines = (AGENT_DIR / "qwen_agent/agent.py").read_text().splitlines()
        history_line = next(
            line_number for line_number, line in enumerate(source_lines, 1)
            if "self.history: list[list[dict[str, Any]]]" in line
        )

        result = json.loads(await dispatcher.dispatch("read_file", {
            "path": "qwen_agent/agent.py",
            "start_line": history_line,
            "end_line": history_line,
        }))

        self.assertEqual(result["start_line"], history_line)
        self.assertEqual(result["end_line"], history_line)
        self.assertEqual(result["total_lines"], len(source_lines))
        self.assertIn("self.history", result["content"])

    async def test_full_file_evidence_gets_normalized_line_range(self):
        trace = RunTrace(model_name="test")
        evidence = trace.record_tool_result("read_file", json.dumps({
            "path": "example.py", "content": "first()\nsecond()\n",
        }))

        self.assertTrue(evidence.success)
        self.assertEqual((evidence.start_line, evidence.end_line), (1, 2))

        empty = trace.record_tool_result("read_file", json.dumps({
            "path": "example.py", "content": "",
        }))
        self.assertIsNone(empty)

    async def test_find_function_or_method_supports_exact_regex_and_close_name(self):
        dispatcher = ToolDispatcher(settings(), workspace_access=True)
        exact = json.loads(await dispatcher.dispatch("find_function_or_method", {
            "path": "qwen_agent/agent.py", "name": "_finish_turn",
        }))
        regex = json.loads(await dispatcher.dispatch("find_function_or_method", {
            "path": "qwen_agent/agent.py", "name": "^(_finish_turn|_requires_workspace_evidence)$",
        }))
        close = json.loads(await dispatcher.dispatch("find_function_or_method", {
            "path": "qwen_agent/agent.py", "name": "_finish_turm",
        }))

        self.assertEqual(exact["matches"][0]["match_type"], "exact")
        self.assertEqual({item["name"] for item in regex["matches"]}, {"_finish_turn", "_requires_workspace_evidence"})
        self.assertFalse(regex["suggestions"])
        self.assertEqual(close["matches"], [])
        self.assertEqual(close["suggestions"][0]["name"], "_finish_turn")
        self.assertEqual(close["suggestions"][0]["match_type"], "suggestion")

    async def test_workspace_answer_fails_closed_without_workspace_access(self):
        ollama = FakeOllama([response("The agent stores this in self._history.")])
        agent = Agent(settings(), FakeDispatcher(), ollama)

        result = await agent.ask("How does the agent that we have in place store the historical conversation?")

        self.assertIn("workspace access wasn't granted", result.answer)
        self.assertEqual(ollama.calls, [])

    async def test_workspace_answer_accepts_uncited_answer_after_source_read(self):
        ollama = FakeOllama([
            response(tool_calls=[tool_call("read_file", {
                "path": "qwen_agent/agent.py", "start_line": 75, "end_line": 98,
            })]),
            response("The code uses self.history and trims older turns when the configured bounds are exceeded."),
        ])
        agent = Agent(settings(), WorkspaceFakeDispatcher(), ollama)

        result = await agent.ask("How does the agent that we have in place store the historical conversation?")

        self.assertEqual(len(ollama.calls), 2)
        self.assertIn("The code uses self.history", result.answer)
        self.assertTrue(result.answer.endswith("Inspected source: qwen_agent/agent.py:L75-L98"))

    async def test_workspace_source_is_kept_in_trace_without_claim_evaluator(self):
        ollama = FakeOllama([
            response(tool_calls=[tool_call("read_file", {
                "path": "qwen_agent/agent.py", "start_line": 75, "end_line": 98,
            })]),
            response("Draft: the code never trims history."),
        ])
        agent = Agent(settings(), WorkspaceFakeDispatcher(), ollama)

        result = await agent.ask("How does the agent that we have in place store the historical conversation?")

        self.assertIn("Draft: the code never trims history.", result.answer)
        evidence_record = next(item for item in result.trace.tool_evidence if item.tool == "read_file")
        self.assertIn("self.history", evidence_record.content)
        self.assertFalse(any(event.kind.value == "claim_evaluation" for event in result.trace.events))
        self.assertEqual(len(ollama.calls), 2)

    async def test_workspace_request_can_answer_after_search_without_read(self):
        ollama = FakeOllama([
            response(tool_calls=[tool_call("search_files", {"query": "self.history"})]),
            response("The search match suggests history is updated by appending each turn."),
        ])
        agent = Agent(settings(), WorkspaceFakeDispatcher(), ollama)

        result = await agent.ask("Where is self.history updated in agent.py?")

        self.assertEqual([name for name, _ in agent.dispatcher.calls], ["search_files"])
        search_record = next(item for item in result.trace.tool_evidence if item.tool == "search_files")
        self.assertEqual(search_record.matches[0]["text"], "self.history.append(messages)")
        self.assertIn("search match suggests", result.answer)

    async def test_large_tool_response_is_truncated_as_valid_json(self):
        agent = Agent(replace(settings(), max_tool_result_chars=500), FakeDispatcher(), FakeOllama([]))
        raw = json.dumps({"path": "large.py", "content": "x" * 2000})

        bounded = agent.runtime._tool_result_for_model(raw)
        payload = json.loads(bounded)

        self.assertLessEqual(len(bounded), 500)
        self.assertTrue(payload["content_truncated"])
        self.assertIn("content truncated", payload["content"])

    async def test_model_tool_runtime_emits_serializable_execution_trace(self):
        model = FakeOllama([
            response(tool_calls=[tool_call("calculator", {"expression": "6 * 7"})]),
            response("The result is 42."),
        ])
        agent = Agent(settings(), FakeDispatcher(), model)

        result = await agent.ask("What is 6 times 7?")

        self.assertIsInstance(model, ModelClient)
        self.assertIsNotNone(result.trace)
        kinds = [event.kind.value for event in result.trace.events]
        self.assertEqual(kinds[0], "run_started")
        self.assertIn("model_request", kinds)
        self.assertIn("model_response", kinds)
        self.assertIn("tool_call", kinds)
        self.assertIn("tool_result", kinds)
        tool_call_event = next(event for event in result.trace.events if event.kind.value == "tool_call")
        self.assertEqual(tool_call_event.data["arguments"], {"expression": "6 * 7"})
        self.assertEqual(kinds[-1], "run_finished")
        self.assertEqual(result.trace.events[-1].data["status"], "completed")
        self.assertEqual(result.trace.to_dict()["model_name"], "fake-model")
        json.dumps(result.trace.to_dict())
        argument_trace = RunTrace(model_name="test")
        argument_trace.record_tool_call("edit_file", {
            "path": "notes.txt", "content": "private text",
        })
        redacted = argument_trace.events[-1].data["arguments"]
        self.assertEqual(redacted["path"], "notes.txt")
        self.assertTrue(redacted["content"]["redacted"])

    async def test_workspace_inventory_is_recorded_as_trace_evidence(self):
        trace = RunTrace(model_name="test")
        record = trace.record_workspace_inventory({
            "root": "/workspace",
            "pattern": "**/*",
            "files": ["project/agent.py"],
            "directories": ["project"],
            "truncated": False,
        })

        self.assertEqual(record.evidence_type, "workspace_inventory")
        self.assertEqual(trace.tool_evidence[0].files, ["project/agent.py"])
        self.assertEqual(trace.events[-1].kind.value, "tool_evidence")

    async def test_builtin_dispatcher_implements_shared_tool_interface(self):
        dispatcher = ToolDispatcher(settings(), workspace_access=True)

        self.assertIsInstance(dispatcher, ToolInterface)
        self.assertIn("read_file", dispatcher.tools)
        self.assertEqual(dispatcher.list_tools()[0].name, "web_search")
        self.assertEqual(dispatcher.ollama_tool_definitions()[0]["function"]["name"], "web_search")

    async def test_ollama_adapter_formats_provider_neutral_tools(self):
        definition = ToolDefinition(
            "lookup", "Look up a record.",
            {"type": "object", "properties": {"key": {"type": "string"}}},
        )

        self.assertEqual(LocalOllama._format_tools([definition]), [{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a record.",
                "parameters": {"type": "object", "properties": {"key": {"type": "string"}}},
            },
        }])

    async def test_initial_task_state_is_separate_and_sent_to_ollama(self):
        ollama = FakeOllama([response("I will build it.")], task_updates=[{
            "decision": "start", "objective_update": "Build a parser.",
            "current_subtask": "Build a parser.", "constraints": ["Do not add dependencies."], "confidence": 0.95,
        }])
        agent = Agent(settings(), FakeDispatcher(), ollama)

        await agent.ask("Build a parser. Do not add dependencies.")

        state = self.task_state_from_call(ollama.calls[0])
        self.assertEqual(state["objective"], "Build a parser.")
        self.assertEqual(state["current_subtask"], state["objective"])
        self.assertEqual(state["constraints"], ["Do not add dependencies."])
        self.assertFalse(any("Persistent Task State" in str(message) for turn in agent.history for message in turn))

    async def test_invalid_task_state_stops_turn_with_retry_response(self):
        ollama = FakeOllama([response("This generation response must not be used.")], task_updates=["not valid JSON"])
        agent = Agent(settings(), FakeDispatcher(), ollama)
        events = []

        result = await agent.ask("Build a parser.", on_event=lambda event, text: events.append((event, text)))

        self.assertEqual(
            result.answer,
            "I couldn't update the conversation state because an error occurred. Please try again.",
        )
        self.assertIsNone(agent.task_state_manager.state)
        self.assertEqual(ollama.calls, [])
        self.assertIn(("content", result.answer), events)
        self.assertEqual(result.trace.events[-1].data["status"], "error")

    async def test_follow_up_preserves_objective_and_updates_subtask(self):
        ollama = FakeOllama([response("Starting."), response("Validation added.")], task_updates=[
            {"decision": "start", "objective_update": "Build a parser.", "current_subtask": "Build a parser.", "constraints": [], "confidence": 0.95},
            {"decision": "continue", "objective_update": "", "current_subtask": "Now add input validation.", "constraints": [], "confidence": 0.95},
        ])
        agent = Agent(settings(), FakeDispatcher(), ollama)

        await agent.ask("Build a parser.")
        await agent.ask("Now add input validation.")

        state = self.task_state_from_call(ollama.calls[-1])
        self.assertEqual(state["objective"], "Build a parser.")
        self.assertEqual(state["current_subtask"], "Now add input validation.")

    async def test_complete_constraint_list_preserves_and_revokes_constraints(self):
        constraint = "Do not add dependencies."
        ollama = FakeOllama([response("Starting."), response("Continuing."), response("Updated.")], task_updates=[
            {"decision": "start", "objective_update": "Build a parser.", "current_subtask": "Build a parser.", "constraints": [constraint], "confidence": 0.95},
            {"decision": "continue", "objective_update": "", "current_subtask": "Add input validation.", "constraints": [constraint], "confidence": 0.95},
            {"decision": "continue", "objective_update": "", "current_subtask": "Dependencies are now allowed.", "constraints": [], "confidence": 0.95},
        ])
        agent = Agent(settings(), FakeDispatcher(), ollama)

        await agent.ask("Build a parser. Do not add dependencies.")
        await agent.ask("Add input validation.")
        await agent.ask("You can add dependencies now.")

        preserved_state = self.task_state_from_call(ollama.calls[1])
        self.assertEqual(preserved_state["constraints"], [constraint])
        state = self.task_state_from_call(ollama.calls[-1])
        self.assertEqual(state["constraints"], [])
        self.assertEqual(agent.task_state_manager.state.constraints, [])
        self.assertNotIn("status", state)
        self.assertEqual(
            set(TASK_STATE_SCHEMA["properties"]),
            {"decision", "objective_update", "current_subtask", "constraints", "confidence"},
        )

    async def test_task_state_survives_history_trimming(self):
        ollama = FakeOllama([response("One."), response("Two."), response("Three.")], task_updates=[
            {"decision": "start", "objective_update": "Build a parser.", "current_subtask": "Build a parser.", "constraints": [], "confidence": 0.95},
            {"decision": "continue", "objective_update": "", "current_subtask": "Add validation.", "constraints": [], "confidence": 0.95},
            {"decision": "continue", "objective_update": "", "current_subtask": "Add error messages.", "constraints": [], "confidence": 0.95},
        ])
        agent = Agent(replace(settings(), max_history_turns=1), FakeDispatcher(), ollama)

        await agent.ask("Build a parser.")
        await agent.ask("Add validation.")
        await agent.ask("Add error messages.")

        self.assertEqual(len(agent.history), 1)
        state = self.task_state_from_call(ollama.calls[-1])
        self.assertEqual(state["objective"], "Build a parser.")
        self.assertEqual(state["current_subtask"], "Add error messages.")

    async def test_explicit_task_change_replaces_objective(self):
        ollama = FakeOllama([response("Starting."), response("CLI started.")], task_updates=[
            {"decision": "start", "objective_update": "Build a parser.", "current_subtask": "Build a parser.", "constraints": [], "confidence": 0.95},
            {"decision": "change", "objective_update": "Build a CLI instead.", "current_subtask": "Build a CLI instead.", "constraints": [], "confidence": 0.95},
        ])
        agent = Agent(settings(), FakeDispatcher(), ollama)

        await agent.ask("Build a parser.")
        await agent.ask("Forget that, let's build a CLI instead.")

        state = self.task_state_from_call(ollama.calls[-1])
        self.assertEqual(state["objective"], "Build a CLI instead.")
        self.assertEqual(state["current_subtask"], state["objective"])

    async def test_uncertain_update_preserves_existing_task_state(self):
        ollama = FakeOllama([response("Starting."), response("Continuing." )], task_updates=[
            {"decision": "start", "objective_update": "Build a parser.", "current_subtask": "Build a parser.", "constraints": [], "confidence": 0.95},
            {"decision": "uncertain", "objective_update": "Replace it with a CLI.", "current_subtask": "Unclear follow-up.", "constraints": [], "confidence": 0.45},
        ])
        agent = Agent(settings(), FakeDispatcher(), ollama)

        await agent.ask("Build a parser.")
        await agent.ask("Maybe the command-line thing?")

        state = self.task_state_from_call(ollama.calls[-1])
        self.assertEqual(state["objective"], "Build a parser.")
        self.assertEqual(state["current_subtask"], "Build a parser.")

    async def test_qwen_selects_and_dispatches_multiple_tools(self):
        ollama = FakeOllama([
            response(tool_calls=[
                tool_call("web_search", {"query": "Kafka replication"}),
                tool_call("calculator", {"expression": "20 + 22"}),
            ], thinking="I need current details and a calculation."),
            response("Kafka copies records between brokers; 20 + 22 = 42."),
        ])
        dispatcher = FakeDispatcher()
        agent = Agent(settings(), dispatcher, ollama)
        events = []

        result = await agent.ask(
            "Explain Kafka replication and calculate 20 + 22.",
            on_event=lambda event, text: events.append((event, text)),
        )

        self.assertEqual(result.called_tools, ["web_search", "calculator"])
        self.assertEqual([name for name, _ in dispatcher.calls], ["web_search", "calculator"])
        self.assertIn("Search the web", " ".join(tool.description for tool in ollama.calls[0]["tools"]))
        self.assertTrue(all(
            any(message.get("content", "").startswith("Persistent Task State") for message in call["messages"])
            for call in ollama.calls
        ))
        self.assertEqual(len(ollama.state_calls), 1)
        self.assertEqual(ollama.state_calls[0]["format"], TASK_STATE_SCHEMA)
        self.assertTrue(any(
            message.get("role") == "tool" and message.get("tool_name") == "web_search"
            for message in ollama.calls[1]["messages"]
        ))
        self.assertIn("42", result.answer)
        self.assertIn(("thinking", "I need current details and a calculation."), events)
        self.assertTrue(any(event == "content" for event, _ in events))

    async def test_qwen_can_answer_without_calling_a_tool(self):
        ollama = FakeOllama([response("A mutex is a lock for shared state.")])
        dispatcher = FakeDispatcher()
        agent = Agent(settings(), dispatcher, ollama)

        result = await agent.ask("What is a mutex?")

        self.assertEqual(result.called_tools, [])
        self.assertEqual(dispatcher.calls, [])
        self.assertIn("mutex", result.answer.lower())

    async def test_custom_registered_tool_is_advertised_and_dispatched(self):
        dispatcher = ToolDispatcher(settings())

        async def lookup(arguments):
            return {"lookup": arguments["term"]}

        dispatcher.register_tool(
            name="lookup",
            description="Look up an item by its term.",
            parameters={"type": "object", "properties": {"term": {"type": "string"}}, "required": ["term"]},
            handler=lookup,
        )

        definitions = dispatcher.ollama_tool_definitions()
        lookup_definition = next(item for item in definitions if item["function"]["name"] == "lookup")
        result = await dispatcher.dispatch("lookup", {"term": "sample"})

        self.assertEqual(lookup_definition["function"]["description"], "Look up an item by its term.")
        self.assertEqual(json.loads(result), {"lookup": "sample"})


if __name__ == "__main__":
    unittest.main()
