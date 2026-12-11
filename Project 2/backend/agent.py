"""LangGraph-style ReAct loop kept provider-neutral for easier testing."""

import inspect
import json
import re
from backend.tools import TOOLS

SESSION_SCOPED_TOOLS = {"save_note", "get_notes"}


def describe_tools() -> str:
    lines = []
    for name, function in TOOLS.items():
        parameters = [p for p in inspect.signature(function).parameters if p != "session_id"]
        lines.append(f"- {name}({', '.join(parameters)}): {inspect.getdoc(function) or 'no description'}")
    return "\n".join(lines)


SYSTEM = (
    "You are an autonomous agent with these tools:\n" + describe_tools() + "\n\n"
    'To use a tool, reply with ONLY a JSON object: {"tool": "<name>", "arguments": {...}}. '
    "You will then receive 'Tool result: ...'. Call one tool per reply. "
    "When you have the final answer, reply in plain text without JSON."
)


def parse_command(output: str):
    """Return the first tool-call dict in the reply, or None for a plain final answer."""
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", output.strip())
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            command, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(command, dict) and "tool" in command:
            return command
    try:
        command = json.loads(text)
    except json.JSONDecodeError:
        return None
    return command if isinstance(command, dict) else None


class AutonomousAgent:
    def __init__(self, llm, max_iterations: int = 15):
        self.llm = llm
        self.max_iterations = max_iterations

    def run(
        self,
        query: str,
        session_id: str = "default",
        on_event=None,
        history: list[dict] | None = None,
    ) -> dict:
        messages = list(history or []) + [{"role": "user", "content": query}]
        calls = []

        for iteration in range(1, self.max_iterations + 1):
            output = self.llm(SYSTEM, messages)
            if isinstance(output, str):
                command = parse_command(output)
                if command is None:
                    return {"answer": output, "tool_calls": calls, "iterations": iteration}
            else:
                command = output

            if "tool" not in command:
                return {
                    "answer": command.get("answer", str(command)),
                    "tool_calls": calls,
                    "iterations": iteration,
                }

            name = command["tool"]
            raw_args = command.get("arguments")
            arguments = dict(raw_args) if isinstance(raw_args, dict) else {}

            if name in SESSION_SCOPED_TOOLS:
                arguments["session_id"] = session_id

            if name not in TOOLS:
                result = f"Unknown tool: {name}"
            else:
                try:
                    result = TOOLS[name](**arguments)
                except Exception as exc:
                    result = f"Tool execution error ({type(exc).__name__}): {exc}"

            calls.append({"tool": name, "input": arguments, "result": result})
            if on_event:
                on_event(calls[-1])

            messages.extend(
                [
                    {"role": "assistant", "content": output if isinstance(output, str) else json.dumps(output)},
                    {"role": "user", "content": f"Tool result: {result}"},
                ]
            )

        return {"answer": "Iteration limit reached.", "tool_calls": calls, "iterations": self.max_iterations}