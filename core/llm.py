"""LLM factory: `get_llm("<model id>")` returns a LangChain chat model.

At the hackathon this function returns a model served by the STACKIT proxy.
Locally there is no API key, so the model here wraps the Claude Code command
line (`claude -p`), which runs on the Claude subscription you are logged in
with. One model call = one short-lived `claude` process.

Claude Code is used as a plain text-in / JSON-out model: its own tools,
settings and project instructions are switched off. Two LangChain features are
emulated on top of its `--json-schema` option:

* structured output: the Pydantic schema is passed as the JSON schema;
* tool calling: the model answers with a JSON envelope
  `{"tool_calls": [...], "answer": "..."}` that is turned into the
  `AIMessage.tool_calls` LangChain and LangGraph expect.
"""

import glob
import json
import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel

import config


def find_claude_binary() -> str:
    """Locate the Claude Code executable: $CLAUDE_BIN, PATH, then the VS Code extension."""
    if os.environ.get("CLAUDE_BIN"):
        return os.environ["CLAUDE_BIN"]
    on_path = shutil.which("claude")
    if on_path:
        return on_path
    pattern = str(Path.home() / ".vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude*")
    bundled = sorted(glob.glob(pattern))
    if bundled:
        return bundled[-1]
    raise FileNotFoundError(
        "Claude Code executable not found. Install Claude Code or set the CLAUDE_BIN environment variable to its path."
    )


def _text(message: BaseMessage) -> str:
    """Message content as plain text (content can also be a list of blocks)."""
    if isinstance(message.content, str):
        return message.content
    return "\n".join(block.get("text", "") if isinstance(block, dict) else str(block) for block in message.content)


def _render_conversation(messages: list[BaseMessage]) -> str:
    """Flatten the message list into one prompt. The CLI takes text, not a message list."""
    if len(messages) == 1:
        return _text(messages[0])
    parts = []
    for message in messages:
        if isinstance(message, AIMessage):
            lines = [_text(message)] if _text(message) else []
            for call in message.tool_calls:
                lines.append(f"(called tool {call['name']} with arguments {json.dumps(call['args'])})")
            parts.append("[assistant]\n" + "\n".join(lines))
        elif isinstance(message, ToolMessage):
            parts.append(f"[result of tool {message.name}]\n{_text(message)}")
        else:
            parts.append(f"[user]\n{_text(message)}")
    parts.append("[assistant]")
    return "\n\n".join(parts)


def _tool_instructions(tools: list[dict], must_call: bool) -> str:
    """System-prompt text that explains the bound tools and the JSON envelope."""
    lines = [
        "You can call tools. Reply with JSON holding `tool_calls` (a list of "
        "{name, arguments}) and `answer`. To call tools, fill `tool_calls` and leave "
        "`answer` empty; the results come back in the next turn. When you are done, "
        "leave `tool_calls` empty and put your reply in `answer`.",
        "Available tools:",
    ]
    for spec in tools:
        lines.append(f"- {spec['name']}: {spec.get('description', '')}")
        lines.append(f"  arguments (JSON schema): {json.dumps(spec.get('parameters', {}))}")
    if must_call:
        lines.append("You must call at least one tool in this turn.")
    return "\n".join(lines)


def _inline_refs(schema: dict) -> dict:
    """Replace every `$ref` by the definition it points to.

    Pydantic puts nested models under `$defs`. Tool schemas are nested inside
    the envelope below, where those references would no longer resolve.
    """
    definitions = schema.get("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(definitions[node["$ref"].split("/")[-1]])
            return {key: resolve(value) for key, value in node.items() if key != "$defs"}
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    return resolve(schema)


def _tool_envelope_schema(tools: list[dict]) -> dict:
    """JSON schema of the reply: a list of tool calls, each matching one tool's arguments, plus an answer."""
    one_call_per_tool = [
        {
            "type": "object",
            "properties": {
                "name": {"const": spec["name"]},
                "arguments": _inline_refs(spec.get("parameters", {"type": "object"})),
            },
            "required": ["name", "arguments"],
        }
        for spec in tools
    ]
    return {
        "type": "object",
        "properties": {
            "tool_calls": {"type": "array", "items": {"anyOf": one_call_per_tool}},
            "answer": {"type": "string"},
        },
        "required": ["tool_calls", "answer"],
    }


class ClaudeCodeChatModel(BaseChatModel):
    """LangChain chat model backed by `claude -p` (Claude Code, non-interactive)."""

    model: str
    claude_bin: str
    timeout_seconds: int = 600
    bound_tools: list[dict] = []
    must_call_tool: bool = False
    response_schema: dict | None = None

    @property
    def _llm_type(self) -> str:
        return "claude-code-cli"

    # --- LangChain features emulated on top of --json-schema -----------------

    def bind_tools(self, tools, *, tool_choice: str | None = None, **kwargs: Any) -> "ClaudeCodeChatModel":
        """Return a copy of the model that knows these tools (what `create_agent` calls)."""
        specs = [convert_to_openai_tool(tool)["function"] for tool in tools]
        must_call = tool_choice not in (None, "auto", "none")
        return self.model_copy(update={"bound_tools": specs, "must_call_tool": must_call})

    def with_structured_output(self, schema, *, include_raw: bool = False, **kwargs: Any):
        """Return a runnable whose output is a validated `schema` object instead of text."""
        if include_raw:
            raise NotImplementedError("include_raw is not supported by ClaudeCodeChatModel")
        is_pydantic = isinstance(schema, type) and issubclass(schema, BaseModel)
        json_schema = schema.model_json_schema() if is_pydantic else schema
        llm = self.model_copy(update={"response_schema": json_schema})

        def parse(message: AIMessage):
            data = json.loads(message.content)
            return schema.model_validate(data) if is_pydantic else data

        return llm | RunnableLambda(parse, name="parse_structured_output")

    # --- The model call ------------------------------------------------------

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        system = "\n\n".join(_text(m) for m in messages if isinstance(m, SystemMessage))
        prompt = _render_conversation([m for m in messages if not isinstance(m, SystemMessage)])

        schema = None
        if self.bound_tools:
            system = (system + "\n\n" + _tool_instructions(self.bound_tools, self.must_call_tool)).strip()
            schema = _tool_envelope_schema(self.bound_tools)
        elif self.response_schema:
            schema = self.response_schema

        reply = self._run_cli(system or "You are a helpful assistant.", prompt, schema)

        usage = reply.get("usage", {})
        input_tokens = (
            usage.get("input_tokens", 0)
            + usage.get("cache_creation_input_tokens", 0)
            + usage.get("cache_read_input_tokens", 0)
        )
        output_tokens = usage.get("output_tokens", 0)
        message_fields: dict[str, Any] = {
            "usage_metadata": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
            "response_metadata": {
                "model_name": self.model,
                "duration_ms": reply.get("duration_ms"),
                "cost_usd_estimate": reply.get("total_cost_usd"),
            },
        }

        if schema is None:
            message = AIMessage(content=reply.get("result", ""), **message_fields)
        else:
            structured = reply.get("structured_output")
            if structured is None:
                raise ValueError(f"The model returned no structured output: {reply.get('result', '')[:500]}")
            if self.bound_tools:
                tool_calls = [
                    {"name": call["name"], "args": call["arguments"], "id": f"call_{uuid.uuid4().hex[:12]}"}
                    for call in structured.get("tool_calls", [])
                ]
                message = AIMessage(content=structured.get("answer", ""), tool_calls=tool_calls, **message_fields)
            else:
                message = AIMessage(content=json.dumps(structured), **message_fields)

        return ChatResult(generations=[ChatGeneration(message=message)])

    def _run_cli(self, system: str, prompt: str, schema: dict | None) -> dict:
        command = [
            self.claude_bin,
            "-p",
            "--output-format", "json",
            "--model", self.model,
            "--system-prompt", system,
            "--tools", "",                # no built-in tools: text in, JSON out
            "--setting-sources", "",      # ignore user and project settings
            "--strict-mcp-config",        # no MCP servers
            "--disable-slash-commands",   # no skills or commands
            "--no-session-persistence",   # do not save these calls as sessions
        ]
        if schema is not None:
            command += ["--json-schema", json.dumps(schema)]

        completed = subprocess.run(
            command,
            input=prompt,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=self.timeout_seconds,
            cwd=tempfile.gettempdir(),    # outside the repo, so no CLAUDE.md is loaded
        )
        try:
            reply = json.loads(completed.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(
                f"claude exited with code {completed.returncode}: {(completed.stderr or completed.stdout)[:500]}"
            ) from None
        if completed.returncode != 0 or reply.get("is_error"):
            raise RuntimeError(f"claude call failed: {str(reply.get('result', ''))[:500]}")
        return reply


def get_llm(model_id: str | None = None) -> BaseChatModel:
    """Return the chat model for `model_id` (default: `config.MODEL`)."""
    return ClaudeCodeChatModel(model=model_id or config.MODEL, claude_bin=find_claude_binary())
