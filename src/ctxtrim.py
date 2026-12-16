"""ctxtrim: fit a chat history into a token budget.

Long conversations outgrow the model's context window. Cutting the list at
an arbitrary point breaks things: the system prompt disappears, a tool
result is left without the call that produced it, or the history starts
with half an exchange. ctxtrim drops the oldest turns and keeps the rest
valid.

    from ctxtrim import trim
    result = trim(messages, max_tokens=8000)
    send_to_model(result.messages)

Works on the common chat format: a list of {"role": ..., "content": ...}
dictionaries. Standard library only.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import Any, Callable, Sequence

__version__ = "0.1.0"

Message = dict[str, Any]
PER_MESSAGE = 4  # a rough allowance for the role and the separators around each message
NON_TEXT_PART = 800  # a stand-in cost for an image or file part, which has no text to measure


class BudgetError(ValueError):
    """The messages that must be kept do not fit in the budget."""


def approx_tokens(text: str) -> int:
    """About four characters per token: close enough for English, not exact for any model."""
    return (len(text) + 3) // 4


def message_tokens(message: Message, count: Callable[[str], int] = approx_tokens) -> int:
    """The cost of one message: its text, its tool calls and a small fixed overhead."""
    total = PER_MESSAGE
    content = message.get("content")
    if isinstance(content, str):
        total += count(content)
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                total += count(part["text"])
            elif isinstance(part, str):
                total += count(part)
            else:
                total += NON_TEXT_PART
    if message.get("tool_calls"):
        total += count(json.dumps(message["tool_calls"]))
    return total


@dataclass
class Trimmed:
    messages: list[Message]
    tokens: int
    dropped: int
    """How many of the original messages were left out."""


def _turns(messages: Sequence[Message]) -> list[list[Message]]:
    """Group messages that must stay together.

    A turn starts at each user message and runs until the next one, so an
    assistant reply, its tool calls and their results travel with the
    question that caused them. A user message that only carries tool
    results (the Anthropic format) continues the turn instead of starting one.
    """
    turns: list[list[Message]] = []
    for message in messages:
        if (message.get("role") == "user" and not _carries_tool_results(message)) or not turns:
            turns.append([])
        turns[-1].append(message)
    return turns


def _carries_tool_results(message: Message) -> bool:
    content = message.get("content")
    return isinstance(content, list) and any(isinstance(part, dict) and part.get("type") == "tool_result" for part in content)


def trim(
    messages: Sequence[Message],
    max_tokens: int,
    count: Callable[[str], int] = approx_tokens,
    keep_last: int = 1,
    notice: str | None = None,
) -> Trimmed:
    """Return the newest part of ``messages`` that fits in ``max_tokens``.

    - System messages are always kept, wherever they are.
    - The rest is kept or dropped in whole turns, newest first, so a tool
      result never loses its tool call and the history starts on a user
      message.
    - The last ``keep_last`` turns are always kept. If they and the system
      messages do not fit, BudgetError is raised instead of sending a
      conversation the model cannot answer.
    - ``count`` measures text in tokens. The default is a rough estimate;
      pass your model's tokenizer for exact numbers.
    - ``notice``, if given, is inserted as a system message where turns were
      removed. Use "{n}" for the number of messages dropped.
    """
    if max_tokens < 1:
        raise ValueError("max_tokens must be above zero")
    if keep_last < 0:
        raise ValueError("keep_last cannot be negative")
    cost = lambda message: message_tokens(message, count)  # noqa: E731

    system = [m for m in messages if m.get("role") == "system"]
    turns = _turns([m for m in messages if m.get("role") != "system"])
    used = sum(map(cost, system))
    kept: list[list[Message]] = []
    for position, turn in enumerate(reversed(turns)):
        turn_cost = sum(map(cost, turn))
        required = position < keep_last
        if used + turn_cost > max_tokens:
            if required:
                raise BudgetError(f"the system messages and the last {keep_last} turn(s) need {used + turn_cost} tokens, but the budget is {max_tokens}")
            break
        kept.append(turn)
        used += turn_cost
    if used > max_tokens:
        raise BudgetError(f"the system messages alone need {used} tokens, but the budget is {max_tokens}")
    kept.reverse()

    kept_ids = {id(m) for turn in kept for m in turn} | {id(m) for m in system}
    dropped = sum(id(m) not in kept_ids for m in messages)
    out = [m for m in messages if id(m) in kept_ids]
    if notice and dropped:
        marker = {"role": "system", "content": notice.replace("{n}", str(dropped))}
        if used + cost(marker) <= max_tokens:
            first = next((i for i, m in enumerate(out) if m.get("role") != "system"), len(out))
            out.insert(first, marker)
            used += cost(marker)
    return Trimmed(messages=out, tokens=used, dropped=dropped)


USAGE = "usage: ctxtrim <messages.json> --max-tokens N [--keep-last N] [--notice TEXT]   (use - to read standard input)"


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    options: dict[str, str] = {}
    files: list[str] = []
    try:
        while args:
            arg = args.pop(0)
            if arg in ("--max-tokens", "--keep-last", "--notice"):
                options[arg] = args.pop(0)
            elif arg.startswith("--"):
                raise IndexError
            else:
                files.append(arg)
        max_tokens = int(options["--max-tokens"])
        keep_last = int(options.get("--keep-last", "1"))
        if len(files) != 1:
            raise IndexError
    except (IndexError, KeyError, ValueError):
        print(USAGE, file=sys.stderr)
        return 2
    try:
        text = sys.stdin.read() if files[0] == "-" else open(files[0], encoding="utf-8").read()
        messages = json.loads(text)
        if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
            raise ValueError("expected a JSON list of message objects")
        result = trim(messages, max_tokens, keep_last=keep_last, notice=options.get("--notice"))
    except (OSError, ValueError) as error:
        print(f"ctxtrim: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result.messages, indent=2, ensure_ascii=False))
    print(f"kept {len(result.messages)} messages, about {result.tokens} tokens; dropped {result.dropped}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
