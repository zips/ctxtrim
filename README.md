# ctxtrim

[![CI](https://github.com/zips/ctxtrim/actions/workflows/ci.yml/badge.svg)](https://github.com/zips/ctxtrim/actions/workflows/ci.yml)

Fit a chat history into a token budget without breaking it.

Long conversations outgrow the model's context window, and the API call fails or gets expensive. The obvious fix, `messages[-20:]`, breaks things: the system prompt falls off, a tool result arrives without the tool call that produced it (which most APIs reject), or the history starts with half an exchange. ctxtrim drops the oldest turns and keeps what is left valid. Python, standard library only, one file.

```python
from ctxtrim import trim

result = trim(messages, max_tokens=8000)
reply = call_your_model(result.messages)

result.tokens    # what the kept messages cost
result.dropped   # how many messages were left out
```

## Install

```bash
pip install git+https://github.com/zips/ctxtrim
```

Or copy `src/ctxtrim.py` into your project. It has no dependencies.

## What it guarantees

- **System messages are always kept**, wherever they sit in the list.
- **Whole turns only.** A turn is a user message plus everything up to the next user message: the reply, any tool calls and their results. Turns are kept or dropped as a unit, newest first, so a tool result never loses its tool call.
- **The history starts on a user message**, never on a stray assistant or tool message.
- **The newest turn is never dropped.** If it and the system messages do not fit, `trim` raises `BudgetError` rather than hand you a conversation the model cannot answer.
- **Your list is not changed.** You get a new list.

## Options

```python
trim(
    messages,
    max_tokens=8000,
    count=my_tokenizer,          # a function from text to a token count
    keep_last=2,                 # turns that must survive; default 1
    notice="{n} earlier messages were removed to save space.",
)
```

| Option | Meaning |
| --- | --- |
| `count` | How to measure text. The default estimates four characters per token. Pass your model's tokenizer for exact numbers |
| `keep_last` | How many of the newest turns must be kept. Raises `BudgetError` if they do not fit |
| `notice` | If set, a system message with this text is placed where turns were removed, so the model knows the history is incomplete. `{n}` becomes the number of messages dropped |

With an exact tokenizer, for example OpenAI's:

```python
import tiktoken

encoding = tiktoken.get_encoding("o200k_base")
result = trim(messages, 8000, count=lambda text: len(encoding.encode(text)))
```

From a shell:

```console
$ ctxtrim chat.json --max-tokens 4000 > trimmed.json
kept 9 messages, about 3871 tokens; dropped 14
```

## Message format

A list of dictionaries with a `role` (`system`, `user`, `assistant`, `tool`) and `content`, as used by the OpenAI chat format and most libraries that follow it. Content can be a string or a list of parts; text parts are measured, and each image or file part is charged a flat 800 tokens because there is no text to count. Tool calls on an assistant message are measured too.

## Limits

- The default count is an estimate. Leave headroom, or pass a real tokenizer. Even then, providers add a few tokens of their own per message, so do not budget to the last token.
- It drops old turns. It does not summarise them. If the early part of the conversation matters, summarise it yourself and put the summary in a system message.
- Leave room for the reply: `max_tokens` here is the budget for the input, not the model's whole window.
- A single turn larger than the budget cannot be trimmed, because cutting inside a turn is what this avoids. You get `BudgetError`.
- Both tool formats are handled: OpenAI-style `tool` messages, and Anthropic-style `tool_result` blocks inside a user message, which stay with the turn that made the call. Other providers' formats are untested.

## Develop

```bash
pip install -e ".[dev]"
pytest
```

MIT licensed.
