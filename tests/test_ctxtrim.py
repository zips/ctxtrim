import io
import json

import pytest

import ctxtrim
from ctxtrim import BudgetError, approx_tokens, message_tokens, trim


def words(n):
    """A message body that costs exactly n tokens with a one-token-per-word counter."""
    return " ".join(["w"] * n)


def by_word(text):
    return len(text.split())


def msg(role, n, **extra):
    return {"role": role, "content": words(n), **extra}


def roles(result):
    return [m["role"] for m in result.messages]


# Each message costs its word count plus the fixed overhead of 4.
HISTORY = [
    msg("system", 6),      # 10
    msg("user", 6),        # 10  turn 1
    msg("assistant", 16),  # 20
    msg("user", 6),        # 10  turn 2
    msg("assistant", 6),   # 10
    msg("user", 6),        # 10  turn 3
    msg("assistant", 6),   # 10
]


def test_everything_is_kept_when_it_fits():
    result = trim(HISTORY, 80, by_word)
    assert result.messages == HISTORY
    assert (result.tokens, result.dropped) == (80, 0)


def test_oldest_turns_go_first_and_the_system_message_stays():
    result = trim(HISTORY, 79, by_word)
    assert result.messages == [HISTORY[0]] + HISTORY[3:]
    assert (result.tokens, result.dropped) == (50, 2)
    assert trim(HISTORY, 49, by_word).messages == [HISTORY[0]] + HISTORY[5:]


def test_a_turn_is_never_cut_in_half():
    # 45 tokens would fit the system message, turn 3 and one message of turn 2, but turns stay whole.
    result = trim(HISTORY, 45, by_word)
    assert roles(result) == ["system", "user", "assistant"]
    assert result.tokens == 30


def test_tool_calls_stay_with_their_results():
    history = [
        msg("user", 6),
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_1", "function": {"name": "lookup", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": words(40)},
        msg("assistant", 6),
        msg("user", 6),
        msg("assistant", 6),
    ]
    result = trim(history, 30, by_word)
    assert result.messages == history[4:], "the whole tool exchange is dropped, not just the call or the result"
    assert not any(m["role"] == "tool" for m in result.messages)
    kept_all = trim(history, 10_000, by_word)
    assert kept_all.messages == history and kept_all.tokens > 6 * 4


def test_anthropic_style_tool_results_stay_with_their_tool_use():
    history = [
        msg("user", 6),
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "lookup", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": words(3)}]},
        msg("assistant", 6),
        msg("user", 6),
        msg("assistant", 6),
    ]
    result = trim(history, 30, by_word)
    assert result.messages == history[4:], "the tool result did not start a turn of its own"
    assert trim(history, 100_000, by_word).messages == history


def test_the_history_starts_on_a_user_message():
    history = [msg("assistant", 6), msg("user", 6), msg("assistant", 6), msg("user", 6), msg("assistant", 6)]
    assert roles(trim(history, 45, by_word)) == ["user", "assistant", "user", "assistant"]


def test_system_messages_are_kept_wherever_they_are():
    history = [msg("user", 6), msg("assistant", 6), msg("system", 6), msg("user", 6), msg("assistant", 6)]
    result = trim(history, 35, by_word)
    assert roles(result) == ["system", "user", "assistant"]
    assert result.dropped == 2


def test_refuses_when_the_required_part_does_not_fit():
    with pytest.raises(BudgetError, match="last 1 turn"):
        trim(HISTORY, 25, by_word)
    with pytest.raises(BudgetError, match="system messages alone need 10"):
        trim([msg("system", 6)], 5, by_word)
    with pytest.raises(BudgetError):
        trim(HISTORY, 55, by_word, keep_last=3)
    assert roles(trim(HISTORY, 25, by_word, keep_last=0)) == ["system"]
    for bad in ({"max_tokens": 0}, {"max_tokens": 10, "keep_last": -1}):
        with pytest.raises(ValueError):
            trim(HISTORY, count=by_word, **bad)


def test_notice_marks_where_turns_were_removed():
    result = trim(HISTORY, 60, by_word, notice="{n} earlier messages were removed")
    assert result.messages[1] == {"role": "system", "content": "2 earlier messages were removed"}
    assert roles(result) == ["system", "system", "user", "assistant", "user", "assistant"]
    assert result.tokens == 50 + 5 + 4
    assert trim(HISTORY, 80, by_word, notice="x").messages == HISTORY, "no notice when nothing was dropped"
    assert len(trim(HISTORY, 52, by_word, notice=words(20)).messages) == 5, "a notice that does not fit is left out"


def test_token_counting():
    assert [approx_tokens(t) for t in ("", "a", "abcd", "abcde")] == [0, 1, 1, 2]
    assert message_tokens({"role": "user", "content": "abcdefgh"}) == 4 + 2
    parts = {"role": "user", "content": [{"type": "text", "text": "abcdefgh"}, {"type": "image_url", "image_url": {"url": "x"}}]}
    assert message_tokens(parts) == 4 + 2 + 800
    assert message_tokens({"role": "assistant", "content": None}) == 4
    assert message_tokens({"role": "assistant", "content": "", "tool_calls": [{"id": "c"}]}) > 4


def test_the_input_list_is_not_changed():
    history = [dict(m) for m in HISTORY]
    trim(history, 50, by_word, notice="gone")
    assert history == HISTORY


def test_command(tmp_path, capsys, monkeypatch):
    path = tmp_path / "chat.json"
    path.write_text(json.dumps([{"role": "system", "content": "Be brief."}] + [{"role": r, "content": "x" * 400} for r in ("user", "assistant", "user", "assistant")]), encoding="utf-8")
    assert ctxtrim.main([str(path), "--max-tokens", "250", "--notice", "{n} removed"]) == 0
    out, err = capsys.readouterr()
    kept = json.loads(out)
    assert [m["role"] for m in kept] == ["system", "system", "user", "assistant"]
    assert kept[1]["content"] == "2 removed"
    assert err.startswith("kept 4 messages, about ") and err.strip().endswith("dropped 2")

    monkeypatch.setattr("sys.stdin", io.StringIO('[{"role": "user", "content": "hi"}]'))
    assert ctxtrim.main(["-", "--max-tokens", "50"]) == 0
    capsys.readouterr()
    assert ctxtrim.main([str(path), "--max-tokens", "20"]) == 1
    assert "budget is 20" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text('{"role": "user"}', encoding="utf-8")
    assert ctxtrim.main([str(bad), "--max-tokens", "50"]) == 1
    assert ctxtrim.main([str(tmp_path / "missing.json"), "--max-tokens", "50"]) == 1
    for args in ([], [str(path)], [str(path), "--max-tokens", "many"], [str(path), "--max-tokens"], [str(path), "--nope", "1"]):
        assert ctxtrim.main(args) == 2
