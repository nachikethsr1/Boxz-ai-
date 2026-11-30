"""Chat layer: formatting, history management, truncation, engine behaviour."""

from __future__ import annotations

import numpy as np
import pytest

from boxz.chat.engine import ChatEngine
from boxz.chat.format import Conversation, Message
from boxz.config import GenerationConfig, ModelConfig
from boxz.model.transformer import build_model
from boxz.tokenizer.bpe import BPETokenizer


def test_message_role_validation():
    with pytest.raises(ValueError):
        Message("robot", "hi")


def test_conversation_render_format():
    conv = Conversation(system="be helpful")
    conv.add_user("hi").add_assistant("hello")
    text = conv.render()
    assert text == "<|system|>be helpful<|user|>hi<|assistant|>hello<|end|>"
    assert conv.render_prompt().endswith("<|assistant|>")


def test_default_conversation_has_no_system_turn():
    """The instruction data has no system turns, so inference must not add one."""
    conv = Conversation()
    conv.add_user("hi")
    assert conv.render_prompt() == "<|user|>hi<|assistant|>"


def test_training_and_inference_render_identically():
    """Regression: the SFT target and the chat prompt must be token-identical.

    A mismatch here makes the model answer from a distribution it never saw,
    which shows up as fluent-looking gibberish rather than an exception.
    """
    from boxz.chat.template import render_prompt, render_pieces
    from boxz.data.instructions import _render
    from pathlib import Path

    tok = BPETokenizer().train(
        "user talks about tokens and models. " * 40, vocab_size=300)
    from boxz.data.instructions import InstructionExample

    msgs = [{"role": "user", "content": "what is a token"},
            {"role": "assistant", "content": "a token is a piece of text"}]
    ex = InstructionExample([dict(m) for m in msgs])
    ids, labels = _render(ex, tok)

    prompt_ids = tok.encode(render_prompt(msgs[:1]))
    assert ids[:len(prompt_ids)] == prompt_ids

    # assistant labels are exactly the trained-on tokens
    trainable = sum(len(tok.encode(t)) for t, keep in render_pieces(msgs) if keep)
    assert sum(1 for l in labels if l != tok.pad_id) == trainable


def test_truncation_keeps_recent_turns():
    tok = BPETokenizer().train("hello world " * 100, vocab_size=300)
    conv = Conversation(system="sys")
    for i in range(10):
        conv.add_user(f"question number {i} " * 5)
        conv.add_assistant(f"answer {i} " * 5)
    conv.add_user("final question")
    trimmed = conv.truncated(tok, max_tokens=60)
    assert len(trimmed.messages) < len(conv.messages)
    assert trimmed.messages[-1].content == "final question"
    assert len(tok.encode(trimmed.render_prompt())) <= 60


def test_history_roundtrip():
    conv = Conversation.from_list([
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
    ])
    assert conv.to_list() == [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]


@pytest.fixture(scope="module")
def engine():
    tok = BPETokenizer().train("hello world the cat sat on the mat. " * 100, vocab_size=300)
    # A tiny context forces the conversation truncation policy to run, which is
    # exactly what the multi-turn test needs to observe.
    cfg = ModelConfig(vocab_size=tok.vocab_size, n_layer=2, n_head=2, d_model=32,
                      d_ff=64, context_length=160)
    m = build_model(cfg, seed=0)
    return ChatEngine(m, tok, system_prompt="be helpful", max_context_tokens=96)


def test_engine_reply_comes_from_model(engine):
    res = engine.reply("hello", GenerationConfig(max_new_tokens=8, temperature=0.7, seed=0))
    assert res.tokens_generated == 8
    assert isinstance(res.text, str)
    # the recorded history must match what the model produced
    assert engine.history()[-1] == {"role": "assistant", "content": res.text}


def test_engine_multi_turn_prompt_contains_history(engine):
    engine.reset()
    engine.reply("first", GenerationConfig(max_new_tokens=4, temperature=0.0))
    res2 = engine.reply("second", GenerationConfig(max_new_tokens=4, temperature=0.0))
    assert "<|user|>first" in res2.prompt
    assert "<|assistant|>" in res2.prompt
    assert "<|user|>second" in res2.prompt


def test_engine_stops_at_turn_marker(engine):
    res = engine.reply("hi", GenerationConfig(max_new_tokens=30, temperature=1.0, seed=1))
    assert "<|user|>" not in res.text
    assert "<|end|>" not in res.text
    assert "<|assistant|>" not in res.text


def test_engine_output_is_printable(engine):
    """Control characters must never appear in replies (sampling mask)."""
    for seed in range(5):
        res = engine.reply("tell me something", GenerationConfig(max_new_tokens=20, seed=seed))
        assert not any(ord(ch) < 32 and ch not in "\n\t" for ch in res.text), repr(res.text)


def test_reset_clears_history(engine):
    engine.reply("hi", GenerationConfig(max_new_tokens=2))
    assert engine.history()
    engine.reset()
    assert engine.history() == []


def test_model_only_mode_never_uses_a_deterministic_engine(engine):
    """``model_only`` must route nothing: the weights answer every turn.

    Regression for a real defect: the template coding system gave first refusal
    to every coding prompt, so ``tokens_generated`` was 0 and a demo of the
    model's coding ability was actually a demo of the templates.
    """
    tok, model = engine.tokenizer, engine.model
    e = ChatEngine(model, tok, model_only=True)
    assert e.coding is None
    assert e.model_only
    # A prompt the math engine would otherwise answer without touching weights.
    res = e.reply("what is 12 * 12?", GenerationConfig(max_new_tokens=6,
                                                      temperature=0.7, seed=0))
    assert res.tokens_generated > 0
    assert res.finish_reason != "math_engine"

    # Routing that answers a coding request from a template must be gone too.
    coding = e.reply("write html for a red box", GenerationConfig(
        max_new_tokens=6, temperature=0.7, seed=0))
    assert coding.tokens_generated > 0
    assert not coding.finish_reason.startswith("coding_")


def test_default_mode_still_lets_the_math_engine_answer(engine):
    """The default path is unchanged: exact arithmetic never comes from weights."""
    res = engine.reply("what is 1234 * 567?")
    assert res.finish_reason == "math_engine"
    assert res.tokens_generated == 0
    assert "699,678" in res.text or "699678" in res.text
