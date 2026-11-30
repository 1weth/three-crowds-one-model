"""Unit tests for the ModelRegistry matching rules."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from registry import EVENTS, FAMILY_BY_ID, assign_family  # noqa: E402


@pytest.mark.parametrize("name, org, expected", [
    ("gpt-4o-2024-05-13", "openai", "gpt"),
    ("o3-2025-04-16", "openai", "gpt"),
    ("gpt-oss-120b", "openai", None),                   # open-weight line excluded
    ("claude-3-opus-20240229", "anthropic", "claude"),
    ("gemini-2.5-pro", "google", "gemini"),
    ("gemma-3-27b-it", "google", "gemma"),
    ("llama-3-70b-instruct", "meta", "llama"),
    ("llama-3.1-nemotron-70b-instruct", "nvidia", None),  # look-alike name
    ("qwq-32b", "alibaba", "qwen"),
    ("deepseek-r1", "deepseek", "deepseek"),
    ("mixtral-8x22b-instruct-v0.1", "mistral", "mistral"),
    ("kimi-k2-0711-preview", "moonshot", "kimi"),
    ("glm-4.5", "zai", "glm"),
    ("minimax-m1", "minimax", "minimax"),
    ("vicuna-33b", None, None),
])
def test_assign_family(name, org, expected):
    assert assign_family(name, org) == expected


@pytest.mark.parametrize("fid, text, expected", [
    ("gpt", "We compare ChatGPT, GPT-4 and GPT-4o.", 3),
    ("gpt", "The algorithm runs in O(1) time.", 0),
    ("grok", "We study grokking in transformers.", 0),
    ("glm", "We fit a GLM with a logit link.", 0),
    ("glm", "We evaluate ChatGLM and GLM-4.5.", 2),
    ("minimax", "A minimax optimization objective.", 0),
    ("minimax", "We fine-tune MiniMax-M1.", 1),
    ("qwen", "Qwen2.5-7B and QwQ-32B are open models.", 2),
])
def test_arxiv_mentions(fid, text, expected):
    assert FAMILY_BY_ID[fid].count_arxiv_mentions(text) == expected


def test_events_reference_known_families():
    assert all(ev.family in FAMILY_BY_ID for ev in EVENTS)
