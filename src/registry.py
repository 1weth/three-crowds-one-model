"""ModelRegistry: one canonical ID per model family, shared by all pipelines.

Each family knows how it appears in every data source:
    - Arena:      regex on the leaderboard `model_name` (+ allowed organizations)
    - arXiv:      regex on paper title + abstract
    - Wikipedia:  article titles (redirects are resolved in the Wikipedia pipeline)

Release events (t = 0 for the Q1 event study) are listed separately in EVENTS.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Optional


@dataclass(frozen=True)
class ModelFamily:
    """A model family tracked across the three layers."""

    fid: str                      # canonical ID used as a join key everywhere
    display: str                  # label used in figures
    openness: str                 # "open" or "closed" (dominant license in Arena)
    arena_pattern: str            # regex, matched against lower-cased model_name
    arena_orgs: tuple[str, ...]   # allowed Arena organizations (lower-case)
    arxiv_pattern: str            # regex, case-insensitive, on title + abstract
    wiki_titles: tuple[str, ...]  # English Wikipedia titles (main + former names)
    _arena_re: re.Pattern = field(init=False, repr=False, compare=False)
    _arxiv_re: re.Pattern = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # frozen dataclass: use object.__setattr__ to cache compiled regexes
        object.__setattr__(self, "_arena_re", re.compile(self.arena_pattern))
        object.__setattr__(self, "_arxiv_re", re.compile(self.arxiv_pattern, re.IGNORECASE))

    def matches_arena(self, model_name: str, organization: Optional[str] = None) -> bool:
        """True if an Arena row belongs to this family.

        Organization is used only as a guard against look-alike names
        (e.g. NVIDIA's 'llama-3.1-nemotron'); missing organizations are allowed.
        """
        if not self._arena_re.search(model_name.lower()):
            return False
        # organization may be None, "" or NaN (float) depending on how pandas read it
        org = organization.strip().lower() if isinstance(organization, str) else ""
        return org == "" or org in self.arena_orgs

    def count_arxiv_mentions(self, text: str) -> int:
        """Number of mentions of this family in a piece of text."""
        return len(self._arxiv_re.findall(text))


FAMILIES: tuple[ModelFamily, ...] = (
    ModelFamily(
        fid="gpt", display="GPT / ChatGPT", openness="closed",
        # gpt-oss is OpenAI's open-weight line: excluded to keep the family closed
        arena_pattern=r"^(?!gpt-oss)(gpt-|chatgpt-|o1|o3|o4-)",
        arena_orgs=("openai",),
        # o1/o3 deliberately excluded: they collide with big-O notation, e.g. "O(1)"
        arxiv_pattern=r"\bchat-?gpt\b|\bgpt-?(?:3\.5|4o|4\.1|4\.5|4|5)\b",
        wiki_titles=("ChatGPT",),
    ),
    ModelFamily(
        fid="claude", display="Claude", openness="closed",
        arena_pattern=r"^claude", arena_orgs=("anthropic",),
        arxiv_pattern=r"\bclaude\b",
        wiki_titles=("Claude (language model)",),
    ),
    ModelFamily(
        fid="gemini", display="Gemini", openness="closed",
        arena_pattern=r"^gemini", arena_orgs=("google",),
        arxiv_pattern=r"\bgemini\b",
        # "Bard (chatbot)" is the pre-2024 name; caught via redirect stitching
        wiki_titles=("Gemini (chatbot)", "Gemini (language model)"),
    ),
    ModelFamily(
        fid="grok", display="Grok", openness="closed",
        arena_pattern=r"^grok", arena_orgs=("xai",),
        arxiv_pattern=r"\bgrok\b",  # \b keeps "grokking" out
        wiki_titles=("Grok (chatbot)",),
    ),
    ModelFamily(
        fid="gemma", display="Gemma", openness="open",
        # third-party fine-tunes (e.g. "gemma-2-9b-it-simpo") are not Google releases
        arena_pattern=r"^(?!.*simpo)gemma", arena_orgs=("google",),
        arxiv_pattern=r"\bgemma\b",
        wiki_titles=("Gemma (language model)",),
    ),
    ModelFamily(
        fid="llama", display="Llama", openness="open",
        arena_pattern=r"^(?!.*(nemotron|tulu))(llama-[234]|codellama)",
        arena_orgs=("meta",),
        arxiv_pattern=r"\b(?:code-?)?llama\b",
        wiki_titles=("Llama (language model)",),
    ),
    ModelFamily(
        fid="qwen", display="Qwen", openness="open",
        arena_pattern=r"^(qwen|qwq)", arena_orgs=("alibaba",),
        arxiv_pattern=r"\bqwen|\bqwq\b",  # no trailing \b: "Qwen2.5" must match
        wiki_titles=("Qwen",),
    ),
    ModelFamily(
        fid="deepseek", display="DeepSeek", openness="open",
        arena_pattern=r"^deepseek", arena_orgs=("deepseek",),
        arxiv_pattern=r"\bdeepseek",
        wiki_titles=("DeepSeek",),
    ),
    ModelFamily(
        fid="mistral", display="Mistral", openness="open",
        arena_pattern=r"^(mistral|mixtral|ministral|magistral)", arena_orgs=("mistral",),
        arxiv_pattern=r"\b(?:mistral|mixtral|ministral|magistral)\b",
        wiki_titles=("Mistral AI",),
    ),
    ModelFamily(
        fid="kimi", display="Kimi", openness="open",
        arena_pattern=r"^kimi", arena_orgs=("moonshot",),
        arxiv_pattern=r"\bkimi\b",
        wiki_titles=("Kimi (chatbot)", "Moonshot AI"),
    ),
    ModelFamily(
        fid="glm", display="GLM", openness="open",
        arena_pattern=r"^(glm|chatglm)", arena_orgs=("zai", "tsinghua", "zhipu"),
        # bare "GLM" means "generalized linear model" in stats papers: require a version
        arxiv_pattern=r"\bchatglm|\bglm[- ]?[45](?:\.\d)?\b",
        wiki_titles=("Zhipu AI",),
    ),
    ModelFamily(
        fid="minimax", display="MiniMax", openness="open",
        arena_pattern=r"^minimax", arena_orgs=("minimax",),
        # bare "minimax" is an optimization term: require a model suffix
        arxiv_pattern=r"\bminimax-(?:m\d|text|vl|01)",
        wiki_titles=("MiniMax (company)",),
    ),
)

FAMILY_BY_ID: dict[str, ModelFamily] = {f.fid: f for f in FAMILIES}


def assign_family(model_name: str, organization: Optional[str] = None) -> Optional[str]:
    """Return the family ID of an Arena model, or None if it is not tracked."""
    for fam in FAMILIES:
        if fam.matches_arena(model_name, organization):
            return fam.fid
    return None


@dataclass(frozen=True)
class ReleaseEvent:
    """A major public release; defines t = 0 in the event study."""

    family: str          # ModelFamily.fid
    label: str           # label used in figures
    release: date        # public announcement date (verify before final run)
    arena_pattern: str   # regex identifying this release's models on Arena

    def __post_init__(self) -> None:
        if self.family not in FAMILY_BY_ID:
            raise ValueError(f"Unknown family '{self.family}' in event '{self.label}'")


EVENTS: tuple[ReleaseEvent, ...] = (
    ReleaseEvent("claude", "Claude 3", date(2024, 3, 4), r"^claude-3-(opus|sonnet|haiku)"),
    ReleaseEvent("claude", "Claude 3.5 Sonnet", date(2024, 6, 20), r"^claude-3-5-sonnet-20240620"),
    ReleaseEvent("claude", "Claude 3.7 Sonnet", date(2025, 2, 24), r"^claude-3-7-sonnet"),
    ReleaseEvent("claude", "Claude 4", date(2025, 5, 22), r"^claude-(opus|sonnet)-4-2025"),
    ReleaseEvent("claude", "Claude Sonnet 4.5", date(2025, 9, 29), r"^claude-sonnet-4-5"),
    ReleaseEvent("claude", "Claude Opus 4.5", date(2025, 11, 24), r"^claude-opus-4-5"),
    ReleaseEvent("gpt", "GPT-4o", date(2024, 5, 13), r"^gpt-4o-2024-05-13"),
    ReleaseEvent("gpt", "o1-preview", date(2024, 9, 12), r"^o1-preview"),
    ReleaseEvent("gpt", "GPT-4.5", date(2025, 2, 27), r"^gpt-4\.5"),
    ReleaseEvent("gpt", "GPT-4.1", date(2025, 4, 14), r"^gpt-4\.1"),
    ReleaseEvent("gpt", "o3", date(2025, 4, 16), r"^o3-2025"),
    ReleaseEvent("gpt", "GPT-5", date(2025, 8, 7), r"^gpt-5-(high|chat)"),
    ReleaseEvent("gemini", "Gemini 1.5", date(2024, 2, 15), r"^gemini-1\.5"),
    ReleaseEvent("gemini", "Gemini 2.0", date(2024, 12, 11), r"^gemini-2\.0"),
    ReleaseEvent("gemini", "Gemini 2.5 Pro", date(2025, 3, 25), r"^gemini-2\.5-pro"),
    ReleaseEvent("gemini", "Gemini 3", date(2025, 11, 18), r"^gemini-3-pro"),
    ReleaseEvent("grok", "Grok 3", date(2025, 2, 17), r"^grok-3"),
    ReleaseEvent("grok", "Grok 4", date(2025, 7, 9), r"^grok-4-0709"),
    ReleaseEvent("gemma", "Gemma 2", date(2024, 6, 27), r"^gemma-2-"),
    ReleaseEvent("gemma", "Gemma 3", date(2025, 3, 12), r"^gemma-3-"),
    ReleaseEvent("llama", "Llama 3", date(2024, 4, 18), r"^llama-3-(8|70)b"),
    ReleaseEvent("llama", "Llama 3.1", date(2024, 7, 23), r"^llama-3\.1-(8|70|405)b-instruct"),
    ReleaseEvent("llama", "Llama 4", date(2025, 4, 5), r"^llama-4"),
    ReleaseEvent("qwen", "Qwen2.5", date(2024, 9, 19), r"^qwen2\.5"),
    ReleaseEvent("qwen", "Qwen3", date(2025, 4, 29), r"^qwen3-"),
    ReleaseEvent("deepseek", "DeepSeek-V3", date(2024, 12, 26), r"^deepseek-v3$"),
    ReleaseEvent("deepseek", "DeepSeek-R1", date(2025, 1, 20), r"^deepseek-r1$"),
    ReleaseEvent("mistral", "Mistral Large 2", date(2024, 7, 24), r"^mistral-large-2407"),
    ReleaseEvent("kimi", "Kimi K2", date(2025, 7, 11), r"^kimi-k2-0711"),
    ReleaseEvent("glm", "GLM-4.5", date(2025, 7, 28), r"^glm-4\.5"),
    ReleaseEvent("minimax", "MiniMax-M1", date(2025, 6, 16), r"^minimax-m1"),
)
