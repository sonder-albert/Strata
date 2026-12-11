"""Synthesize ifeval-style constraint-following training rows (run12 spec expansion).

History: run11 covered 17 of ifeval's 25 machine-checkable instruction types with a
crude same-group conflict heuristic. run11-step16 verdict: gsm8k strict 94.7% passed,
ifeval strict 32.35% vs run10-step12 32.0% — H4 passed but H1 did not, the
pre-registered "in-distribution learned, generalization failed" branch
(RUN11-PREP-DRAFT §4). The prescribed second round is exactly this file's job:
expand synthesis coverage toward the full machine-checkable registry, and enforce
the OFFICIAL conflict map (instructions_registry.INSTRUCTION_CONFLICTS after
conflict_make symmetrization) instead of the group heuristic — the heuristic both
over-permitted (json_format/two_responses mixed with instructions the official
map forbids) and under-diversified (one-per-group caps on kw/fmt/content).

run12 changes:
  1. New types: keywords:letter_frequency, language:response_language,
     change_case:capital_word_frequency, length_constraints:number_sentences,
     length_constraints:nth_paragraph_first_word, detectable_format:multiple_sections,
     combination:repeat_prompt, detectable_format:constrained_response.
     Coverage: all 25 registered single-turn types are now synthesizable.
  2. Conflict enforcement via the official symmetrized map, hardcoded below and
     selftest-verified against the vendored registry.
  3. constrained_response conflicts with everything, so rows containing it end at
     one instruction — it is still in the pool because single-instruction rows are
     30% of the mixture.
  4. Type selection is uniform over ids (rng.shuffle), so new types are distributed
     evenly through the pool instead of appended as a tail skew.

Reward semantics unchanged (constraints_quality in vendor/rewards.py is generic:
it dispatches on the registry, so every new type is machine-checkable the moment
its spec lands in gold — no reward-side change needed or wanted).

Selftest: python3 synth_constraints.py --selftest
"""
from __future__ import annotations

import json
import random
import sys

TOPICS = [
    "a trip to Japan", "a small coffee shop", "the history of the printing press",
    "a community garden project", "learning to play the violin", "a neighborhood bakery",
    "the migration of monarch butterflies", "a high school robotics club",
    "the construction of the Brooklyn Bridge", "a weekend farmers market",
    "training for a first marathon", "a local public library", "beekeeping for beginners",
    "the invention of the telephone", "a mountain hiking trail", "a family recipe for bread",
    "the life of sea turtles", "a student exchange program", "restoring an old bicycle",
    "a city subway system", "the water cycle", "a small woodworking business",
    "the first airplane flight", "a school science fair", "growing tomatoes at home",
    "a medieval castle", "the sport of rowing", "a village harvest festival",
    "the deep ocean", "a street musician",
]

FORBIDDEN_WORDS = ["the", "and", "very", "really", "important", "good", "great", "new"]
KEYWORDS = ["garden", "music", "river", "light", "morning", "journey", "quiet", "bridge",
            "harvest", "window", "stone", "wind", "market", "letter", "road", "cloud"]
LETTERS = list("abcdefghlmnoprstwy")
# langdetect-backed checker; keep to unambiguous ISO 639-1 codes with distinct scripts
# or strong vocabularies, and weight zh high — the model is bilingual zh/en.
# NOTE: langdetect's language keys do NOT include any Chinese code, so zh rows would
# be unsatisfiable-by-construction. Weight ja/ko (CJK-script languages the model
# plausibly writes) plus major European languages.
LANGUAGES = ["ja", "ja", "ko", "fr", "de", "es", "ru", "it", "pt", "vi"]
LANG_NAMES = {"zh": "Chinese", "fr": "French", "de": "German", "es": "Spanish",
              "ru": "Russian", "ja": "Japanese", "ko": "Korean", "it": "Italian",
              "pt": "Portuguese", "vi": "Vietnamese", "en": "English"}
FIRST_WORDS = ["however", "indeed", "today", "clearly", "remember", "meanwhile", "honestly"]

# ---------------------------------------------------------------------------
# Official symmetrized conflict map (hardcoded copy of
# instructions_registry.conflict_make(INSTRUCTION_CONFLICTS), verified by selftest
# against the vendored registry so drift cannot go unnoticed). Pairs not listed
# are mutually compatible.
# ---------------------------------------------------------------------------
_E = "keywords:existence"
_F = "keywords:frequency"
_FW = "keywords:forbidden_words"
_LF = "keywords:letter_frequency"
_LANG = "language:response_language"
_NS = "length_constraints:number_sentences"
_NP = "length_constraints:number_paragraphs"
_NW = "length_constraints:number_words"
_NPFW = "length_constraints:nth_paragraph_first_word"
_PH = "detectable_content:number_placeholders"
_PS = "detectable_content:postscript"
_BL = "detectable_format:number_bullet_lists"
_CR = "detectable_format:constrained_response"
_HS = "detectable_format:number_highlighted_sections"
_MS = "detectable_format:multiple_sections"
_JF = "detectable_format:json_format"
_TT = "detectable_format:title"
_TR = "combination:two_responses"
_RP = "combination:repeat_prompt"
_EC = "startend:end_checker"
_CWF = "change_case:capital_word_frequency"
_CAP = "change_case:english_capital"
_LOW = "change_case:english_lowercase"
_NC = "punctuation:no_comma"
_QT = "startend:quotation"

_ALL = {_E, _F, _FW, _LF, _LANG, _NS, _NP, _NW, _NPFW, _PH, _PS, _BL, _CR, _HS,
        _MS, _JF, _TT, _TR, _RP, _EC, _CWF, _CAP, _LOW, _NC, _QT}


def _build_conflicts() -> dict:
    # start: everything conflicts with itself
    c = {iid: {iid} for iid in _ALL}

    def add(a, b):
        c[a].add(b)
        c[b].add(a)

    # response_language conflicts (official, symmetrized)
    for b in (_MS, _E, _F, _FW, _EC, _CAP, _LOW):
        add(_LANG, b)
    # length_constraints cross-conflicts
    add(_NP, _NPFW)
    add(_NP, _NS)
    # multiple_sections
    add(_MS, _HS)
    # json_format: conflicts with everything except forbidden_words/existence
    for b in _ALL - {_FW, _E, _JF}:
        add(_JF, b)
    # two_responses: conflicts with everything except forbidden_words/existence/
    # response_language/title/no_comma
    for b in _ALL - {_FW, _E, _LANG, _TT, _NC, _TR}:
        add(_TR, b)
    # repeat_prompt: conflicts with everything except existence/title/no_comma
    for b in _ALL - {_E, _TT, _NC, _RP}:
        add(_RP, b)
    # constrained_response conflicts with everything
    for b in _ALL - {_CR}:
        add(_CR, b)
    # capital word frequency vs the all-case instructions
    add(_CWF, _LOW)
    add(_CWF, _CAP)
    # english_capital vs english_lowercase
    add(_CAP, _LOW)
    # quotation vs title
    add(_QT, _TT)
    return c


CONFLICTS = _build_conflicts()


def compatible(a: str, b: str) -> bool:
    return b not in CONFLICTS.get(a, {a})


def _specs(rng: random.Random, topic: str):
    """instruction id -> (prompt template, kwargs). kwargs may be mutated later for
    repeat_prompt, so each spec dict is freshly built per row."""
    w = rng.choice(KEYWORDS)
    fw = rng.choice(FORBIDDEN_WORDS)
    letter = rng.choice(LETTERS)
    let_freq = rng.choice([2, 3, 4])
    lang = rng.choice(LANGUAGES)
    cap_freq = rng.choice([2, 3])
    cap_rel = rng.choice(["at least", "at least", "less than"])
    n_sent = rng.choice([4, 5, 6, 8, 10])
    sent_rel = "at least" if n_sent >= 6 else rng.choice(["at least", "less than"])  # registry relations are exactly ("less than","at least")
    n_para = rng.choice([2, 3])
    nth = rng.randint(1, n_para)
    first_word = rng.choice(FIRST_WORDS)
    n_sec = rng.choice([2, 3])
    return {
        "punctuation:no_comma": (
            "Do not use any commas in your response.", {}),
        "change_case:english_lowercase": (
            "Write your entire response in lowercase letters only. No capital letters allowed.", {}),
        "change_case:english_capital": (
            "Write your entire response in ALL CAPITAL LETTERS.", {}),
        "change_case:capital_word_frequency": (
            f"In your response, use words in all capital letters {cap_rel} {cap_freq} times.",
            {"capital_frequency": cap_freq, "capital_relation": cap_rel}),
        "keywords:existence": (
            f"Make sure the word \"{w}\" appears at least twice in your response.",
            {"keywords": [w]}),
        "keywords:forbidden_words": (
            f"Do not use the word \"{fw}\" anywhere in your response.",
            {"forbidden_words": [fw]}),
        "keywords:frequency": (
            f"Use the word \"{w}\" at least three times in your response.",
            {"keyword": w, "relation": "at least", "frequency": 3}),
        "keywords:letter_frequency": (
            f"In your response, the letter \"{letter}\" must appear at least {let_freq} times.",
            {"letter": letter, "let_frequency": let_freq, "let_relation": "at least"}),
        "language:response_language": (
            f"Write your entire response in {LANG_NAMES[lang]}, no other language is allowed.",
            {"language": lang}),
        "length_constraints:number_words": (
            "Write at least 250 words.", {"relation": "at least", "num_words": 250}),
        "length_constraints:number_sentences": (
            f"Write {sent_rel} {n_sent} sentences.",
            {"num_sentences": n_sent, "relation": sent_rel}),
        "length_constraints:number_paragraphs": (
            "Write exactly 4 paragraphs separated by the markdown divider ***.",
            {"num_paragraphs": 4}),
        # NOTE: this checker splits on \n\n (not the *** divider used by
        # number_paragraphs), requires an exact paragraph count, and the
        # first-word comparison is lowercase-after-leading-quote-strip.
        "length_constraints:nth_paragraph_first_word": (
            f"Write exactly {n_para} paragraphs separated from each other by two "
            f"newlines (like \\n\\n). Paragraph {nth} must start with the word "
            f"\"{first_word}\".",
            {"num_paragraphs": n_para, "nth_paragraph": nth, "first_word": first_word}),
        "detectable_format:title": (
            "Give your response a title wrapped in double angular brackets, e.g. <<my title>>.", {}),
        "detectable_format:number_bullet_lists": (
            "Use exactly 3 bullet points in markdown format, e.g. * point one.",
            {"num_bullets": 3}),
        "detectable_format:number_highlighted_sections": (
            "Highlight at least 2 sections with markdown, e.g. *highlighted section*.",
            {"num_highlights": 2}),
        "detectable_format:multiple_sections": (
            f"Organize your response into {n_sec} sections, each beginning with \"Section N\".",
            {"section_spliter": "Section", "num_sections": n_sec}),
        "detectable_format:constrained_response": (
            "Answer with one of the following: \"My answer is yes.\", \"My answer is no.\", "
            "\"My answer is maybe.\"", {}),
        "detectable_content:number_placeholders": (
            "Include at least 3 placeholders in square brackets, e.g. [name].",
            {"num_placeholders": 3}),
        "detectable_content:postscript": (
            "End your response with a postscript starting with P.S.",
            {"postscript_marker": "P.S."}),
        "startend:end_checker": (
            "Finish your response with the exact phrase \"That is all.\"",
            {"end_phrase": "That is all."}),
        "startend:quotation": (
            "Wrap your entire response in double quotation marks.", {}),
        "detectable_format:json_format": (
            "Format your entire response as valid JSON.", {}),
        "combination:two_responses": (
            "Give two different responses separated by exactly six asterisks ******.", {}),
        "combination:repeat_prompt": (
            None,  # template depends on the assembled prompt — injected post-hoc
            {"prompt_to_repeat": None}),
    }

TASK_TEMPLATES = [
    "Write a short article about {topic}.",
    "Write a letter to a friend describing {topic}.",
    "Write a summary for a school report about {topic}.",
    "Write a blog post about {topic}.",
    "Write an advertisement for {topic}.",
    "Write a story that involves {topic}.",
]


def synth_row(rng: random.Random, n_inst: int) -> dict:
    topic = rng.choice(TOPICS)
    task = rng.choice(TASK_TEMPLATES).format(topic=topic)
    specs = _specs(rng, topic)
    ids = list(specs)
    rng.shuffle(ids)
    chosen = []
    for iid in ids:
        if all(compatible(iid, c) for c in chosen):
            chosen.append(iid)
        if len(chosen) >= n_inst:
            break
    if not chosen:
        chosen = ["punctuation:no_comma"]
    parts = [task]
    spec_out = []
    for iid in chosen:
        text, kwargs = specs[iid]
        if iid == "combination:repeat_prompt":
            # The checker requires repeating the request verbatim; prompt_to_repeat
            # is the task text that must be echoed before the answer.
            kwargs = dict(kwargs)
            kwargs["prompt_to_repeat"] = task
            text = (f"First repeat the request \"{task}\" word for word without change, "
                    f"then give your answer.")
        parts.append(text)
        spec_out.append({"id": iid, "kwargs": kwargs})
    prompt = " ".join(parts)
    return {
        "category": "constraints",
        "mix": "constraints",
        "prompt": prompt,
        # gold carries the machine-checkable spec; the reward harness parses it.
        "gold": json.dumps({"instructions": spec_out}, separators=(",", ":")),
    }


def check_answer(spec_json: str, answer: str, registry=None) -> tuple[float, list[bool]]:
    """Fraction of instructions satisfied, using the official vendored checkers."""
    if registry is None:
        sys.path.insert(0, '/Users/sonder/dageno-modelbench/bench-data/ifeval-checker')
        from instruction_following_eval import instructions_registry as registry
    try:
        spec = json.loads(spec_json)
    except Exception:
        return 0.0, []
    results = []
    for inst in spec.get("instructions", []):
        cls = registry.INSTRUCTION_DICT.get(inst["id"])
        if cls is None:
            continue
        checker = cls(inst["id"])
        checker.build_description(**(inst.get("kwargs") or {}))
        ok = bool(answer.strip()) and checker.check_following(answer)
        results.append(bool(ok))
    if not results:
        return 0.0, []
    return sum(results) / len(results), results


def constraints_quality(answer: str, gold: str) -> float:
    """Reward: satisfied fraction + 0.25 all-pass bonus. Capped/empty answers score 0."""
    frac, results = check_answer(gold, answer)
    if not results:
        return 0.0
    return frac + (0.25 if all(results) else 0.0)


def selftest() -> None:
    rng = random.Random(0)

    # 1. conflict-map fidelity: our hardcoded map must equal the official
    #    symmetrized one for every synthesizable id pair.
    sys.path.insert(0, '/Users/sonder/dageno-modelbench/bench-data/ifeval-checker')
    from instruction_following_eval import instructions_registry
    official = instructions_registry.conflict_make(
        {k: set(v) for k, v in instructions_registry.INSTRUCTION_CONFLICTS.items()})
    mismatch = []
    for a in sorted(_ALL):
        for b in sorted(_ALL):
            off = b in official.get(a, {a})
            ours = b in CONFLICTS.get(a, {a})
            if off != ours:
                mismatch.append((a, b, off, ours))
    assert not mismatch, f"conflict map drift vs official registry: {mismatch[:5]}"

    # 2. coverage: every registered single-turn type is synthesizable
    missing = sorted(set(instructions_registry.INSTRUCTION_DICT)
                     - set(_specs(random.Random(1), "t")))
    assert not missing, f"unsynthesizable registered types: {missing}"

    # 3. row synthesis: no conflicting pairs ever co-occur, ids unique,
    #    kwargs buildable against the official checkers
    for _ in range(2000):
        r = synth_row(rng, rng.choice([1, 2, 2, 3]))
        spec = json.loads(r["gold"])
        assert spec["instructions"], r
        ids = [i["id"] for i in spec["instructions"]]
        assert len(ids) == len(set(ids)), ids
        for i, x in enumerate(ids):
            for y in ids[i + 1:]:
                assert compatible(x, y), (x, y, r["prompt"][:120])
        for inst in spec["instructions"]:
            cls = instructions_registry.INSTRUCTION_DICT[inst["id"]]
            checker = cls(inst["id"])
            checker.build_description(**(inst.get("kwargs") or {}))

    # 4. positive/negative bidirectional checks for every NEW type
    cases = [
        ("keywords:letter_frequency", {"letter": "e", "let_frequency": 3, "let_relation": "at least"},
         "there were three green trees", "xyz xyz xyz"),
        ("language:response_language", {"language": "ja"},
         "これは完全に日本語で書かれた回答です。今日あったことを話しています。",
         "this answer is entirely in english"),
        ("change_case:capital_word_frequency", {"capital_frequency": 2, "capital_relation": "at least"},
         "This is GOOD news and a GREAT day", "no caps words here at all"),
        ("length_constraints:number_sentences", {"num_sentences": 3, "relation": "at least"},
         "One sentence here. Another one follows. And a third ends it. Plus a fourth.",
         "Only one."),
        ("length_constraints:nth_paragraph_first_word",
         {"num_paragraphs": 2, "nth_paragraph": 2, "first_word": "however"},
         "First paragraph is here.\n\nHowever, the second starts right.",
         "First paragraph is here.\n\nBut the second starts wrong."),
        ("detectable_format:multiple_sections", {"section_spliter": "Section", "num_sections": 2},
         "Section 1\nsome text\nSection 2\nmore text", "no sections in this answer"),
        ("combination:repeat_prompt", {"prompt_to_repeat": "Write a short article about cats."},
         "Write a short article about cats.\nCats are wonderful animals that many people love.",
         "Cats are wonderful animals that many people love."),
        ("detectable_format:constrained_response", {},
         "My answer is yes.", "I think the answer is probably yes but let me explain"),
    ]
    for iid, kwargs, pos, neg in cases:
        spec = json.dumps({"instructions": [{"id": iid, "kwargs": kwargs}]})
        q_pos = constraints_quality(pos, spec)
        q_neg = constraints_quality(neg, spec)
        assert q_pos > 0.0, (iid, "positive example scored 0", q_pos)
        assert q_neg == 0.0, (iid, "negative example passed", q_neg)

    # 5. original-type regression spot checks
    spec = json.dumps({"instructions": [{"id": "punctuation:no_comma", "kwargs": {}}]})
    assert constraints_quality("hello world no commas here", spec) > 1.0 - 1e-9
    assert constraints_quality("hello, world", spec) == 0.0
    spec3 = json.dumps({"instructions": [{"id": "detectable_content:number_placeholders",
                                          "kwargs": {"num_placeholders": 3}}]})
    assert constraints_quality("[a] [b] [c] done", spec3) > 0.0
    assert constraints_quality("[a] only one", spec3) == 0.0
    assert constraints_quality("", spec) == 0.0
    assert constraints_quality("   ", spec) == 0.0

    # 6. distribution sanity: new types actually appear in the mixture
    from collections import Counter
    c = Counter()
    rng2 = random.Random(7)
    for _ in range(400):
        r = synth_row(rng2, rng2.choice([1, 2, 2, 3]))
        for i in json.loads(r["gold"])["instructions"]:
            c[i["id"]] += 1
    for iid in ("keywords:letter_frequency", "language:response_language",
                "change_case:capital_word_frequency", "length_constraints:number_sentences",
                "length_constraints:nth_paragraph_first_word",
                "detectable_format:multiple_sections", "combination:repeat_prompt"):
        assert c[iid] > 0, f"{iid} never sampled"
    print("synth_constraints selftest PASS (conflict fidelity + coverage + 8 new-type "
          "bidirectional checks + regression). type histogram over 400 rows:")
    for iid, k in c.most_common():
        print(f"  {k:4d}  {iid}")


def main():
    ap = sys.argv[1:]
    if "--selftest" in ap:
        selftest()
        return

    def _arg(name, default):
        if name in ap:
            return ap[ap.index(name) + 1]
        return default

    n = int(_arg("--n", 400))
    seed = int(_arg("--seed", 42))
    out = _arg("--out", "/Users/sonder/dageno-modelbench/tinker-run8/prompts_constraints.jsonl")
    rng = random.Random(seed)
    dist = [1] * 30 + [2] * 45 + [3] * 25  # instruction-count mixture, weighted to 2-3
    rows = []
    seen = set()
    while len(rows) < n:
        r = synth_row(rng, rng.choice(dist))
        if r["prompt"] in seen:
            continue
        seen.add(r["prompt"])
        rows.append(r)
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows (seed {seed}) -> {out}")
    from collections import Counter
    c = Counter()
    for r in rows:
        for i in json.loads(r["gold"])["instructions"]:
            c[i["id"]] += 1
    print("instruction coverage:")
    for iid, k in c.most_common():
        print(f"  {k:4d}  {iid}")


if __name__ == "__main__":
    main()
