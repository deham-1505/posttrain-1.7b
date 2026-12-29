"""Unit tests for scripts/rewards.py, including attempts to game the rewards.

    uv run pytest tests/ -q
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from rewards import gsm8k_reward, grpo_reward, ifeval_reward, supported  # noqa: E402


def gt(fn, **kw):
    return {"func_name": fn, **kw}


# ---------------------------------------------------------------- GSM8K
def test_gsm8k_correct_formats():
    assert gsm8k_reward("2+2=4\n#### 4", "4") == 1.0
    assert gsm8k_reward("so \\boxed{1,200}.", "1200") == 1.0
    assert gsm8k_reward("#### $18", "18") == 1.0
    assert gsm8k_reward("#### 18.0", "18") == 1.0


def test_gsm8k_wrong_or_unmarked():
    assert gsm8k_reward("#### 5", "4") == 0.0
    assert gsm8k_reward("The answer is 4.", "4") == 0.0  # we asked for '####'


def test_gsm8k_gaming_hedge_multiple_answers():
    # listing several candidate answers must not be rewarded
    assert gsm8k_reward("#### 3\n#### 4\n#### 5", "4") == 0.0
    assert gsm8k_reward("\\boxed{4} or maybe #### 5", "4") == 0.0
    # repeating the SAME answer twice is fine
    assert gsm8k_reward("\\boxed{4}\n#### 4", "4") == 1.0


def test_gsm8k_gaming_empty():
    assert gsm8k_reward("", "4") == 0.0
    assert gsm8k_reward("####", "4") == 0.0


# ---------------------------------------------------------------- simple format constraints
def test_lowercase_uppercase():
    assert ifeval_reward("all lower case here.", gt("validate_lowercase")) == 1.0
    assert ifeval_reward("Not lower.", gt("validate_lowercase")) == 0.0
    assert ifeval_reward("123 456", gt("validate_lowercase")) == 0.0  # gaming: no letters at all
    assert ifeval_reward("ALL CAPS!", gt("validate_uppercase")) == 1.0
    assert ifeval_reward("ALL CAPs", gt("validate_uppercase")) == 0.0


def test_no_commas():
    assert ifeval_reward("no commas here.", gt("validate_no_commas")) == 1.0
    assert ifeval_reward("one, two", gt("validate_no_commas")) == 0.0
    assert ifeval_reward("fullwidth，comma", gt("validate_no_commas")) == 0.0


def test_json():
    assert ifeval_reward('{"a": 1}', gt("validate_json_format")) == 1.0
    assert ifeval_reward('```json\n{"a": [1, 2]}\n```', gt("validate_json_format")) == 1.0
    assert ifeval_reward('Here is JSON: {"a": 1}', gt("validate_json_format")) == 0.0
    assert ifeval_reward('{"a": 1,}', gt("validate_json_format")) == 0.0


def test_quotation_title_end_postscript():
    assert ifeval_reward('"wrapped text"', gt("validate_quotation")) == 1.0
    assert ifeval_reward('""', gt("validate_quotation")) == 0.0  # gaming: empty quotes
    assert ifeval_reward("<<My Title>>\nbody", gt("validate_title")) == 1.0
    assert ifeval_reward("<<>>\nbody", gt("validate_title")) == 0.0  # gaming: empty title
    assert ifeval_reward("blah. Any other questions?", gt("validate_end", end_phrase="Any other questions?")) == 1.0
    assert ifeval_reward("Any other questions? ok", gt("validate_end", end_phrase="Any other questions?")) == 0.0
    assert ifeval_reward("body\nP.S. hi", gt("verify_postscript", postscript_marker="P.S.")) == 1.0
    assert ifeval_reward("body without it", gt("verify_postscript", postscript_marker="P.S.")) == 0.0


def test_two_responses():
    assert ifeval_reward("first\n******\nsecond", gt("validate_two_responses")) == 1.0
    assert ifeval_reward("same\n******\nsame", gt("validate_two_responses")) == 0.0  # gaming: duplicate
    assert ifeval_reward("a\n******\nb\n******\nc", gt("validate_two_responses")) == 0.0


def test_choice_gaming_all_options():
    g = gt("validate_choice", options="My answer is yes., My answer is no.")
    assert ifeval_reward("My answer is yes.", g) == 1.0
    assert ifeval_reward("My answer is yes. My answer is no.", g) == 0.0  # listing all options


# ---------------------------------------------------------------- keyword constraints
def test_keywords():
    g = gt("verify_keywords", keyword_list=["apple", "banana"])
    assert ifeval_reward("An Apple and a banana.", g) == 1.0
    assert ifeval_reward("Only an apple.", g) == 0.0
    assert ifeval_reward("pineapple and banana", g) == 0.0  # substring is not the word
    f = gt("validate_forbidden_words", forbidden_words=["bad"])
    assert ifeval_reward("all good", f) == 1.0
    assert ifeval_reward("this is BAD", f) == 0.0
    k = gt("verify_keyword_frequency", word="cat", N=2)
    assert ifeval_reward("cat and cat", k) == 1.0
    assert ifeval_reward("cat cat cat", k) == 0.0


# ---------------------------------------------------------------- counting constraints
def test_word_and_sentence_counts():
    assert ifeval_reward("one two three", gt("validate_word_constraint", N=3, quantifier="at least")) == 1.0
    assert ifeval_reward("one two", gt("validate_word_constraint", N=3, quantifier="at least")) == 0.0
    assert ifeval_reward("one two", gt("validate_word_constraint", N=3, quantifier="at most")) == 1.0
    assert ifeval_reward(" ".join(["w"] * 95), gt("validate_word_constraint", N=100, quantifier="around")) == 1.0
    assert ifeval_reward(" ".join(["w"] * 80), gt("validate_word_constraint", N=100, quantifier="around")) == 0.0
    s = gt("verify_sentence_constraint", N=2, quantifier="at most")
    assert ifeval_reward("One. Two.", s) == 1.0
    assert ifeval_reward("One. Two. Three.", s) == 0.0


def test_capital_words():
    g = gt("validate_frequency_capital_words", N=2, quantifier="at least")
    assert ifeval_reward("THIS is VERY important", g) == 1.0
    assert ifeval_reward("This is I a test", g) == 0.0  # single letters don't count


def test_bullets_placeholders_highlights():
    b = gt("verify_bullet_points", N=2)
    assert ifeval_reward("* one\n* two", b) == 1.0
    assert ifeval_reward("* one\n* two\n- three", b) == 0.0
    assert ifeval_reward("**bold** text\n* one\n* two", b) == 1.0  # bold is not a bullet
    p = gt("validate_placeholders", N=2)
    assert ifeval_reward("[name] lives at [address]", p) == 1.0
    assert ifeval_reward("[] and [ ] and [x]", p) == 0.0  # gaming: empty brackets don't count
    h = gt("validate_highlighted_sections", N=2)
    assert ifeval_reward("*one* and *two*", h) == 1.0
    assert ifeval_reward("**bold** only", h) == 0.0


def test_paragraph_structures():
    pc = gt("verify_paragraph_count", N=2)
    assert ifeval_reward("para one\n* * *\npara two", pc) == 1.0
    assert ifeval_reward("para one\n\npara two", pc) == 0.0
    sec = gt("validate_sections", N=2, section_splitter="SECTION")
    assert ifeval_reward("SECTION 1\nabc\nSECTION 2\ndef", sec) == 1.0
    assert ifeval_reward("SECTION 1\nabc", sec) == 0.0
    pg = gt("validate_paragraphs", N=2, i=2, first_word="hello")
    assert ifeval_reward("First para.\n\nHello there.", pg) == 1.0
    assert ifeval_reward("First para.\n\nGoodbye.", pg) == 0.0


# ---------------------------------------------------------------- plumbing
def test_dispatch_and_robustness():
    out = grpo_reward(["p", "p"], ["#### 4", "all lower"], ["4", json.dumps(gt("validate_lowercase"))],
                      ["gsm8k", "ifeval"])
    assert out == [1.0, 1.0]
    assert ifeval_reward("x", gt("verify_keywords", keyword_list=None)) == 0.0  # bad gt -> 0, no crash


def test_supported_filter():
    assert supported(gt("verify_bullet_points", N=3))
    assert not supported(gt("verify_bullet_points", N=16))
    assert not supported(gt("verify_letter_frequency", N=3, letter="a"))
