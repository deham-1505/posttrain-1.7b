"""Phase 0, step 5: measure a judge candidate's speed and memory, and estimate judging time.

For each judgment the judge reads a prompt (question + answer A + answer B), which is
"prefill", then writes a verdict, which is "generation". Time per call ≈
    prompt_tokens / prefill_speed  +  output_tokens / generation_speed
We measure both speeds with a realistic judge prompt, in both answer orders (A/B and B/A).

Usage:
    python scripts/bench_judge.py --model mlx-community/Qwen3-30B-A3B-Instruct-2507-4bit
"""
import argparse
import re
import time

from mlx_lm import load, stream_generate

QUESTION = "How do I make my Python script run faster? Give practical advice."

# Answer GOOD is clearly better than answer BAD; a usable judge must prefer it in BOTH orders.
GOOD = """Start by measuring before changing anything. Run your script under cProfile
(`python -m cProfile -s cumtime script.py`) to find the few functions where most time is spent;
optimizing anything else is wasted effort.

Then, in rough order of payoff:
1. Better algorithms and data structures. Replacing a list membership test inside a loop with a
   set turns O(n) lookups into O(1), which can matter more than everything else combined.
2. Push loops into compiled code. Use built-ins (sum, sorted, map), and for numeric work use
   NumPy vectorized operations instead of Python for-loops; 10-100x speedups are common.
3. Avoid repeated work: cache results with functools.lru_cache, hoist invariant computations out
   of loops, and read files once instead of many times.
4. For I/O-bound code (network, disk), use asyncio or a thread pool so waiting overlaps.
5. For CPU-bound code that is already vectorized, use multiprocessing to use several cores, or
   try PyPy, Numba or Cython for hot loops.

Re-profile after each change to confirm it actually helped."""

BAD = """Python is slow because it is an interpreted language. To make it faster you can
buy a faster computer or rewrite the program in C++. You can also try to write less code because
less code runs faster. Some people say that using global variables makes things faster too. In
general it is hard to make Python fast, so it is usually better to just wait for the script to
finish. Python 3 is faster than Python 2 so make sure you use Python 3."""

JUDGE_TEMPLATE = """You are an impartial judge. Compare two AI assistant answers to the user's question.
Judge helpfulness, correctness, and clarity. Do not let answer order or length bias you.

[Question]
{q}

[Answer A]
{a}

[Answer B]
{b}

{instruction}"""

MODES = {
    # Verdict only: cheapest. Output is a few tokens.
    "verdict": ("Reply with exactly one line: 'Verdict: A' or 'Verdict: B'.", 10),
    # Short reasoning first, then the verdict: slower, often more reliable.
    "reasoned": ("First explain your reasoning in at most 3 sentences, then end with one line: "
                 "'Verdict: A' or 'Verdict: B'.", 200),
}


def judge_once(model, tok, a, b, mode):
    instruction, max_tokens = MODES[mode]
    messages = [{"role": "user",
                 "content": JUDGE_TEMPLATE.format(q=QUESTION, a=a, b=b, instruction=instruction)}]
    # enable_thinking=False is ignored by templates that don't use it (non-Qwen3 models).
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    text, last = "", None
    t0 = time.perf_counter()
    for r in stream_generate(model, tok, prompt, max_tokens=max_tokens):  # greedy decoding
        text += r.text
        last = r
    wall = time.perf_counter() - t0
    m = re.search(r"Verdict:\s*\**\s*([AB])", text)
    return {"verdict": m.group(1) if m else "?", "wall": wall, "text": text,
            "prompt_tokens": last.prompt_tokens, "prompt_tps": last.prompt_tps,
            "gen_tokens": last.generation_tokens, "gen_tps": last.generation_tps,
            "peak_gb": last.peak_memory}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--pairs", type=int, default=10_000)
    p.add_argument("--judgments-per-pair", type=int, default=2)
    p.add_argument("--repeats", type=int, default=2, help="timed runs per order and mode")
    args = p.parse_args()

    t0 = time.perf_counter()
    model, tok = load(args.model)
    print(f"Loaded {args.model} in {time.perf_counter() - t0:.0f}s")
    judge_once(model, tok, GOOD, BAD, "verdict")  # warm-up: first call includes compilation

    n_calls = args.pairs * args.judgments_per_pair
    for mode in MODES:
        runs = []
        for _ in range(args.repeats):
            runs.append(("A", judge_once(model, tok, GOOD, BAD, mode)))  # GOOD shown first
            runs.append(("B", judge_once(model, tok, BAD, GOOD, mode)))  # GOOD shown second
        correct = sum(r["verdict"] == want for want, r in runs)
        avg = lambda k: sum(r[k] for _, r in runs) / len(runs)
        hours = n_calls * avg("wall") / 3600
        print(f"\n--- mode: {mode} ---")
        print(f"prompt: {avg('prompt_tokens'):.0f} tok @ {avg('prompt_tps'):.0f} tok/s | "
              f"output: {avg('gen_tokens'):.0f} tok @ {avg('gen_tps'):.1f} tok/s | "
              f"peak mem: {max(r['peak_gb'] for _, r in runs):.1f} GB")
        print(f"picked the better answer: {correct}/{len(runs)} (both orders)")
        print(f"seconds per judgment: {avg('wall'):.2f} -> {n_calls:,} judgments ≈ {hours:.1f} h")
        print(f"sample output: {runs[0][1]['text'].strip()[:300]!r}")


if __name__ == "__main__":
    main()
