"""Local pairwise LLM judge, used for AlpacaEval (vs reference) and on-policy DPO pairs.

Instead of letting the judge write a verdict, we read its next-token probabilities for
the letters "A" and "B" right after the prompt: one forward pass, no parsing, and we get
a probability instead of a hard choice.

Position bias: every comparison is made twice with the order swapped, and
    P(x beats y) = ( P(A | x shown first) + P(B | x shown second) ) / 2
"""
import mlx.core as mx
from mlx_lm import load, stream_generate

JUDGE_PROMPT = """You are an impartial judge evaluating two AI assistant responses to the same user instruction.
Decide which response is better overall: more helpful, more accurate, follows the instruction (including any format or length requirements), and is clearly written.
Do not let the order of the responses or their length influence you; a longer response is not better unless the extra content is useful.

[Instruction]
{instruction}

[Response A]
{a}

[Response B]
{b}

Which response is better? Answer with a single letter: A or B."""


class Judge:
    def __init__(self, path, max_response_chars=6000):
        self.path = path
        self.model, self.tok = load(path)
        self.max_chars = max_response_chars  # cap degenerate, endless outputs
        self.id_a = self._single_token("A")
        self.id_b = self._single_token("B")

    def _single_token(self, s):
        ids = self.tok.encode(s, add_special_tokens=False)
        assert len(ids) == 1, f"{s!r} is not a single token for this judge: {ids}"
        return ids[0]

    def p_first_better(self, instruction, a, b):
        """P(judge says A) when `a` is shown as Response A, renormalised over {A, B}."""
        msg = JUDGE_PROMPT.format(instruction=instruction, a=a[: self.max_chars],
                                  b=b[: self.max_chars])
        prompt = self.tok.apply_chat_template([{"role": "user", "content": msg}],
                                              tokenize=False, add_generation_prompt=True)
        ids = self.tok.encode(prompt, add_special_tokens=False)
        # max_tokens=1: we only need the distribution over the first output token.
        r = next(stream_generate(self.model, self.tok, ids, max_tokens=1))
        la, lb = r.logprobs[self.id_a].item(), r.logprobs[self.id_b].item()
        m = max(la, lb)
        pa, pb = mx.exp(la - m).item(), mx.exp(lb - m).item()
        mass = float(mx.exp(mx.logsumexp(mx.array([la, lb]))).item())
        return pa / (pa + pb), mass

    def compare(self, instruction, x, y):
        """Judge x vs y in both orders. Returns dict with p(x better) per order and averaged."""
        p1, m1 = self.p_first_better(instruction, x, y)       # x shown first
        p2b, m2 = self.p_first_better(instruction, y, x)      # x shown second
        p2 = 1.0 - p2b
        return {"p_x_first": p1, "p_x_second": p2, "p_x": (p1 + p2) / 2,
                "agree": (p1 > 0.5) == (p2 > 0.5), "ab_mass": min(m1, m2)}
