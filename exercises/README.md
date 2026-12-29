# Exercises: implement the core algorithms yourself

Do these after reading the code, without looking at the library. Each has a signature, a toy
input and the expected output (computed independently with numpy). Use plain numpy.
When you're done, run `uv run python exercises/check.py` to compare with your functions.

## 1. Masked cross-entropy (the SFT loss), `exercises/masked_ce.py`
```python
def masked_cross_entropy(logits, targets, mask) -> float:
    """logits [T, V], targets [T] (int), mask [T] (1 = count this token, 0 = prompt).
    Return the mean negative log-likelihood over the masked-in tokens only."""
```
Toy input:
```python
logits  = [[2.0, 1.0, 0.1], [0.5, 2.5, 0.0], [1.0, 1.0, 1.0], [0.0, 0.2, 3.0]]
targets = [0, 1, 2, 2]
mask    = [0, 0, 1, 1]      # first two tokens are "prompt"
```
Expected: per-token NLL = `[0.4170, 0.1967, 1.0986, 0.1049]`, **loss = 0.6018**
(mean of the last two only). Without the mask it would be 0.4543: the model would also be
trained to predict the user's words.

## 2. DPO loss, `exercises/dpo_loss.py`
```python
def dpo_loss(pi_chosen, pi_rejected, ref_chosen, ref_rejected, beta) -> float:
    """Each argument: summed log-prob of the whole response under policy / reference."""
```
Toy input: `pi_chosen=-10, pi_rejected=-12, ref_chosen=-11, ref_rejected=-11, beta=0.1`
Expected: margin = (−10 − −12) − (−11 − −11) = 2; **loss = −log σ(0.1·2) = 0.5981**.
Sanity check: if the policy equals the reference, the margin is 0 and the loss is log 2 = 0.6931.

## 3. GRPO advantages and the clipped objective, `exercises/grpo.py`
```python
def group_advantages(rewards, eps=1e-4) -> list:
    """(r - mean(group)) / (std(group) + eps), population std (as mlx-lm-lora does)."""

def clipped_term(ratio, advantage, clip=0.2) -> float:
    """min(ratio * A, clip(ratio, 1-clip, 1+clip) * A)"""
```
Toy input: rewards `[1, 0, 0, 1]` → **advantages ≈ `[1.0, −1.0, −1.0, 1.0]`** (0.9998).
A group where every reward is equal (all right or all wrong) gives advantages of 0: no learning
signal. That's why we drop impossible constraints from the GRPO data.
Clipping: `clipped_term(1.3, +1) = 1.2` (gains capped), `clipped_term(0.7, −1) = −0.8`.

## 4. A reward function, `exercises/my_reward.py`
Write `bullet_count_reward(text, n)`: 1.0 iff exactly n markdown bullets (`* ` or `- `).
Then try to *break* `scripts/rewards.py` with a response that gets reward 1.0 without really
following the instruction, and add it to `tests/test_rewards.py`.
