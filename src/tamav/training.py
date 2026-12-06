"""Optional GRPO objective for measured, same-source replay groups; no training job."""

import math
import statistics


def relative_advantages(rewards, *, epsilon=1e-6):
    rewards = tuple(rewards)
    if len(rewards) < 2 or not all(math.isfinite(x) for x in rewards) or not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('At least two finite measured rewards are required')
    mean = statistics.mean(rewards)
    scale = max(statistics.pstdev(rewards), epsilon)
    return tuple((value-mean)/scale for value in rewards)


def grpo_loss(new_logprobs, old_logprobs, reference_logprobs, advantages, completion_mask,
              *, clip_epsilon=.2, beta=.04):
    """Masked, token-level clipped objective with a frozen reference KL penalty."""
    import torch

    if (new_logprobs.ndim != 2 or old_logprobs.shape != new_logprobs.shape
            or reference_logprobs.shape != new_logprobs.shape or completion_mask.shape != new_logprobs.shape
            or advantages.shape != (new_logprobs.shape[0],) or not 0 < clip_epsilon < 1 or not beta >= 0
            or not (((completion_mask == 0) | (completion_mask == 1)).all()) or not completion_mask.any()):
        raise ValueError('Incompatible replay tensors, empty completion mask, or invalid objective parameters')
    if not all(torch.isfinite(x).all() for x in (new_logprobs, old_logprobs, reference_logprobs, advantages)):
        raise ValueError('Finite actual policy scores required')
    mask = completion_mask.to(dtype=new_logprobs.dtype)
    ratio = (new_logprobs - old_logprobs.detach()).clamp(-20., 20.).exp()
    advantage = advantages.detach()[:, None]
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1-clip_epsilon, 1+clip_epsilon) * advantage)
    ref_delta = (reference_logprobs.detach() - new_logprobs).clamp(-20., 20.)
    reference_kl = ref_delta.exp() - ref_delta - 1.
    return -((surrogate - beta*reference_kl)*mask).sum()/mask.sum()
