"""Losses, hardware selection and resumable state for GPU experiments."""
import os
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn.functional as F


class BudgetExpired(Exception):
    pass


def precision_dtype():
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.cuda.get_device_capability()[0] >= 7:
        return torch.float16
    return torch.float32  # P100: keep FP32 to avoid FP16 numerical failures.


def choose_batch(model_name, max_length, memory_gb=None):
    memory = memory_gb if memory_gb is not None else torch.cuda.get_device_properties(0).total_memory / 2**30
    large = 'large' in model_name
    batch = (1 if large else 2) if memory < 20 else ((2 if large else 4) if memory < 36 else (4 if large else 8))
    return max(1, batch // (2 if max_length > 256 else 1))


def positive_weights(y, power=.5, cap=2.0):
    positives = np.asarray(y).sum(axis=0)
    return np.clip(((len(y)-positives)/np.maximum(positives, 1))**power, 1, cap).astype('float32')


def classification_loss(logits, y, kind='bce', pos_weight=None, counts=None):
    logits, y = logits.float(), y.float()
    if kind in {'bce', 'weighted_bce'}:
        return F.binary_cross_entropy_with_logits(logits, y, pos_weight=pos_weight if kind=='weighted_bce' else None)
    if kind == 'focal':
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction='none')
        p = torch.sigmoid(logits)
        pt = y*p + (1-y)*(1-p)
        return ((1-pt).pow(2) * bce).mean()
    if kind == 'class_balanced':
        # Effective-number weights are normalized and capped; absent labels do
        # not receive infinite weights. No oversampling of article groups.
        count = torch.as_tensor(counts, device=logits.device).float().clamp_min(1)
        weights = .001 / (1 - torch.pow(.999, count))
        weights = (weights/weights.mean()).clamp(.5, 2)
        bce = F.binary_cross_entropy_with_logits(logits, y, reduction='none')
        return (bce * (y*weights + 1-y)).mean()
    if kind == 'asl':
        # Asymmetric focusing (positive gamma=1, negative gamma=4, clip=.05).
        # The detached focus matches the authors' disabled focal gradient mode.
        positive = torch.sigmoid(logits)
        negative = (1-positive+.05).clamp(max=1)
        log_likelihood = y*positive.clamp_min(1e-8).log() + (1-y)*negative.clamp_min(1e-8).log()
        pt = y*positive + (1-y)*negative
        focus = (1-pt).pow(y + 4*(1-y)).detach()
        return -(focus*log_likelihood).mean()
    raise ValueError(f'Unknown loss: {kind}')


def rng_state():
    state = np.random.get_state()
    return dict(python=random.getstate(), numpy=[state[0], state[1].tolist(), state[2], state[3], state[4]],
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state['torch'])
    if state['cuda'] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])


def atomic_save(value, destination):
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    torch.save(value, temporary)
    os.replace(temporary, path)
