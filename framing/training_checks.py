"""Check DeBERTa gradients before starting expensive pretrained-model runs."""
import os
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')

from contextlib import nullcontext
import copy
import torch
import transformers
from transformers import DebertaV2Config, DebertaV2ForSequenceClassification


def configure_memory_saving_training(model, freeze_embeddings=True,gradient_checkpointing=True):
    if freeze_embeddings:
        for parameter in model.base_model.embeddings.parameters():
            parameter.requires_grad = False
    # DeBERTa shares relative-position tensors across encoder layers. Reentrant
    # checkpoint backward can traverse the same shared graph more than once.
    # The non-reentrant implementation records the graph and handles this case.
    if gradient_checkpointing:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False}
        )
    # Non-reentrant checkpointing works with frozen inputs. No artificial
    # requires_grad hook on vocabulary embeddings is needed.
    return model


def backward_smoke_test():
    """Compare accumulated gradients with/without checkpointing; no downloads."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(2027)
    config = DebertaV2Config(
        vocab_size=96, hidden_size=32, intermediate_size=64,
        num_hidden_layers=3, num_attention_heads=4, num_labels=14,
        max_position_embeddings=64, type_vocab_size=0,
        relative_attention=True, max_relative_positions=64, position_buckets=16,
        norm_rel_ebd='layer_norm', share_att_key=True,
        pos_att_type=['p2c', 'c2p'], position_biased_input=False,
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
        pooler_dropout=0.0, cls_dropout=0.0,
        problem_type='multi_label_classification',
    )
    reference = DebertaV2ForSequenceClassification(config)
    checkpointed = copy.deepcopy(reference)
    for parameter in reference.base_model.embeddings.parameters():
        parameter.requires_grad = False
    configure_memory_saving_training(checkpointed)
    batches = []
    for length in [16, 12]:
        ids = torch.randint(1, config.vocab_size, (2, length), device=device)
        mask = torch.ones_like(ids)
        mask[1, -3:] = 0
        targets = (torch.rand(2, 14, device=device) > 0.8).float()
        batches.append((ids, mask, targets))
    all_gradients, losses = [], []
    for model in [reference, checkpointed]:
        model.to(device).train()
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3)
        optimizer.zero_grad(set_to_none=True)
        scaler = torch.amp.GradScaler(device.type, enabled=device.type == 'cuda')
        model_losses = []
        for ids, mask, targets in batches:
            context = torch.autocast('cuda', dtype=torch.float16) if device.type == 'cuda' else nullcontext()
            with context:
                logits = model(input_ids=ids, attention_mask=mask).logits
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits.float(), targets, pos_weight=torch.full((14,), 2.0, device=device))
            if not torch.isfinite(loss):
                raise AssertionError('Backward smoke test: non-finite loss')
            scaler.scale(loss / len(batches)).backward()
            model_losses.append(float(loss.detach()))
        scaler.unscale_(optimizer)
        gradients = {name: p.grad.detach().cpu().clone()
                     for name, p in model.named_parameters() if p.grad is not None}
        for name, gradient in gradients.items():
            if not torch.isfinite(gradient).all():
                raise AssertionError(f'Non-finite gradient: {name}')
        if not any(name.startswith('deberta.encoder.') and g.abs().sum() > 0
                   for name, g in gradients.items()):
            raise AssertionError('Encoder is not receiving gradients')
        if any(p.grad is not None for p in model.base_model.embeddings.parameters()):
            raise AssertionError('Frozen vocabulary embeddings received gradients')
        all_gradients.append(gradients)
        losses.append(model_losses)
        model.cpu()
        del optimizer, scaler
    if all_gradients[0].keys() != all_gradients[1].keys():
        raise AssertionError('Checkpointed and reference gradient sets differ')
    for name in all_gradients[0]:
        torch.testing.assert_close(all_gradients[0][name], all_gradients[1][name],
                                   rtol=2e-3 if device.type == 'cuda' else 1e-5,
                                   atol=2e-4 if device.type == 'cuda' else 1e-7,
                                   msg=f'Checkpoint gradient mismatch: {name}')
    return dict(device=str(device), torch=str(torch.__version__),
                transformers=transformers.__version__, micro_batches=len(batches),
                compared_parameters=len(all_gradients[0]), losses=losses,
                checkpoint_mode='non_reentrant', status='passed')
