import torch
from pathlib import Path
from arm_models import add_targets
from optim_math import lr_at
ROOT=Path("/content/nc_size_secondary")

def scientific_update(arm, seed, u, plan, pop, pool, ga, m, call, opt, nums, dens, target_counts):
    if (ROOT / 'STOP_REQUESTED').exists():
        raise RuntimeError('STOP_REQUESTED_BUDGET_OR_CONTROL')
    ids, cut, cap = plan[u]
    g = torch.Generator(device='cuda').manual_seed(seed + 100000000 + u)
    b = add_targets(pop, pop.batch(ids, cut, cap, pop.uniforms(64, g)), g, arm, pool, ga)
    if arm == 'A3':
        assert not torch.isin(b['qfid'][b['qvalid']], torch.tensor([29, 30, 31], device='cuda')).any(), 'A3_OGTT_TARGET_LEAK'
    for group in opt.param_groups:
        group['lr'] = lr_at(u + 1)
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss, num, den = call(b)
    if not torch.isfinite(loss).item():
        raise RuntimeError('STOP_NAN_LOSS')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 1, foreach=True)
    if not torch.isfinite(norm).item():
        raise RuntimeError('STOP_NAN_GRADIENT')
    if arm != 'A2':
        assert num[3].item() == 0, 'FORBIDDEN_GA_LOSS'
        if hasattr(m.net, 'delivery_ga'):
            assert all((p.grad is None for p in m.net.delivery_ga.parameters())), 'FORBIDDEN_GA_GRADIENT'
    opt.step()
    nums += num.detach()
    dens += den.detach()
    if arm in ['A3', 'A3+', 'GRU']:
        target_counts += torch.bincount(b['qfid'][b['qvalid']], minlength=52)
