"""GEAR/GEAR² wrapper for Inkling2LoopExperts.

Weights are not physically removed: this is an unfused research implementation.
The wrapped model still occupies its original memory. The paper's original top-k
and routing weights are preserved. Looped layers share one wrapper and residual.
"""
import math
import os
import torch
from torch import nn
from torch.nn import functional as F


class GearExperts(nn.Module):
    def __init__(self, base, rank=32):
        super().__init__()
        self.base = base
        self.n, self.d = base.num_experts, base.hidden_dim
        if base.gate_up_proj.device.type == 'meta' or base.down_proj.device.type == 'meta':
            raise RuntimeError('disk-offloaded/meta experts are not supported by this wrapper')
        if (base.gate_up_proj.ndim != 3 or base.down_proj.ndim != 3
                or not base.gate_up_proj.is_floating_point() or not base.down_proj.is_floating_point()
                or base.gate_up_proj.shape[0] != self.n or base.down_proj.shape[0] != self.n):
            raise RuntimeError('GEAR wrapper requires unpacked floating point expert tensors; packed GGUF/NVFP4 requires a verified adapter')
        for p in base.parameters():
            p.requires_grad_(False)
        device = base.gate_up_proj.device
        self.A = nn.Parameter(torch.empty(rank, self.d, device=device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(self.d, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.register_buffer('keep', torch.ones(self.n, device=device, dtype=torch.bool))
        self.register_buffer('expert_map', torch.arange(self.n, device=device, dtype=torch.long))
        self.register_buffer('mean', torch.zeros(self.n, self.d, device=device))
        self.register_buffer('scale', torch.zeros(self.n, self.n, device=device))
        self.register_buffer('error', torch.full((self.n, self.n), float('inf'), device=device))
        self.register_buffer('count', torch.zeros(self.n, device=device, dtype=torch.float64))
        self.register_buffer('sum_output', torch.zeros(self.n, self.d, device=device, dtype=torch.float64))
        self.register_buffer('reap', torch.zeros(self.n, device=device, dtype=torch.float64))
        self.register_buffer('cross', torch.zeros(self.n, self.n, device=device, dtype=torch.float64))
        self.register_buffer('source_sq', torch.zeros(self.n, self.n, device=device, dtype=torch.float64))
        self.register_buffer('target_sq', torch.zeros(self.n, self.n, device=device, dtype=torch.float64))
        self.register_buffer('pairs', torch.zeros(self.n, self.n, device=device, dtype=torch.long))
        self.mode = 'teacher'
        self.tau = 0.98
        self.observed_tokens = 0
        self.expert_token_evaluations = 0
        self.instrument = False
        self.compacted = False

    def selected_outputs(self, x, ids):
        """Compute unweighted selected outputs in original top-k order."""
        t, k = ids.shape
        result = torch.zeros(t * k, self.d, device=x.device, dtype=x.dtype)
        for i in torch.unique(ids).tolist():
            if i < 0 or i >= self.n:
                continue
            token, slot = torch.where(ids == i)
            mapped = int(self.expert_map[i])
            if mapped < 0: raise RuntimeError(f'Expert {i} was physically removed')
            y = F.linear(x[token], self.base.gate_up_proj[mapped])
            y = self.base._apply_gate(y)
            y = F.linear(y, self.base.down_proj[mapped])
            result = result.index_copy(0, token * k + slot, y)
        return result.reshape(t, k, self.d)

    @torch.no_grad()
    def observe(self, y, ids, weights):
        # y [T,K,D], sums over loop passes intentionally pooled for shared layers.
        y = y.detach().double()
        valid = (ids >= 0) & (ids < self.n)
        experts = ids[valid]
        norm = y.norm(dim=-1)
        self.count.index_add_(0, experts, torch.ones_like(experts, dtype=y.dtype))
        self.sum_output.index_add_(0, experts, y[valid])
        self.reap.index_add_(0, experts, (weights.abs() * norm)[valid])
        # Each token contributes one K-by-K Gram matrix, independent of E.
        dot = torch.bmm(y, y.transpose(1, 2))
        left, right = ids.unsqueeze(2), ids.unsqueeze(1)
        pair = valid.unsqueeze(2) & valid.unsqueeze(1) & (left != right)
        index = (left * self.n + right)[pair]
        importance = norm.unsqueeze(2)
        for dest, values in ((self.cross, importance * dot),
                             (self.source_sq, importance * norm.square().unsqueeze(1)),
                             (self.target_sq, importance * norm.square().unsqueeze(2).expand_as(dot))):
            dest.view(-1).index_add_(0, index, values[pair])
        self.pairs.view(-1).index_add_(0, index, torch.ones_like(index))

    @torch.no_grad()
    def finalize(self, prune_fraction):
        if not 0 < prune_fraction < 1: raise ValueError('pruning fraction must be in (0,1)')
        self.mean.copy_((self.sum_output / self.count.clamp_min(1)[:,None]).float())
        self.scale.copy_((self.cross / (self.source_sq + 1e-3)).clamp(-4,4).float())
        s = self.scale.double()
        numerator = self.target_sq - 2*s*self.cross + s.square()*self.source_sq
        self.error.copy_((numerator / self.target_sq.clamp_min(1e-12)).float().clamp_min(0))
        self.error.masked_fill_(self.pairs == 0, float('inf'))
        count = max(1, min(self.n-1, round(prune_fraction*self.n)))
        self.keep.fill_(True)
        observed = torch.where(self.count > 0)[0]
        if observed.numel() < count:
            raise RuntimeError('Too few observed experts for this pruning fraction; increase calibration samples')
        self.keep[observed[self.reap[observed].argsort()[:count]]] = False

    @torch.no_grad()
    def compact(self):
        """Physically remove masked rows for an ordinary dense PyTorch expert tensor.

        No quantized/packed tensor conversion is attempted. Original top-k indices
        stay unchanged and are mapped to the compact expert tensor at runtime.
        """
        if self.compacted: raise RuntimeError('already compacted')
        if self.base.gate_up_proj.layout != torch.strided or self.base.down_proj.layout != torch.strided:
            raise RuntimeError('Packed or sparse expert tensor is not supported by compact()')
        keep_ids=torch.where(self.keep)[0]
        self.expert_map.fill_(-1)
        self.expert_map[keep_ids]=torch.arange(keep_ids.numel(),device=keep_ids.device)
        self.base.gate_up_proj=nn.Parameter(self.base.gate_up_proj.detach().index_select(0,keep_ids).contiguous(),requires_grad=False)
        self.base.down_proj=nn.Parameter(self.base.down_proj.detach().index_select(0,keep_ids).contiguous(),requires_grad=False)
        self.compacted=True

    def forward(self, x, ids, weights):
        if self.instrument and self.mode in ('teacher', 'gear', 'gear2'):
            valid = (ids >= 0) & (ids < self.n)
            safe = ids.clamp(0, self.n-1)
            active = valid if self.mode == 'teacher' else valid & self.keep[safe]
            self.observed_tokens += x.shape[0]
            self.expert_token_evaluations += int(active.sum().item())
        if self.mode == 'teacher':
            if self.compacted: raise RuntimeError('Teacher mode requires original, unpruned experts')
            return self.base(x, ids, weights)
        if self.mode == 'calibrate':
            with torch.no_grad():
                y = self.selected_outputs(x, ids)
                self.observe(y, ids, weights)
            return (y.float() * weights.float().unsqueeze(-1)).sum(1).to(x.dtype)
        if self.mode not in ('gear', 'gear2'):
            raise ValueError(f'unknown mode {self.mode}')
        # Never evaluate removed experts. Sentinel n is ignored by selected_outputs.
        safe_ids = ids.clamp(0, self.n-1)
        valid = (ids >= 0) & (ids < self.n)
        retained = valid & self.keep[safe_ids]
        removed = valid & ~retained
        proxy_ids = ids.masked_fill(~retained, self.n)
        y = self.selected_outputs(x, proxy_ids)
        result = (y.float() * weights.float().unsqueeze(-1)).sum(1)
        missing = (weights.float() * removed).sum(1)
        for slot in range(ids.shape[1]):
            rows = torch.where(removed[:,slot])[0]
            if not rows.numel(): continue
            target = safe_ids[rows,slot]
            candidates = safe_ids[rows]
            e = self.error[target[:,None], candidates].masked_fill(~retained[rows], float('inf'))
            best_error, best_slot = e.min(dim=1)  # tie -> original top-k order
            best_ids = candidates.gather(1, best_slot[:,None]).squeeze(1)
            best_y = y[rows, best_slot].float()
            replacement = self.scale[target,best_ids,None] * best_y
            replacement = torch.where((best_error < self.tau)[:,None], replacement, self.mean[target])
            result = result.index_add(0, rows, replacement * weights[rows,slot,None].float())
        if self.mode == 'gear2':
            result = result + missing[:,None] * F.linear(F.linear(x.float(), self.A), self.B)
        return result.to(x.dtype)


def install(model, rank=32):
    modules = []
    for name, module in model.named_modules():
        base = getattr(module, 'experts', None)
        if base is not None and type(base).__name__ == 'Inkling2LoopExperts':
            module.experts = GearExperts(base, rank)
            modules.append((name, module.experts))
    if not modules: raise RuntimeError('No Inkling2LoopExperts found; unsupported model/runtime')
    return modules


def load_compacted(model, checkpoint, map_location='cpu'):
    """Apply a compact expert overlay to the exact same base checkpoint.

    Loading starts with the full base model and then replaces its expert tensors.
    The saved overlay is not a standalone HF or GGUF checkpoint.
    """
    state=torch.load(checkpoint,map_location=map_location,weights_only=True, mmap=isinstance(checkpoint, (str, os.PathLike)))
    layers=state['layers']
    first=next(iter(layers.values()))
    wrappers=install(model,rank=first['A'].shape[0])
    if {n for n,_ in wrappers} != set(layers):
        raise ValueError('checkpoint layers do not match model')
    for name,w in wrappers:
        src=layers[name]; device=w.base.gate_up_proj.device
        if src['keep'].shape != w.keep.shape or src['A'].shape != w.A.shape:
            raise ValueError(f'{name}: incompatible expert dimensions')
        keep=src['keep'].to(device)
        if src['gate_up_proj'].shape[0] != int(keep.sum()):
            raise ValueError(f'{name}: incompatible compact expert weights')
        w.base.gate_up_proj=nn.Parameter(src['gate_up_proj'].to(device),requires_grad=False)
        w.base.down_proj=nn.Parameter(src['down_proj'].to(device),requires_grad=False)
        for key in ('A','B','keep','mean','scale','error','expert_map'):
            getattr(w,key).data.copy_(src[key].to(device))
        w.compacted=True; w.mode='gear2'
        w.tau=float(state['metadata']['threshold'])
    return wrappers
