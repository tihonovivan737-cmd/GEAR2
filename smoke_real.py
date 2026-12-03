"""CPU smoke test using a randomly initialized, tiny real Inkling2Loop model."""
import torch
import torch.nn.functional as F
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM
from gear2_torch import install

torch.manual_seed(10)
c=Inkling2LoopTextConfig(vocab_size=128,unpadded_vocab_size=128,hidden_size=16,num_hidden_layers=4,num_attention_heads=2,num_key_value_heads=1,head_dim=8,swa_num_attention_heads=2,swa_num_key_value_heads=1,swa_head_dim=8,d_rel=4,rel_extent=16,sliding_window_size=16,moe_intermediate_size=8,n_routed_experts=4,num_experts_per_tok=2,loop_layer_index_start=2,loop_layer_index_end=4,loop_num_passes=3,loop_gate_rank=4,n_layers_per_attn_res_block=2,eos_token_id=1,pad_token_id=0)
m=Inkling2LoopForCausalLM(c).eval()
for p in m.parameters(): p.requires_grad_(False)
mods=install(m,2); x=torch.randint(2,128,(1,12))
for _,w in mods: w.mode='teacher'
with torch.no_grad(): baseline=m(input_ids=x,use_cache=False).logits.detach()
for _,w in mods: w.mode='calibrate'
with torch.no_grad(): check=m(input_ids=x,use_cache=False).logits
assert torch.allclose(baseline,check,atol=1e-5), 'collector changed original output'
for _,w in mods:
    w.finalize(.25); w.mode='gear2'
params=[p for _,w in mods for p in (w.A,w.B)]; opt=torch.optim.AdamW(params,lr=.01)
for i in range(2):
    opt.zero_grad(set_to_none=True); out=m(input_ids=x,use_cache=False).logits
    loss=F.kl_div(F.log_softmax(out.float(),-1),F.softmax(baseline.float(),-1),reduction='batchmean')
    assert torch.isfinite(loss); loss.backward(); opt.step()
assert any(w.B.grad is not None and w.B.grad.abs().sum()>0 for _,w in mods)
with torch.no_grad(): before=m(input_ids=x,use_cache=False).logits
for _,w in mods: w.compact()
with torch.no_grad(): after=m(input_ids=x,use_cache=False).logits
assert torch.allclose(before,after,atol=1e-5), 'compaction changed output'
print('PASS: 4-layer real Inkling class, looped passes, calibration, KL gradient, compaction')
