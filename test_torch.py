import unittest
import torch
from torch import nn
from torch.nn import functional as F
from gear2_torch import GearExperts

class Experts(nn.Module):
    def __init__(self):
        super().__init__(); self.num_experts=4; self.hidden_dim=6
        self.gate_up_proj=nn.Parameter(torch.randn(4,8,6)*.2)
        self.down_proj=nn.Parameter(torch.randn(4,6,4)*.2)
    def _apply_gate(self, x):
        a,b=x.chunk(2,-1); return F.silu(a)*b
    def forward(self,x,ids,weights):
        y=torch.zeros_like(x)
        for i in range(self.num_experts):
            t,k=torch.where(ids==i)
            z=F.linear(self._apply_gate(F.linear(x[t],self.gate_up_proj[i])),self.down_proj[i])
            y=y.index_add(0,t,z*weights[t,k,None])
        return y

class GearTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(12); self.g=GearExperts(Experts(),rank=2)
        self.x=torch.randn(20,6); self.ids=torch.tensor([[i%4,(i+1)%4,(i+2)%4] for i in range(20)])
        self.w=torch.tensor([[.5,.3,.2]]*20)
    def test_teacher_and_calibrate(self):
        teacher=self.g(self.x,self.ids,self.w)
        self.g.mode='calibrate'; actual=self.g(self.x,self.ids,self.w)
        self.assertTrue(torch.allclose(actual,teacher,atol=1e-6))
        self.g.finalize(.25)
        self.assertEqual(int((~self.g.keep).sum()),1)
    def test_no_pruning_exact_and_gradients(self):
        teacher=self.g(self.x,self.ids,self.w)
        self.g.mode='gear2'; self.assertTrue(torch.allclose(self.g(self.x,self.ids,self.w),teacher,atol=1e-6))
        self.g.keep[0]=False
        loss=self.g(self.x,self.ids,self.w).square().mean(); loss.backward()
        self.assertIsNotNone(self.g.B.grad)
        self.assertGreater(self.g.B.grad.abs().sum().item(),0)
        self.assertTrue(all(p.grad is None for p in self.g.base.parameters()))
    def test_missing_mass_zero(self):
        self.g.keep[3]=False; self.g.mode='gear'; ids=torch.tensor([[0,1],[0,2]])
        w=torch.tensor([[.7,.3],[.4,.6]]); x=self.x[:2]
        baseline=self.g(x,ids,w)
        with torch.no_grad(): self.g.B.fill_(1)
        self.g.mode='gear2'
        self.assertTrue(torch.allclose(baseline,self.g(x,ids,w)))
    def test_distillation_improves_synthetic_loss(self):
        self.g.mode='calibrate'; self.g(self.x,self.ids,self.w); self.g.finalize(.25)
        self.g.mode='teacher'; target=self.g(self.x,self.ids,self.w).detach()
        self.g.mode='gear2'; self.g.tau=0
        opt=torch.optim.Adam([self.g.A,self.g.B],lr=.03)
        initial=F.mse_loss(self.g(self.x,self.ids,self.w),target).item()
        for _ in range(60):
            opt.zero_grad(); loss=F.mse_loss(self.g(self.x,self.ids,self.w),target)
            loss.backward(); opt.step()
        self.assertLess(loss.item(),initial*.8)
    def test_compaction_preserves_output(self):
        self.g.mode='calibrate'; self.g(self.x,self.ids,self.w); self.g.finalize(.25)
        self.g.mode='gear2'
        before=self.g(self.x,self.ids,self.w).detach()
        size=self.g.base.gate_up_proj.numel()+self.g.base.down_proj.numel()
        self.g.compact()
        after=self.g(self.x,self.ids,self.w).detach()
        self.assertTrue(torch.allclose(before,after,atol=1e-6))
        self.assertLess(self.g.base.gate_up_proj.numel()+self.g.base.down_proj.numel(),size)
        self.g.mode='teacher'
        with self.assertRaises(RuntimeError): self.g(self.x,self.ids,self.w)

    def test_real_inkling_expert_class(self):
        from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
        from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts
        config=Inkling2LoopTextConfig(hidden_size=6,n_routed_experts=4,moe_intermediate_size=4)
        base=Inkling2LoopExperts(config)
        with torch.no_grad():
            base.gate_up_proj.normal_(0,.1); base.down_proj.normal_(0,.1)
        wrapper=GearExperts(base,rank=2)
        teacher=wrapper(self.x,self.ids,self.w)
        wrapper.mode='calibrate'; captured=wrapper(self.x,self.ids,self.w)
        self.assertTrue(torch.allclose(teacher,captured,atol=1e-6))
        wrapper.finalize(.25); wrapper.mode='gear2'
        before=wrapper(self.x,self.ids,self.w).detach(); wrapper.compact()
        self.assertTrue(torch.allclose(before,wrapper(self.x,self.ids,self.w),atol=1e-6))

if __name__ == '__main__': unittest.main()
