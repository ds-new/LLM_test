import os, types, torch
os.environ["SQLRL2_LOSS_NORM_TOKENS"] = "100"
import loss_reducer, step_slime, stepcredit as SC
a1 = SC.token_advantages([(0, 2), (4, 6)], [0.3, -0.1], 6)
a2 = SC.token_advantages([(0, 2), (4, 6), (8, 10), (12, 14)], [0.3, -0.1, 0.2, 0.2], 14)
rd = {"teacher_log_probs": [torch.tensor(a1), torch.tensor(a2)], "kl": [torch.zeros(6), torch.zeros(14)]}
step_slime.token_advantages(types.SimpleNamespace(use_opd=False), rd)
A = torch.cat(rd["advantages"])
assert A.dtype == torch.float32 and torch.allclose(A, torch.tensor(a1 + a2))
lp = torch.zeros(20, requires_grad=True)
m = [torch.tensor([1, 1, 0, 0, 1, 1.]), torch.tensor([1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1.])]
red = loss_reducer.constant_denominator_reducer([10, 20], [6, 14], m)
red(-A * torch.exp(lp - lp.detach())).backward()
want = -A * torch.cat(m) / 100
print("max |grad - (-A*mask/C)| =", float((lp.grad - want).abs().max()))
print("grad short tok0 / long tok0 =", float(lp.grad[0]), float(lp.grad[6]))
