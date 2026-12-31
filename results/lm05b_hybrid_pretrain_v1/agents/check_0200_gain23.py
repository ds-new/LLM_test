import torch
for s in (11000, 12000):
    sd = torch.load('/root/autodl-tmp/runs/a800x2_s1/ckpt/step_%08d/model.pt' % s, map_location='cpu', weights_only=True, mmap=True)
    g = 1.0 + sd['blocks.23.pre_mlp_norm.weight'].float()
    print(s, 'L23 pre_mlp_norm gain (1+w) mean %.4f min %.4f max %.4f' % (g.mean(), g.min(), g.max()))
    del sd

