import torch,math

def optimizer(m):return torch.optim.AdamW(m.parameters(),lr=1e-4,betas=(.9,.999),weight_decay=.01,fused=True)

def lr_at(u,total=30*774):
    warm=math.ceil(.05*total)
    return 1e-4*(u/warm if u<=warm else .5*(1+math.cos(math.pi*(u-warm)/(total-warm))))
