"""Same mathematical encoder/heads as S3 engineering reference; no file I/O."""
import torch
from torch import nn
from torch.nn import functional as F
class Attention(nn.Module):

    def __init__(self, d=512, h=8):
        super().__init__()
        self.h = h
        self.dk = d // h
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.log_alpha = nn.Parameter(torch.linspace(-1.5, 0.5, h).view(1, h, 1, 1))

    def forward(self, x, days, valid):
        b, n, d = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, self.h, self.dk).permute(2, 0, 3, 1, 4).unbind(0)
        dist = torch.log1p((days[:, :, None] - days[:, None, :]).abs()).unsqueeze(1)
        bias = -self.log_alpha.exp() * dist
        bias = bias.masked_fill(~valid[:, None, None, :], float('-inf')).to(q.dtype)
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=bias, dropout_p=0.1 if self.training else 0)
        return self.out(z.transpose(1, 2).reshape(b, n, d))

class Block(nn.Module):

    def __init__(self, d=512, h=8, ff=2048):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.attn = Attention(d, h)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Dropout(0.1), nn.Linear(ff, d), nn.Dropout(0.1))

    def forward(self, x, t, m):
        x = x + self.attn(self.n1(x), t, m)
        return x + self.ff(self.n2(x))

class EngineeringA3(nn.Module):

    def __init__(self):
        super().__init__()
        d = 512
        self.token = nn.Embedding(84, d, padding_idx=0)
        self.value = nn.Linear(1, d)
        self.time = nn.Linear(2, d)
        self.blocks = nn.ModuleList([Block() for _ in range(8)])
        self.norm = nn.LayerNorm(d)
        self.query_day = nn.Linear(1, d)
        self.cross = nn.MultiheadAttention(d, 8, dropout=0.1, batch_first=True)
        self.quantile = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 3))
        self.recon = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 1))
        self.category = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.LayerNorm(d), nn.Linear(d, 84))
        self.delivery_ga = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 1))
        self.next_gap = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 1))

    def forward(self, token, value, measure, available, valid, qfid, qday):
        x = self.token(token) + self.value(value[..., None]) + self.time(torch.stack([measure, available], -1) / 280)
        for block in self.blocks:
            x = block(x, measure, valid)
        x = self.norm(x)
        hist = valid & (token >= 5)
        mean = (x * hist[..., None]).sum(1) / hist.sum(1).clamp_min(1)[..., None]
        representation = torch.cat([x[:, 0], mean], -1)
        q = self.token(qfid + 32) + self.query_day(qday[..., None] / 280)
        y, _ = self.cross(q, x, x, key_padding_mask=~valid, need_weights=False)
        raw = self.quantile(q + y)
        median = raw[..., 0]
        pred = torch.stack([median - F.softplus(raw[..., 1]), median, median + F.softplus(raw[..., 2])], -1)
        return (pred, representation)
