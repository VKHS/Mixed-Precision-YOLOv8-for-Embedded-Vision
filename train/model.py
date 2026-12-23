"""The backbone of YOLOv8n and a classifier in PyTorch, with rounding to any number of bits per section.

    net = Model("cifar10"); y = net(x)                            # floating point
    net.set_precision("8/8 8/4 4/4 4/4 8/8"); calibrate(net, x)   # weights and activations rounded as in the hardware, steps chosen from pictures x

Layers have the names of Ultralytics' files, so load_yolov8n() can fill the backbone with the published weights. Maps that meet in a concatenation or in
an addition share one step: every concatenation is then free, and an addition is an addition of integers.
"""
import ctypes
import hashlib
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from y8mix.nets import Net

LOWEST = 0.27846                                                     # the minimum of SiLU is -0.27846


# ---------------------------------------------------------------------- normalisation + SiLU + rounding in one pass (fused.c)
def _library():
    src = HERE / "fused.c"
    out = HERE.parent / "build" / "train" / f"fused_{hashlib.sha1(src.read_bytes()).hexdigest()[:10]}.so"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        rp = Path(torch.__file__).parent / "lib"                    # the OpenMP library that PyTorch has loaded
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC", str(src), "-o", str(out), f"-L{rp}", f"-Wl,-rpath,{rp}", "-lm"], check=True)
    return ctypes.CDLL(str(out))


LIB = _library()
P, N, R = (lambda t: ctypes.c_void_p(t.data_ptr())), ctypes.c_int64, ctypes.c_float


class NormSiLU(torch.autograd.Function):
    """x [n, c, h, w] -> SiLU((x - mean) / sqrt(var + eps) * gamma + beta), with log_s also rounded to whole steps between lo and hi."""

    @staticmethod
    def forward(ctx, x, gamma, beta, log_s, mean, var, eps, lo, hi, training):
        n, c = x.numel() // x.shape[1], x.shape[1]
        inv = (var + eps).rsqrt()
        a = (gamma * inv).contiguous()
        d = (beta - mean * a).contiguous()
        s = 0.0 if log_s is None else float(log_s.exp())
        y = torch.empty_like(x)
        LIB.forward(P(x), P(y), N(n), c, P(a), P(d), R(s), R(lo), R(hi))
        ctx.save_for_backward(x, gamma, beta, mean, inv)
        ctx.s, ctx.lo, ctx.hi, ctx.batch = s, lo, hi, training
        return y

    @staticmethod
    def backward(ctx, g):
        x, gamma, beta, mean, inv = ctx.saved_tensors
        g = g.contiguous(memory_format=torch.channels_last)
        n, c = x.numel() // x.shape[1], x.shape[1]
        dx, dg, db, dl = torch.empty_like(x), torch.empty_like(gamma), torch.empty_like(beta), ctypes.c_double()
        LIB.backward(P(x), P(g), P(dx), N(n), c, P(mean), P(inv), P(gamma), P(beta), R(ctx.s), R(ctx.lo), R(ctx.hi), int(ctx.batch), P(dg), P(db), ctypes.byref(dl))
        ds = torch.tensor(dl.value * (g.numel() * (ctx.hi - ctx.lo)) ** -0.5) if ctx.s else None
        return dx, dg, db, ds, None, None, None, None, None, None


# ---------------------------------------------------------------------- rounding
def weight_scale(w, bits):
    """One step per output channel. Eight bits keep the largest weight; fewer bits clip it where the squared error of the channel is smallest."""
    top = 2 ** (bits - 1) - 1
    flat = w.detach().flatten(1)
    peak = flat.abs().amax(1).clamp(min=1e-8)
    if bits >= 8:
        return peak / top
    best, err = peak / top, None
    for f in torch.linspace(0.2, 1.0, 17).tolist():
        s = f * peak / top
        e = ((flat / s[:, None]).round().clamp(-top, top) * s[:, None] - flat).square().sum(1)
        best, err = (s, e) if err is None else (torch.where(e < err, s, best), torch.minimum(e, err))
    return best


def fake_weight(w, bits):
    """The weight as the hardware sees it; the gradient passes through the rounding."""
    top = 2 ** (bits - 1) - 1
    s = weight_scale(w, bits).view(-1, *[1] * (w.dim() - 1))
    q = (w / s).clamp(-top, top)
    return (q + (q.round() - q).detach()) * s


class Map(nn.Module):
    """Step and zero point of a map, or of several maps that are stored together."""

    def __init__(self, section):
        super().__init__()
        self.section, self.bits, self.log_s, self.seen = section, 0, nn.Parameter(torch.zeros(())), None

    @property
    def step(self):
        return float(self.log_s.detach().exp())

    @property
    def zero(self):
        return int(round(LOWEST / self.step))

    def limits(self):
        z = self.zero
        return -z, 2 ** self.bits - 1 - z

    def limit(self, x):
        """A sum of two rounded values is a whole number of steps; only the range has to be kept."""
        if not self.bits:
            return x
        lo, hi = self.limits()
        return x.clamp(lo * self.step, hi * self.step)


class Conv(nn.Module):
    def __init__(self, c1, c2, k, s, section, out):
        super().__init__()
        self.conv, self.bn = nn.Conv2d(c1, c2, k, s, k // 2, bias=False), nn.BatchNorm2d(c2, eps=1e-3, momentum=0.03)
        self.section, self.bits, self.out = section, 0, [out]           # in a list: the map belongs to the model, not to this layer

    def forward(self, x):
        m, bn = self.out[0], self.bn
        w = fake_weight(self.conv.weight, self.bits) if self.bits else self.conv.weight
        x = F.conv2d(x, w, None, self.conv.stride, self.conv.padding).contiguous(memory_format=torch.channels_last)
        if bn.training:
            n, c = x.numel() // x.shape[1], x.shape[1]
            mean, var = torch.empty(c, dtype=torch.float64), torch.empty(c, dtype=torch.float64)
            LIB.moments(P(x), N(n), c, P(mean), P(var))
            bn.num_batches_tracked += 1
            f = 1.0 / float(bn.num_batches_tracked) if bn.momentum is None else bn.momentum
            with torch.no_grad():
                bn.running_mean.mul_(1 - f).add_(mean.float(), alpha=f)
                bn.running_var.mul_(1 - f).add_((var * n / (n - 1)).float(), alpha=f)
            mean, var = mean.float(), var.float()
        else:
            mean, var = bn.running_mean, bn.running_var
        lo, hi = m.limits() if m.bits else (0, 0)
        y = NormSiLU.apply(x, bn.weight, bn.bias, m.log_s if m.bits else None, mean, var, bn.eps, lo, hi, bn.training)
        if m.seen is not None:
            m.seen.append(y.detach().reshape(-1)[::max(1, y.numel() // 20011)].clone())
        return y


class Bottleneck(nn.Module):
    def __init__(self, c, section, maps, name, shared):
        super().__init__()
        maps[name] = Map(section)
        self.cv1, self.cv2 = Conv(c, c, 3, 1, section, maps[name]), Conv(c, c, 3, 1, section, shared)
        self.shared = [shared]

    def forward(self, x):
        return self.shared[0].limit(x + self.cv2(self.cv1(x)))


class C2f(nn.Module):
    def __init__(self, b, maps):
        super().__init__()
        n, h = str(b.index), b.hidden
        maps[n + "_y"], maps[n] = Map(b.section), Map(b.section)
        self.cv1 = Conv(b.c1, 2 * h, 1, 1, b.section, maps[n + "_y"])
        self.m = nn.ModuleList([Bottleneck(h, b.section, maps, f"{n}_m{r}", maps[n + "_y"]) for r in range(b.repeat)])
        self.cv2 = Conv((2 + b.repeat) * h, b.c2, 1, 1, b.section, maps[n])

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        for m in self.m:
            y.append(m(y[-1]))
        return self.cv2(torch.cat(y, 1))


class SPPF(nn.Module):
    def __init__(self, b, maps):
        super().__init__()
        n, h = str(b.index), b.hidden
        maps[n + "_y"], maps[n] = Map(b.section), Map(b.section)
        self.cv1, self.cv2 = Conv(b.c1, h, 1, 1, b.section, maps[n + "_y"]), Conv(4 * h, b.c2, 1, 1, b.section, maps[n])

    def forward(self, x):
        y = [self.cv1(x)]
        for _ in range(3):
            y.append(F.max_pool2d(y[-1], 5, 1, 2))
        return self.cv2(torch.cat(y, 1))


class Model(nn.Module):
    def __init__(self, task):
        super().__init__()
        self.net, self.maps, layers = Net(task), nn.ModuleDict(), []
        for b in self.net.blocks:
            if b.kind == "conv":
                self.maps[str(b.index)] = Map(b.section)
                layers.append(Conv(b.c1, b.c2, 3, b.stride, b.section, self.maps[str(b.index)]))
            else:
                layers.append((C2f if b.kind == "c2f" else SPPF)(b, self.maps))
        self.model, self.fc, self.text = nn.ModuleList(layers), nn.Linear(self.net.channels, self.net.classes), ""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        nn.init.normal_(self.fc.weight, std=0.01), nn.init.zeros_(self.fc.bias)
        self.to(memory_format=torch.channels_last)

    def features(self, x):
        for m in self.model:
            x = m(x)
        return x

    def forward(self, x):
        w = self.fc.weight
        if self.text:                                                # the classifier runs on the processor, always with eight bits
            one = w.detach().abs().max() / 127
            w = (w / one + ((w / one).round() - w / one).detach()) * one
        return F.linear(self.features(x).mean((2, 3)), w, self.fc.bias)

    def convs(self):
        return [m for m in self.modules() if isinstance(m, Conv)]

    def set_precision(self, text):
        """"8/8 4/4 ..." per section; "" for floating point. A zero switches the rounding off, "0/4" rounds only the activations."""
        self.text = text
        p = self.net.precision(text) if text else [(0, 0)] * self.net.sections
        for m in self.convs():
            m.bits = p[m.section][0]
        for m in self.maps.values():
            m.bits = p[m.section][1]

    @torch.no_grad()
    def keep_signs(self):
        """The multiplier in the hardware is positive, so the scale of a normalisation has to stay positive."""
        for m in self.convs():
            m.bn.weight.clamp_(min=1e-3)


@torch.no_grad()
def samples(net, x, batch=125):
    """A sample of the values of every map in floating point, from pictures x [n, h, w, c] of bytes."""
    text = net.text
    net.set_precision("")
    net.eval()
    for m in net.maps.values():
        m.seen = []
    for k in range(0, len(x), batch):
        net(picture(x[k:k + batch]))
    net.set_precision(text)
    out = {}
    for n, m in net.maps.items():
        out[n], m.seen = torch.cat(m.seen), None
    return out


def best_step(v, bits):
    """The step with the smallest squared error on the values v."""
    best = None
    for f in torch.linspace(0.12, 1.1, 60).tolist():
        s = float(v.max()) * f / (2 ** bits - 1)
        z = round(LOWEST / s)
        e = float((((v / s).round() + z).clamp(0, 2 ** bits - 1).sub(z).mul(s) - v).square().sum())
        if best is None or e < best[0]:
            best = e, s
    return best[1]


@torch.no_grad()
def calibrate(net, x):
    """Steps of all maps for the present precision."""
    for n, v in samples(net, x).items():
        net.maps[n].log_s.copy_(torch.tensor(best_step(v, net.maps[n].bits or 8)).log())


def picture(x):
    """Bytes [n, h, w, c] -> what the network reads."""
    return torch.from_numpy(x).permute(0, 3, 1, 2).float().div(255).contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def answers(net, x, batch=250):
    net.eval()
    return torch.cat([net(picture(x[k:k + batch])) for k in range(0, len(x), batch)])


def accuracy(net, x, y, batch=250):
    return float((answers(net, x, batch).argmax(1).numpy() == y).mean())
