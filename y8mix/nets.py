"""The networks of this repository: the backbone of YOLOv8n with a small classifier behind it, whole or cut short, and the bits of every section.

    net = Net("cifar10")                 # blocks, sections, shapes
    net.ops("8/8 8/8 4/4 4/4 4/4")       # the same network as a list of layers for the processor or the logic

YOLOv8n has ten backbone layers: five convolutions with stride 2, four C2f blocks, one SPPF block. A *section* is what happens at one resolution:
the convolution that halves the picture and the C2f block behind it. A precision is written as weight bits / activation bits, one pair per section.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# kind, output channels, stride or repetitions
YOLOV8N = [("conv", 16, 2), ("conv", 32, 2), ("c2f", 32, 1), ("conv", 64, 2), ("c2f", 64, 2), ("conv", 128, 2), ("c2f", 128, 2), ("conv", 256, 2), ("c2f", 256, 1), ("sppf", 256, 5)]
SMALL = YOLOV8N[:5] + [("sppf", 64, 5)]                                                     # up to P3, for pictures of 32 x 32 pixels in grey
MIDDLE = [("conv", 16, 1), ("conv", 32, 1)] + YOLOV8N[2:7] + [("sppf", 128, 5)]             # up to P4, without the first two strides
SHAPES = {"small": SMALL, "middle": MIDDLE, "whole": YOLOV8N}

TASKS = {
    "mnist": dict(title="MNIST", size=32, colours=1, classes=10, blocks=SMALL),
    "fashion": dict(title="Fashion-MNIST", size=32, colours=1, classes=10, blocks=SMALL),
    "cifar10": dict(title="CIFAR-10", size=32, colours=3, classes=10, blocks=MIDDLE),
    "imagenette": dict(title="Imagenette", size=160, colours=3, classes=10, blocks=YOLOV8N),
}


def register(name, size, colours, classes, shape):
    """A task of your own (train/own.py): from here on Net(name) knows it like the four above. shape: small, middle or whole."""
    TASKS[name] = dict(title=name, size=size, colours=colours, classes=classes, blocks=SHAPES[shape])


@dataclass(frozen=True)
class Block:
    """One layer of the backbone, named by its number as in Ultralytics' files."""
    index: int
    kind: str
    c1: int
    c2: int
    stride: int
    repeat: int
    section: int
    size: int                                    # pixels per side of the result

    @property
    def hidden(self):
        return self.c2 // 2


@dataclass
class Buffer:
    """A map in memory. Several layers may write different channels of it: that is how a concatenation costs nothing."""
    name: str
    size: int
    channels: int
    bits: int = 8
    scale: str = ""                              # maps with the same scale share step and zero point


@dataclass
class Op:
    """One layer: a convolution, or a maximum filter (kind "max"). Source and result are ranges of channels in buffers."""
    kind: str
    name: str
    section: int
    src: Buffer
    src_at: int
    c1: int
    dst: Buffer
    dst_at: int
    c2: int
    k: int = 1
    stride: int = 1
    wbits: int = 8
    skip_at: int | None = None                   # channels of dst that are added to the result

    @property
    def macs(self):
        return 0 if self.kind == "max" else self.dst.size ** 2 * self.k ** 2 * self.c1 * self.c2

    @property
    def weights(self):
        return 0 if self.kind == "max" else self.k ** 2 * self.c1 * self.c2


@dataclass
class Net:
    task: str
    blocks: list = field(default_factory=list)

    def __post_init__(self):
        t = TASKS[self.task]
        self.size, self.colours, self.classes, self.title = t["size"], t["colours"], t["classes"], t["title"]
        c, size, section = self.colours, self.size, -1
        for i, (kind, c2, v) in enumerate(t["blocks"]):
            section += kind != "c2f"                                  # a C2f block belongs to the convolution before it
            size = -(-size // v) if kind == "conv" else size
            self.blocks.append(Block(i, kind, c, c2, v if kind == "conv" else 1, v if kind == "c2f" else 0, section, size))
            c = c2
        self.sections = section + 1
        self.channels = c
        self.out_size = size

    def section_names(self):
        """Short names: what the section contains and at which resolution."""
        out = []
        for s in range(self.sections):
            b = [b for b in self.blocks if b.section == s]
            out.append(" + ".join({"conv": "Conv", "c2f": "C2f", "sppf": "SPPF"}[x.kind] for x in b) + f", {b[0].size} × {b[0].size}")
        return out

    def precision(self, text="8/8"):
        """"8/8 4/4 ..." -> [(weight bits, activation bits)] per section; a single pair holds for all."""
        p = [tuple(map(int, x.split("/"))) for x in text.split()]
        p = p * self.sections if len(p) == 1 else p
        if len(p) != self.sections:
            raise ValueError(f"{self.task} has {self.sections} sections, the precision '{text}' has {len(p)}")
        return p

    @property
    def folded(self):
        """A first layer with stride 2 reads squares of 2 x 2 pixels as one pixel with four times the channels (fold_picture)."""
        return self.blocks[0].stride == 2

    def ops(self, precision="8/8"):
        """The backbone as a list of layers. Buffers with the same name of a scale share their step, because they meet in a concatenation or an addition."""
        p, out = self.precision(precision), []
        size, c = (self.size // 2, 4 * self.colours) if self.folded else (self.size, self.colours)
        x = Buffer("picture", size, c, 8, "picture")
        for b in self.blocks:
            w, a = p[b.section]
            n = str(b.index)
            if b.kind == "conv":
                y = Buffer(n, b.size, b.c2, a, n)
                first = b.index == 0 and self.folded
                out.append(Op("conv", n, b.section, x, 0, x.channels, y, 0, b.c2, 2 if first else 3, 1 if first else b.stride, w))
            elif b.kind == "c2f":
                h = b.hidden
                g = Buffer(f"{n}.y", b.size, (2 + b.repeat) * h, a, f"{n}.y")
                out.append(Op("conv", f"{n}.cv1", b.section, x, 0, b.c1, g, 0, 2 * h, wbits=w))
                for r in range(b.repeat):
                    t = Buffer(f"{n}.m{r}", b.size, h, a, f"{n}.m{r}")
                    out.append(Op("conv", f"{n}.m.{r}.cv1", b.section, g, (1 + r) * h, h, t, 0, h, 3, wbits=w))
                    out.append(Op("conv", f"{n}.m.{r}.cv2", b.section, t, 0, h, g, (2 + r) * h, h, 3, wbits=w, skip_at=(1 + r) * h))
                y = Buffer(n, b.size, b.c2, a, n)
                out.append(Op("conv", f"{n}.cv2", b.section, g, 0, g.channels, y, 0, b.c2, wbits=w))
            else:
                h = b.hidden
                g = Buffer(f"{n}.y", b.size, 4 * h, a, f"{n}.y")
                out.append(Op("conv", f"{n}.cv1", b.section, x, 0, b.c1, g, 0, h, wbits=w))
                for r in range(3):
                    out.append(Op("max", f"{n}.max{r}", b.section, g, r * h, h, g, (r + 1) * h, h, 5))
                y = Buffer(n, b.size, b.c2, a, n)
                out.append(Op("conv", f"{n}.cv2", b.section, g, 0, 4 * h, y, 0, b.c2, wbits=w))
            x = y
        return out


if __name__ == "__main__":
    for t in TASKS:
        n = Net(t)
        ops = n.ops()
        print(f"{n.title}: {len([o for o in ops if o.kind == 'conv'])} convolutions, {sum(o.weights for o in ops) + n.channels * n.classes:,} weights, "
              f"{sum(o.macs for o in ops) / 1e6:.2f} million products, sections {n.section_names()}")
