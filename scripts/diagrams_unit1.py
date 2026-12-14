"""Hand-drawn diagrams of unit 1.    python scripts/diagrams_unit1.py"""
import math
from pathlib import Path

from sketch import BLUE, GREEN, INK, PENCIL, RED, Sketch

OUT = Path(__file__).resolve().parent.parent / "01-foundations/images"


def ai_ml_dl():
    s = Sketch(720, 495, "Deep learning sits inside neural networks, inside machine learning, inside AI")
    s.oval(270, 248, 258, 236, INK)
    s.oval(270, 290, 214, 186, BLUE)
    s.oval(270, 334, 164, 134, GREEN)
    s.oval(270, 376, 120, 82, RED)
    s.text(270, 62, "Artificial intelligence", 27, INK, "middle")
    s.text(270, 89, "anything that acts smart", 19, PENCIL, "middle")
    s.text(270, 150, "Machine learning", 26, BLUE, "middle")
    s.text(270, 177, "learns from data", 19, PENCIL, "middle")
    s.text(270, 252, "Neural networks", 24, GREEN, "middle")
    s.text(270, 352, "Deep learning", 26, RED, "middle", marker=True)
    s.text(270, 383, "many layers", 19, INK, "middle")
    s.text(270, 412, "MLP, CNN, RNN", 19, INK, "middle")
    s.text(560, 150, "AI is also:", 22)
    for i, word in enumerate(["vision", "voice", "language", "robotics", "planning"]):
        s.text(572, 182 + 29 * i, "- " + word, 21)
    s.arrow(555, 135, 500, 105, PENCIL, bend=14)
    s.save(OUT / "ai-ml-dl.svg")


def learning_types():
    s = Sketch(720, 320, "Supervised: all labelled. Semi-supervised: a few labels. Unsupervised: no labels")
    low = [(38, 150), (62, 172), (45, 195), (80, 190), (70, 215), (100, 207), (52, 225), (92, 230)]
    high = [(105, 92), (130, 110), (148, 88), (160, 128), (135, 140), (175, 105), (120, 70), (178, 145)]
    for panel, name in enumerate(["supervised", "semi-supervised", "unsupervised"]):
        x0 = 12 + 238 * panel
        s.text(x0 + 108, 34, name, 26, INK, "middle")
        s.line(x0 + 14, 250, x0 + 206, 250)
        s.line(x0 + 16, 252, x0 + 16, 58)
        for k, (cluster, colour) in enumerate([(low, BLUE), (high, RED)]):
            for i, (px, py) in enumerate(cluster):
                known = panel == 0 or (panel == 1 and i == 2)
                if known and k == 0:
                    s.dot(x0 + px, py, 6, colour)
                elif known:
                    s.line(x0 + px - 6, py - 6, x0 + px + 6, py + 6, colour, 2.8)
                    s.line(x0 + px - 6, py + 6, x0 + px + 6, py - 6, colour, 2.8)
                else:
                    s.dot(x0 + px, py, 5.5, PENCIL, hollow=True)
    s.curve([(40, 78), (82, 128), (112, 180), (168, 196), (205, 232)], INK, 2.4)
    s.oval(2 * 238 + 80, 193, 52, 56, GREEN, dash="7 7")
    s.oval(2 * 238 + 154, 108, 52, 56, GREEN, dash="7 7")
    for panel, note in enumerate(["every point has its answer", "only a few do", "none: find the groups"]):
        s.text(120 + 238 * panel, 284, note, 20, INK, "middle")
    s.text(120, 309, "draw the boundary", 18, PENCIL, "middle")
    s.save(OUT / "learning-types.svg")


def ml_vs_dl():
    s = Sketch(720, 560, "Classic machine learning needs hand-made features; a deep network learns them")
    # classic machine learning
    s.text(20, 36, "classic machine learning", 27, BLUE)
    s.text(22, 98, "(x1, x2)", 24)
    s.arrow(108, 90, 160, 90)
    s.box(168, 62, 196, 58)
    s.text(266, 88, "radius, angle", 23, anchor="middle")
    s.text(266, 111, "features", 18, PENCIL, "middle")
    s.arrow(372, 90, 424, 90)
    s.box(432, 62, 150, 58)
    s.text(507, 99, "classifier", 23, anchor="middle")
    s.arrow(590, 90, 640, 90)
    s.text(650, 99, "0 or 1", 23)
    s.arrow(232, 158, 250, 128, RED, bend=-9)
    s.text(96, 180, "YOU invent these", 22, RED, marker=True)
    # deep learning
    s.text(20, 232, "deep learning", 27, RED)
    s.text(22, 312, "(x1, x2)", 24)
    s.arrow(108, 304, 160, 304)
    s.box(168, 250, 414, 108)
    layers = [(200, [284, 324]), (262, [268, 292, 316, 340]), (324, [268, 292, 316, 340]), (386, [284, 324])]
    for (xa, ya), (xb, yb) in zip(layers, layers[1:]):
        for y1 in ya:
            for y2 in yb:
                s.line(xa, y1, xb, y2, PENCIL, 0.9)
    for x, ys in layers:
        for y in ys:
            s.dot(x, y, 7, INK)
    s.text(490, 298, "learns the", 22, anchor="middle")
    s.text(490, 326, "features", 22, anchor="middle", marker=True)
    s.arrow(590, 304, 640, 304)
    s.text(650, 313, "0 or 1", 23)
    # how much data
    s.line(70, 530, 520, 530)
    s.arrow(72, 532, 72, 392)
    s.arrow(500, 530, 530, 530)
    s.text(300, 554, "amount of data", 20, INK, "middle")
    s.text(52, 512, "how good", 20, INK, angle=-90)
    curves = [("simple statistics", PENCIL, [(76, 508), (140, 481), (240, 470), (360, 468), (500, 467)]),
              ("classic ML", BLUE, [(76, 510), (150, 470), (260, 450), (380, 443), (500, 441)]),
              ("shallow net", GREEN, [(76, 514), (170, 470), (280, 436), (390, 422), (500, 417)]),
              ("deep net", RED, [(76, 520), (190, 486), (300, 448), (400, 414), (500, 386)])]
    for name, colour, points in curves:
        s.curve(points, colour, 2.6)
        s.text(534, points[-1][1] + 7, name, 20, colour)
    s.text(92, 408, "little data: simple can win", 19)
    s.arrow(100, 418, 112, 484, PENCIL, bend=10)
    s.save(OUT / "ml-vs-dl.svg")


def network_families():
    s = Sketch(720, 500, "Families of networks: spatial, sequential, generative and structural data")
    s.line(360, 22, 360, 478, PENCIL, 1.4)
    s.line(22, 250, 698, 250, PENCIL, 1.4)
    # spatial: a kernel over pixels
    s.text(24, 36, "images: neighbours matter", 23, BLUE)
    for i in range(7):
        s.line(40, 58 + 22 * i, 172, 58 + 22 * i, PENCIL, 1.2)
        s.line(40 + 22 * i, 58, 40 + 22 * i, 190, PENCIL, 1.2)
    s.box(62, 80, 66, 66, RED, 3)
    s.arrow(132, 112, 232, 112, RED)
    for i in range(4):
        s.line(240, 90 + 22 * i, 306, 90 + 22 * i)
        s.line(240 + 22 * i, 90, 240 + 22 * i, 156)
    s.text(184, 222, "CNN, capsule nets", 23, INK, "middle", marker=True)
    # sequential: a loop
    s.text(384, 36, "sequences: order matters", 23, GREEN)
    for i, word in enumerate(["x1", "x2", "x3", "x4"]):
        x = 390 + 82 * i
        s.box(x, 92, 46, 40, GREEN)
        s.text(x + 23, 120, "h", 22, anchor="middle")
        s.arrow(x + 23, 164, x + 23, 137)
        s.text(x + 23, 188, word, 21, anchor="middle")
        if i < 3:
            s.arrow(x + 49, 112, x + 79, 112, GREEN)
    s.text(540, 222, "RNN, LSTM, GRU, Transformer", 21, INK, "middle", marker=True)
    # generative: noise in, sample out
    s.text(24, 284, "make new samples", 23, RED)
    for _ in range(70):
        s.dot(s.rng.uniform(36, 100), s.rng.uniform(320, 400), 1.8, PENCIL)
    s.text(68, 428, "noise", 20, anchor="middle")
    s.arrow(108, 360, 150, 360)
    s.box(158, 328, 62, 64, RED)
    s.text(189, 370, "G", 30, anchor="middle")
    s.arrow(228, 360, 268, 360)
    s.box(276, 325, 70, 70)
    s.oval(311, 353, 17, 17)
    s.curve([(283, 392), (298, 376), (311, 372), (326, 377), (339, 392)])
    s.text(311, 428, "new face", 20, anchor="middle")
    s.text(184, 472, "GAN, VAE", 23, INK, "middle", marker=True)
    # structural: a graph with a skip connection
    s.text(384, 284, "connections matter", 23, INK)
    nodes = [(402, 372), (470, 372), (538, 372), (606, 372), (674, 372)]
    for (x1, y1), (x2, y2) in zip(nodes, nodes[1:]):
        s.arrow(x1 + 13, y1, x2 - 13, y2, INK, head=8)
    s.arrow(470, 357, 606, 357, RED, bend=-52)
    s.text(538, 312, "skip", 20, RED, "middle")
    for x, y in nodes:
        s.oval(x, y, 11, 11)
    s.line(470, 384, 538, 428, PENCIL)
    s.line(538, 428, 606, 384, PENCIL)
    s.oval(538, 430, 11, 11, PENCIL)
    s.text(540, 472, "GNN, ResNet", 23, INK, "middle", marker=True)
    s.save(OUT / "network-families.svg")


def which_network():
    s = Sketch(720, 560, "Choose the network from what one sample of the data looks like")
    s.text(20, 38, "one sample of my data is...", 29, INK, marker=True)
    rows = [("a row of a table", "MLP", "Linear + ReLU", BLUE),
            ("an image", "CNN", "few images? pretrained ResNet", RED),
            ("a time series", "LSTM / GRU", "long ones: not a plain RNN", GREEN),
            ("text with far-apart links", "Transformer", "self-attention: BERT, GPT", INK),
            ("an image cut in patches", "ViT", "needs much data, or pretraining", INK)]
    for i, (what, net, note, colour) in enumerate(rows):
        y = 106 + 100 * i
        s.text(104, y + 8, what, 22)
        s.arrow(372, y, 440, y, colour, bend=(-1) ** i * 5)
        s.text(458, y + 6, net, 30, colour)
        s.text(458, y + 34, note, 18, PENCIL)
        if i < 4:
            s.line(24, y + 56, 696, y + 56, PENCIL, 0.8, dash="2 9")
    # little drawings
    s.box(26, 84, 62, 46, BLUE)
    for x in (47, 68):
        s.line(x, 84, x, 130, BLUE, 1.4)
    s.line(26, 100, 88, 100, BLUE, 1.4)
    s.box(28, 178, 58, 52, RED)
    s.oval(70, 193, 7, 7, RED)
    s.curve([(30, 227), (44, 205), (55, 218), (66, 208), (84, 227)], RED)
    s.curve([(24, 320), (34, 290), (44, 312), (54, 280), (66, 305), (76, 292), (90, 300)], GREEN, 2.4)
    for i, length in enumerate([62, 48, 58]):
        s.curve([(26 + 9 * k, 386 + 17 * i + 3 * math.sin(k * 2.1 + i)) for k in range(length // 9 + 1)], INK, 2)
    for r in range(3):
        for c in range(3):
            s.box(28 + 21 * c, 476 + 21 * r, 15, 15, INK, 1.5)
    s.save(OUT / "which-network.svg")


def pytorch_blocks():
    s = Sketch(720, 640, "A PyTorch program: imports, data, model, training loop, evaluation")

    def step(n, y, name, colour=INK):
        s.oval(40, y - 8, 19, 19, colour)
        s.text(40, y + 1, str(n), 25, colour, "middle")
        s.text(76, y + 1, name, 29, colour)

    step(1, 44, "import")
    s.text(270, 44, "torch, nn, optim, DataLoader", 22)
    s.arrow(40, 68, 40, 100, PENCIL)
    step(2, 128, "data")
    s.text(270, 122, "Dataset  and  DataLoader", 22)
    s.text(270, 150, "600 points: 336 train, 84 val, 180 test", 20, PENCIL)
    s.text(270, 176, "batches of 32: X (32, 2), y (32,)", 20, PENCIL)
    s.arrow(40, 154, 40, 204, PENCIL)
    step(3, 234, "model")
    s.text(270, 228, "Linear(2, 12), ReLU, Linear(12, 2)", 22)
    s.text(270, 256, "layers in __init__, route in forward()", 20, PENCIL)
    s.arrow(40, 260, 40, 330, PENCIL)
    step(4, 362, "train", RED)
    cx, cy = 440, 402
    words = [("zero_grad", -90), ("forward", -18), ("loss", 54), ("backward", 126), ("step", 198)]
    for word, degrees in words:
        a = math.radians(degrees)
        s.text(cx + 138 * math.cos(a), cy + 100 * math.sin(a) + 8, word, 25, RED, "middle")
    for start in (-68, 8, 80, 150, 222):
        arc = [(cx + 100 * math.cos(math.radians(start + d)), cy + 78 * math.sin(math.radians(start + d)))
               for d in (0, 9, 18, 27)]
        s.curve(arc[:-1], INK, 2)
        s.arrow(*arc[-2], *arc[-1], INK, head=10)
    s.text(cx, cy + 2, "for every", 20, INK, "middle")
    s.text(cx, cy + 24, "batch", 20, INK, "middle")
    s.text(72, 420, "val loss after", 20, PENCIL)
    s.text(72, 446, "each epoch", 20, PENCIL)
    s.arrow(40, 390, 40, 552, PENCIL)
    step(5, 582, "test + save")
    s.text(270, 576, "model.eval()  and  no_grad()", 22)
    s.text(270, 604, "accuracy on 180 new points", 20, PENCIL)
    s.text(270, 630, "torch.save(model.state_dict(), ...)", 20, PENCIL)
    s.save(OUT / "pytorch-blocks.svg")


def tensors():
    s = Sketch(720, 370, "A scalar, a vector and a batch of samples with their labels")
    s.text(64, 40, "scalar", 27, anchor="middle")
    s.box(34, 96, 60, 48)
    s.text(64, 128, "5.0", 23, anchor="middle")
    s.text(64, 182, "shape ()", 20, PENCIL, "middle")
    s.text(228, 40, "vector", 27, anchor="middle")
    s.box(156, 96, 144, 48)
    s.line(228, 96, 228, 144)
    s.text(192, 128, "0.3", 23, anchor="middle")
    s.text(264, 128, "-1.2", 23, anchor="middle")
    s.text(228, 182, "shape (2,)", 20, PENCIL, "middle")
    s.text(470, 40, "a batch", 27, anchor="middle", marker=True)
    s.text(428, 72, "x1", 20, BLUE, "middle")
    s.text(512, 72, "x2", 20, BLUE, "middle")
    rows = [("0.41", "-1.03", "0"), ("-0.27", "0.88", "1"), ("1.12", "0.05", "1"), ("-0.65", "-0.39", "0")]
    s.box(386, 84, 168, 180, BLUE)
    s.line(470, 84, 470, 264, BLUE, 1.4)
    s.box(606, 84, 62, 180, RED)
    s.text(637, 72, "y", 20, RED, "middle")
    for i, (a, b, label) in enumerate(rows):
        y = 114 + 34 * i
        s.text(428, y, a, 21, anchor="middle")
        s.text(512, y, b, 21, anchor="middle")
        s.text(637, y, label, 21, anchor="middle")
        s.line(386, y + 11, 554, y + 11, PENCIL, 1)
        s.line(606, y + 11, 668, y + 11, PENCIL, 1)
    for x in (428, 512, 637):
        for k in range(3):
            s.dot(x, 236 + 9 * k, 2, INK)
    s.text(470, 296, "X: (32, 2) float32", 21, BLUE, "middle")
    s.text(637, 296, "(32,) long", 21, RED, "middle")
    s.arrow(330, 236, 380, 215, PENCIL, bend=10)
    s.text(322, 264, "one row =", 20, anchor="middle")
    s.text(322, 289, "one sample", 20, anchor="middle")
    s.text(360, 345, "the batch dimension always goes first", 23, INK, "middle")
    s.save(OUT / "tensors.svg")


if __name__ == "__main__":
    for draw in (ai_ml_dl, learning_types, ml_vs_dl, network_families, which_network, pytorch_blocks, tensors):
        draw()
