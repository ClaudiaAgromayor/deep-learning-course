"""Hand-drawn diagrams of units 2, 3 and 4.    python scripts/diagrams_units2_4.py"""
import math
from pathlib import Path

from sketch import BLUE, GREEN, INK, PENCIL, RED, Sketch

ROOT = Path(__file__).resolve().parent.parent
NN = ROOT / "02-neural-networks/images"
TRAIN = ROOT / "03-training/images"
CNN = ROOT / "04-cnn/images"


# ---------------------------------------------------------------- unit 2
def timeline():
    s = Sketch(720, 300, "Good years and AI winters from 1943 to today")
    eras = [("first ideas", 20, 140, INK, "1943 to 1969"), ("winter", 140, 250, BLUE, "XOR, 1969"),
            ("backprop", 250, 390, GREEN, "1986"), ("winter", 390, 480, BLUE, "1990s"),
            ("deep learning", 480, 700, RED, "2012 to now")]
    s.arrow(14, 160, 710, 160)
    for name, a, b, colour, when in eras:
        s.line(a + 4, 144, a + 4, 176, PENCIL, 1.5)
        if name == "winter":
            s.hatch(a + 10, 130, b - a - 14, 24, BLUE, 9)
        s.text((a + b) / 2, 112, name, 22, colour, "middle", marker=name == "deep learning")
        s.text((a + b) / 2, 196, when, 18, PENCIL, "middle")
    for x, label in [(520, "AlexNet"), (600, "Transformer"), (668, "ChatGPT")]:
        s.dot(x, 160, 4.5, RED)
        s.arrow(x, 232 + (x == 600) * 34, x, 208, PENCIL, head=7)
        s.text(x, 254 + (x == 600) * 34, label, 19, RED, "middle")
    s.text(20, 40, "it has not been a straight road", 26)
    s.save(NN / "timeline.svg")


def neuron():
    s = Sketch(720, 320, "A neuron: inputs times weights, plus a bias")
    for y, name, value, weight in [(80, "x1", "2.0", "w1 = 0.5"), (230, "x2", "-1.0", "w2 = 1.5")]:
        s.oval(70, y, 32, 32, BLUE)
        s.text(70, y + 9, value, 25, BLUE, "middle")
        s.text(70, y - 46, name, 23, anchor="middle")
        s.arrow(106, y, 298, 160 + (y - 160) * 0.18)
        s.text(190, y + (-4 if y < 160 else 22), weight, 22, RED, "middle")
    s.oval(345, 160, 44, 44)
    s.text(345, 172, "sum", 28, anchor="middle")
    s.arrow(345, 268, 345, 210, GREEN)
    s.text(345, 296, "bias b = 0.25", 22, GREEN, "middle")
    s.arrow(393, 160, 486, 160)
    s.label_box(492, 134, 100, 52, "-0.25", INK, 26)
    s.text(542, 214, "z", 24, anchor="middle")
    s.text(415, 46, "0.5×2 + 1.5×(-1) + 0.25", 24, marker=True)
    s.text(415, 78, "training only changes w and b", 19, PENCIL)
    s.save(NN / "neuron.svg")


def layer():
    s = Sketch(720, 360, "A layer: many neurons read the same two inputs")
    ys = [52, 112, 172, 292]
    for y_in, name in [(130, "x1"), (220, "x2")]:
        s.oval(90, y_in, 26, 26, BLUE)
        s.text(90, y_in + 8, name, 22, BLUE, "middle")
        for y in ys:
            s.line(118, y_in, 318, y, PENCIL, 1.2)
    for y in ys:
        s.oval(342, y, 23, 23)
    for k in range(3):
        s.dot(342, 218 + 16 * k, 3)
    s.text(342, 346, "64 neurons", 23, anchor="middle")
    s.text(90, 290, "2 inputs", 23, BLUE, "middle")
    s.text(420, 90, "nn.Linear(2, 64)", 27, marker=True)
    s.text(420, 150, "W has shape (64, 2)", 22)
    s.text(420, 182, "b has shape (64,)", 22)
    s.text(420, 232, "2×64 + 64 = 192", 24, RED)
    s.text(420, 262, "numbers to learn", 20, PENCIL)
    s.save(NN / "layer.svg")


def why_activation():
    s = Sketch(720, 350, "Without an activation the boundary is a straight line; with ReLU it bends")
    for x0, title, colour in [(20, "only linear layers", INK), (390, "with ReLU in between", RED)]:
        s.text(x0 + 150, 36, title, 24, colour, "middle")
        cx, cy = x0 + 150, 180
        for i in range(12):
            a = i * math.pi / 6
            s.dot(cx + 42 * math.cos(a) * (0.5 if i % 2 else 1), cy + 42 * math.sin(a) * (0.5 if i % 2 else 1), 6, BLUE)
            s.line(cx + 112 * math.cos(a) - 6, cy + 108 * math.sin(a) - 6,
                   cx + 112 * math.cos(a) + 6, cy + 108 * math.sin(a) + 6, RED, 2.6)
            s.line(cx + 112 * math.cos(a) - 6, cy + 108 * math.sin(a) + 6,
                   cx + 112 * math.cos(a) + 6, cy + 108 * math.sin(a) - 6, RED, 2.6)
    s.line(40, 280, 300, 95, INK, 2.8)
    s.oval(540, 180, 76, 73, GREEN)
    s.text(170, 330, "it can't separate them", 21, PENCIL, "middle")
    s.text(540, 330, "the boundary bends", 21, PENCIL, "middle", marker=True)
    s.save(NN / "why-activation.svg")


def activations():
    s = Sketch(720, 500, "Common activation functions")
    sigmoid = lambda z: 1 / (1 + math.exp(-z))
    gelu = lambda z: z * 0.5 * (1 + math.erf(z / math.sqrt(2)))
    panels = [("step", lambda z: 1.0 if z >= 0 else 0.0, (-0.4, 1.4), "the old perceptron"),
              ("sigmoid", sigmoid, (-0.4, 1.4), "0 to 1"),
              ("tanh", math.tanh, (-1.3, 1.3), "-1 to 1"),
              ("ReLU", lambda z: max(0, z), (-1, 4), "the default"),
              ("Leaky ReLU", lambda z: z if z > 0 else 0.12 * z, (-1, 4), "small leak if z < 0"),
              ("GELU", gelu, (-1, 4), "used in Transformers")]
    for i, (name, f, ylim, note) in enumerate(panels):
        x0, y0 = 30 + 232 * (i % 3), 190 + 240 * (i // 3)
        zero = y0 - 130 * (0 - ylim[0]) / (ylim[1] - ylim[0])
        s.line(x0, zero, x0 + 196, zero, PENCIL, 1.3)
        s.line(x0 + 98, y0 + 4, x0 + 98, y0 - 136, PENCIL, 1.3)
        if name == "step":  # two flat pieces, not one slanted curve
            s.plot(x0, y0, 96, 130, f, (-4, -0.01), ylim, BLUE, 3)
            s.plot(x0 + 98, y0, 98, 130, f, (0, 4), ylim, BLUE, 3)
        else:
            s.plot(x0, y0, 196, 130, f, (-4, 4), ylim, RED if name == "ReLU" else BLUE, 3)
        s.text(x0 + 98, y0 - 152, name, 25, anchor="middle", marker=name == "ReLU")
        s.text(x0 + 98, y0 + 34, note, 19, PENCIL, "middle")
    s.save(NN / "activations.svg")


def xor():
    s = Sketch(720, 340, "XOR cannot be split by one line, but two lines do it")
    for x0, title in [(30, "one neuron = one line"), (390, "two hidden neurons")]:
        s.text(x0 + 140, 34, title, 24, anchor="middle")
        s.axes(x0 + 30, 270, 240, 200, "x1", "x2")
        for x1, x2 in [(0, 0), (1, 0), (0, 1), (1, 1)]:
            px, py = x0 + 70 + 140 * x1, 240 - 130 * x2
            if x1 != x2:
                s.dot(px, py, 10, BLUE)
            else:
                s.oval(px, py, 10, 10, RED)
    s.line(62, 200, 250, 62, INK, 2.6)
    s.text(188, 204, "wrong side", 19, RED, "middle")
    s.arrow(206, 212, 231, 232, RED, head=8)
    s.line(428, 170, 560, 262, GREEN, 3)
    s.line(500, 74, 650, 180, GREEN, 3)
    s.text(548, 176, "1 in here", 21, GREEN, "middle", angle=35, marker=True)
    s.text(360, 326, "full dot: output 1      ring: output 0", 20, PENCIL, "middle")
    s.save(NN / "xor.svg")


def forward_pass():
    s = Sketch(720, 240, "Shapes through the forward pass of a 2-64-2 network")
    boxes = [(14, "X batch", "(32, 2)", BLUE), (186, "fc1 + ReLU", "(32, 64)", INK),
             (366, "fc2", "(32, 2) logits", INK), (556, "argmax", "(32,) classes", GREEN)]
    for i, (x, name, shape, colour) in enumerate(boxes):
        s.label_box(x, 56, 138, 66, name, colour, 23)
        s.text(x + 69, 154, shape, 21, PENCIL, "middle")
        if i < 3:
            s.arrow(x + 142, 89, boxes[i + 1][0] - 4, 89)
    s.text(360, 210, "softmax would not change which class wins", 22, INK, "middle", marker=True)
    s.save(NN / "forward-pass.svg")


def skip_connection():
    s = Sketch(720, 300, "A plain chain of layers and the same chain with a skip connection")
    for y, title in [(84, "nn.Sequential: one path"), (226, "your own forward(): a shortcut")]:
        s.text(16, y - (46 if y < 150 else 70), title, 23)
        for i, name in enumerate(["layer 1", "layer 2", "layer 3"]):
            s.label_box(90 + 190 * i, y - 24, 110, 48, name)
        for a, b in [(34, 86), (204, 276), (394, 466), (584, 650)]:
            s.arrow(a, y, b, y)
        s.text(14, y + 7, "x", 24)
        s.text(664, y + 7, "y", 24)
    s.curve([(236, 224), (248, 188), (336, 176), (422, 188), (434, 218)], RED, 3)
    s.arrow(428, 202, 434, 222, RED, 3)
    s.oval(434, 226, 13, 13, RED)
    s.text(434, 234, "+", 24, RED, "middle")
    s.text(590, 178, "y = F(x) + x", 24, RED, "middle", marker=True)
    s.text(360, 284, "both sides of the + need the same shape", 20, PENCIL, "middle")
    s.save(NN / "skip-connection.svg")


def backprop():
    s = Sketch(720, 330, "Forward computes the values, backward passes the gradient back")
    nodes = [(16, "x = 2", "input"), (196, "z = 6", "w × x"), (382, "ŷ = 6", "ReLU(z)"), (566, "L = 4", "(ŷ - 4)²")]
    for x, value, how in nodes:
        s.label_box(x, 108, 134, 66, value, INK, 26, how)
    for x in (154, 336, 522):
        s.arrow(x, 126, x + 38, 126, BLUE)
    s.text(196, 66, "w = 3", 25, GREEN, marker=True)
    s.arrow(232, 76, 240, 102, GREEN)
    for x, grad in [(522, "4"), (336, "× 1")]:
        s.arrow(x + 38, 158, x, 158, RED)
        s.text(x + 20, 214, grad, 25, RED, "middle")
    s.text(578, 214, "dL/dŷ = 4", 20, RED)
    s.arrow(232, 180, 232, 236, RED)
    s.text(232, 268, "× x = 2", 25, RED, "middle")
    s.text(360, 36, "forward: compute", 23, BLUE, "middle")
    s.text(520, 270, "w.grad = 4 × 1 × 2 = 8", 25, RED, "middle", marker=True)
    s.text(360, 312, "backward: multiply the slopes, from the loss to the weight", 21, PENCIL, "middle")
    s.save(NN / "backprop.svg")


# ---------------------------------------------------------------- unit 3
def training_loop():
    s = Sketch(720, 440, "One training step: zero_grad, forward, loss, backward, step")
    steps = [("1  zero_grad()", "forget the old gradients", 76, 40), ("2  y = model(X)", "make a guess", 394, 40),
             ("3  loss = criterion(y, t)", "how wrong was it?", 456, 196),
             ("4  loss.backward()", "who is to blame?", 236, 340),
             ("5  optimizer.step()", "nudge the weights", 14, 196)]
    for text, note, x, y in steps:
        s.label_box(x, y, 250, 68, text, INK, 21, note)
    s.arrow(330, 74, 388, 74, RED, 2.6)
    s.arrow(580, 114, 600, 190, RED, 2.6, bend=-12)
    s.arrow(560, 270, 494, 366, RED, 2.6, bend=-14)
    s.arrow(230, 366, 150, 272, RED, 2.6, bend=-14)
    s.arrow(110, 190, 150, 114, RED, 2.6, bend=-12)
    s.text(360, 196, "once per batch", 25, RED, "middle", marker=True)
    s.text(360, 228, "11 times per epoch", 20, PENCIL, "middle")
    s.text(360, 438 - 8, "after the last batch: check the validation loss", 20, PENCIL, "middle")
    s.save(TRAIN / "training-loop.svg")


def dataloader():
    s = Sketch(720, 330, "The DataLoader shuffles the samples and serves them in batches")
    s.text(90, 36, "your data", 24, anchor="middle")
    s.cells(40, 56, [[i] for i in range(6)], cw=100, ch=34, color=INK)
    s.text(90, 290, "6 samples", 19, PENCIL, "middle")
    s.arrow(150, 158, 262, 158, RED)
    s.text(206, 138, "shuffle", 22, RED, "middle")
    s.text(206, 190, "DataLoader", 19, PENCIL, "middle")
    for k, batch in enumerate([[4, 1], [5, 0], [2, 3]]):
        y = 56 + 78 * k
        s.cells(280, y, [[v] for v in batch], cw=96, ch=30, color=BLUE)
        s.text(394, y + 37, f"batch {k + 1}", 22, BLUE)
    s.text(590, 120, "336 samples,", 23, anchor="middle")
    s.text(590, 150, "batches of 32:", 23, anchor="middle")
    s.text(590, 196, "11 updates", 30, RED, "middle", marker=True)
    s.text(590, 228, "(the last one has 16)", 19, PENCIL, "middle")
    s.text(360, 316, "one epoch = every sample seen once", 21, INK, "middle")
    s.save(TRAIN / "dataloader.svg")


def lr_curves():
    s = Sketch(720, 340, "Loss curves for learning rates that are too small, good and too large")
    s.axes(60, 280, 440, 250, "epochs", "loss")
    curves = [("too small", BLUE, lambda t: 0.85 - 0.022 * t), ("good", GREEN, lambda t: 0.08 + 0.77 * math.exp(-t / 4)),
              ("too high", INK, lambda t: 0.45 + 0.4 * math.exp(-t) + 0.07 * math.sin(2.4 * t)),
              ("far too high", RED, lambda t: 0.8 + 0.035 * t * t)]
    for _, colour, f in curves:
        s.plot(64, 280, 420, 250, f, (0, 20) if colour != RED else (0, 3.2), (0, 1.2), colour, 2.8, 40)
    s.text(150, 48, "far too high", 22, RED)
    s.text(504, 154, "too high", 22, INK)
    s.text(504, 192, "too small", 22, BLUE)
    s.text(504, 264, "good", 22, GREEN, marker=True)
    s.save(TRAIN / "lr-curves.svg")


def optimizers():
    s = Sketch(720, 370, "SGD, momentum and Adam walking down the same valley")

    def walk(kind, steps=30):
        x = [-4.0, 1.5]
        v, m, q = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]
        path = [tuple(x)]
        for t in range(1, steps + 1):
            g = [x[0], 10 * x[1]]
            for i in range(2):
                if kind == "SGD":
                    x[i] -= 0.18 * g[i]
                elif kind == "momentum":
                    v[i] = 0.8 * v[i] + g[i]
                    x[i] -= 0.04 * v[i]
                else:
                    m[i] = 0.9 * m[i] + 0.1 * g[i]
                    q[i] = 0.999 * q[i] + 0.001 * g[i] ** 2
                    x[i] -= 0.35 * (m[i] / (1 - 0.9 ** t)) / (math.sqrt(q[i] / (1 - 0.999 ** t)) + 1e-8)
            path.append(tuple(x))
        return path

    for k, (kind, colour, note) in enumerate([("SGD", BLUE, "zigzags"), ("momentum", GREEN, "gains speed"),
                                              ("Adam", RED, "a step size per weight")]):
        cx, cy = 150 + 232 * k, 180
        for r in (1.0, 0.66, 0.36):
            s.oval(cx - 4, cy, 104 * r, 62 * r, PENCIL, 1.3)
        s.text(cx, 40, kind, 27, colour, "middle")
        points = [(cx - 4 + 24 * px, cy - 62 * py) for px, py in walk(kind)]
        for (x1, y1), (x2, y2) in zip(points, points[1:]):
            s.line(x1, y1, x2, y2, colour, 2)
        for px, py in points[:12]:
            s.dot(px, py, 2.8, colour)
        s.dot(cx - 4, cy, 5, INK)
        s.text(cx, 318, note, 20, PENCIL, "middle")
    s.text(360, 356, "same valley, same start, 30 steps each; the black dot is the minimum", 19, INK, "middle")
    s.save(TRAIN / "optimizers.svg")


def overfitting():
    s = Sketch(720, 340, "Validation loss starts to rise while training loss keeps falling")
    s.axes(70, 280, 600, 250, "epochs", "loss")
    train = lambda t: 0.12 + 0.8 * math.exp(-t / 5)
    val = lambda t: train(t) + 0.06 + 0.0016 * max(t - 8, 0) ** 2
    s.plot(74, 280, 540, 250, train, (0, 30), (0, 1.1), BLUE, 3)
    s.plot(74, 280, 540, 250, val, (0, 30), (0, 1.1), RED, 3)
    s.text(624, 246, "train", 23, BLUE)
    s.text(624, 80, "val", 23, RED)
    s.line(278, 40, 278, 280, GREEN, 2.4, dash="7 8")
    s.text(278, 34, "stop here", 25, GREEN, "middle", marker=True)
    s.text(440, 100, "from here it memorises", 22, INK, "middle")
    s.arrow(456, 112, 500, 190, PENCIL, bend=-12)
    s.save(TRAIN / "overfitting.svg")


def train_eval():
    s = Sketch(720, 300, "Dropout switches neurons off only in training mode")
    for x0, title, note, colour in [(30, "model.train()", "half off at random, the rest × 2", RED),
                                    (390, "model.eval()", "everything on, no scaling", GREEN)]:
        s.text(x0 + 150, 36, title, 28, colour, "middle")
        for r, row in enumerate([3, 4, 2]):
            for c in range(row):
                px, py = x0 + 150 + (c - (row - 1) / 2) * 68, 80 + 66 * r
                s.oval(px, py, 21, 21)
                if colour == RED and (r, c) in {(0, 1), (1, 0), (1, 3), (2, 1)}:
                    s.line(px - 18, py - 18, px + 18, py + 18, RED, 3)
                    s.line(px - 18, py + 18, px + 18, py - 18, RED, 3)
        s.text(x0 + 150, 280, note, 21, PENCIL, "middle")
    s.line(360, 24, 360, 280, PENCIL, 1.4)
    s.save(TRAIN / "dropout.svg")


# ---------------------------------------------------------------- unit 4
def image_tensors():
    s = Sketch(720, 300, "A grey image, a colour image and a batch of images")
    s.cells(30, 70, [[0, 30, 200], [12, 90, 240], [5, 60, 150]], cw=46, ch=40,
            shade=lambda r, c: PENCIL if (r, c) in {(0, 0), (1, 0), (2, 0), (0, 1)} else None)
    s.text(99, 40, "grey", 26, anchor="middle")
    s.text(99, 232, "(H, W)", 23, anchor="middle")
    for k, colour in enumerate([RED, GREEN, BLUE]):
        s.box(268 + 22 * k, 62 + 22 * k, 108, 108, colour, fill="#fffdf8")
    s.text(343, 40, "colour", 26, anchor="middle")
    s.text(343, 266, "(3, H, W)", 23, anchor="middle")
    for n in range(3):
        for k, colour in enumerate([RED, GREEN, BLUE]):
            s.box(486 + 62 * n + 10 * k, 66 + 26 * n + 10 * k, 66, 66, colour, fill="#fffdf8")
    s.text(590, 40, "batch", 26, anchor="middle")
    s.text(590, 266, "(N, C, H, W)", 25, anchor="middle", marker=True)
    s.save(CNN / "image-tensors.svg")


def dense_vs_conv():
    s = Sketch(720, 330, "A dense layer needs millions of weights, a convolution needs a handful")
    s.text(170, 36, "dense layer", 27, BLUE, "middle")
    for i in range(5):
        for j in range(4):
            s.line(70, 74 + 42 * i, 270, 92 + 48 * j, PENCIL, 1)
        s.dot(70, 74 + 42 * i, 8, BLUE)
    for j in range(4):
        s.oval(276, 92 + 48 * j, 11, 11)
    s.text(170, 280, "every pixel to every neuron", 20, PENCIL, "middle")
    s.text(170, 312, "150 million weights", 25, BLUE, "middle", marker=True)
    s.line(360, 24, 360, 310, PENCIL, 1.4)
    s.text(540, 36, "convolution", 27, RED, "middle")
    s.cells(392, 70, [[""] * 6 for _ in range(6)], cw=28, ch=28, color=PENCIL)
    s.box(420, 98, 84, 84, RED, 3.2)
    s.arrow(510, 140, 604, 140, RED)
    s.cells(610, 100, [[""] * 3 for _ in range(3)], cw=28, ch=28)
    s.text(540, 280, "one small filter, reused everywhere", 20, PENCIL, "middle")
    s.text(540, 312, "9 weights per filter and channel", 23, RED, "middle", marker=True)
    s.save(CNN / "dense-vs-conv.svg")


def edge_kernel():
    s = Sketch(720, 330, "A vertical edge kernel slides over an image")
    image = [[0, 0, 9, 9, 0, 0] for _ in range(6)]
    kernel = [[-1, 0, 1]] * 3
    out = [[sum(image[r + i][c + j] * kernel[i][j] for i in range(3) for j in range(3)) for c in range(4)]
           for r in range(4)]
    s.text(125, 36, "image", 24, anchor="middle")
    s.cells(20, 60, image, cw=35, ch=35, size=19, shade=lambda r, c: PENCIL if image[r][c] else None)
    s.box(20, 60, 105, 105, RED, 3.2)
    s.text(348, 36, "kernel", 24, RED, "middle")
    s.cells(285, 110, kernel, cw=42, ch=38, color=RED, size=22)
    s.text(258, 174, "*", 40, anchor="middle")
    s.arrow(422, 166, 470, 166)
    s.text(590, 36, "feature map", 24, anchor="middle")
    s.cells(490, 80, out, cw=50, ch=44, size=21,
            shade=lambda r, c: RED if out[r][c] > 0 else BLUE if out[r][c] < 0 else None)
    s.text(360, 312, "big numbers where the values jump: that is an edge", 22, INK, "middle", marker=True)
    s.save(CNN / "edge-kernel.svg")


def stride_padding():
    s = Sketch(720, 360, "Padding adds a border of zeros and stride sets the jump of the filter")
    padded = [[0 if r in (0, 6) or c in (0, 6) else "" for c in range(7)] for r in range(7)]
    s.cells(40, 46, padded, cw=38, ch=38, size=18, color=PENCIL,
            shade=lambda r, c: PENCIL if padded[r][c] == 0 else None)
    s.box(40, 46, 114, 114, RED, 3.2)
    s.box(116, 46, 114, 114, BLUE, 3.2)
    s.arrow(96, 28, 172, 28, BLUE)
    s.text(180, 34, "stride 2", 20, BLUE)
    s.text(173, 342, "5×5 input + padding 1", 22, anchor="middle")
    s.arrow(328, 178, 420, 178)
    s.cells(446, 118, [["", "", ""] for _ in range(3)], cw=40, ch=40)
    s.hatch(448, 120, 36, 36, RED, 6)
    s.hatch(488, 120, 36, 36, BLUE, 6)
    s.text(506, 268, "3×3 output", 22, anchor="middle")
    s.text(590, 66, "size =", 26, anchor="middle")
    s.text(590, 98, "(5 + 2 - 3) / 2 + 1", 22, anchor="middle", marker=True)
    s.save(CNN / "stride-padding.svg")


def pooling():
    s = Sketch(720, 300, "Max pooling keeps the largest value of each window, average pooling the mean")
    grid = [[1, 2, 3, 4], [5, 8, 2, 1], [3, 1, 9, 2], [0, 4, 2, 6]]
    tint = lambda r, c: [[RED, BLUE], [GREEN, PENCIL]][r // 2][c // 2]
    s.cells(40, 60, grid, cw=46, ch=46, size=23, shade=tint)
    s.text(132, 40, "feature map", 23, anchor="middle")
    for y, name, values, colour in [(40, "max", [[8, 4], [4, 9]], RED), (184, "average", [[4, 2.5], [2, 4.75]], BLUE)]:
        s.arrow(240, 152, 372, y + 48, colour, bend=8 if y < 100 else -8)
        s.cells(390, y + 4, values, cw=56, ch=44, size=23, color=colour)
        s.text(530, y + 56, name, 28, colour)
    s.text(132, 282, "2×2 windows, stride 2", 20, PENCIL, "middle")
    s.text(600, 282, "no weights", 24, anchor="middle", marker=True)
    s.save(CNN / "pooling.svg")


def filter_volume():
    s = Sketch(720, 300, "One filter has a kernel for every input channel and produces one map")
    for k, colour in enumerate([BLUE, GREEN, RED]):
        x, y = 70 - 24 * k, 66 + 24 * k
        s.box(x, y, 120, 120, colour, fill="#fffdf8")
    s.box(34, 126, 46, 46, INK, 2.6)
    s.text(116, 40, "3 channels in", 23, anchor="middle")
    for k, colour in enumerate([BLUE, GREEN, RED]):
        s.cells(300 - 14 * k, 92 + 14 * k, [[""] * 3 for _ in range(3)], cw=24, ch=24, color=colour)
    s.arrow(194, 150, 258, 150)
    s.text(322, 40, "1 filter = 3 kernels", 23, anchor="middle")
    s.text(322, 232, "multiply, add the 27,", 20, PENCIL, "middle")
    s.text(322, 258, "add the bias", 20, PENCIL, "middle")
    s.arrow(384, 150, 468, 150)
    s.box(480, 90, 110, 110)
    s.dot(505, 115, 6, RED)
    s.text(535, 40, "1 map out", 23, anchor="middle")
    s.text(612, 140, "32 filters", 24, RED)
    s.text(612, 170, "32 maps", 24, RED, marker=True)
    s.text(360, 292, "parameters of the layer: (k × k × channels in + 1) × filters", 21, INK, "middle")
    s.save(CNN / "filter.svg")


def receptive_field():
    s = Sketch(720, 320, "After two 3x3 convolutions one value depends on 5 input pixels in each direction")
    rows = [("after conv 2", 70, 1), ("after conv 1", 160, 3), ("input", 250, 5)]
    for name, y, lit in rows:
        s.text(30, y + 8, name, 22)
        for i in range(7):
            x = 230 + 56 * i
            s.box(x, y - 18, 36, 36)
            if abs(i - 3) <= lit // 2:
                s.hatch(x + 2, y - 16, 32, 32, RED, 6)
    for i in (-1, 0, 1):
        s.line(416 + 56 * i, 142, 416, 90, RED, 1.5)
        for j in (-1, 0, 1):
            s.line(416 + 56 * (i + j), 232, 416 + 56 * i, 180, PENCIL, 1.1)
    s.text(640, 78, "1", 28, RED)
    s.text(640, 168, "3", 28, RED)
    s.text(640, 258, "5", 28, RED, marker=True)
    s.text(360, 308, "deeper layers see a bigger part of the image", 22, INK, "middle")
    s.save(CNN / "receptive-field.svg")


if __name__ == "__main__":
    for draw in (timeline, neuron, layer, why_activation, activations, xor, forward_pass, skip_connection,
                 backprop, training_loop, dataloader, lr_curves, optimizers, overfitting, train_eval,
                 image_tensors, dense_vs_conv, edge_kernel, stride_padding, pooling, filter_volume,
                 receptive_field):
        draw()
