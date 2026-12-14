"""Hand-drawn diagrams of units 5 and 6.    python scripts/diagrams_units5_6.py"""
import math
from pathlib import Path

from sketch import BLUE, GREEN, INK, PENCIL, RED, Sketch

ROOT = Path(__file__).resolve().parent.parent
TL = ROOT / "05-transfer-learning/images"
OPT = ROOT / "06-optimization/images"


# ---------------------------------------------------------------- unit 5
def source_target():
    s = Sketch(720, 340, "The pretrained backbone is reused and only the head is replaced")
    s.text(20, 34, "already trained on ImageNet", 24, BLUE)
    s.label_box(20, 56, 130, 66, "ImageNet", BLUE, 22, "millions of photos")
    s.arrow(156, 89, 196, 89)
    s.label_box(202, 56, 300, 66, "backbone", INK, 26, "edges, textures, shapes")
    s.arrow(508, 89, 548, 89)
    s.label_box(554, 56, 150, 66, "old head", PENCIL, 22, "1000 classes")
    s.line(550, 52, 708, 126, RED, 3)
    s.arrow(352, 130, 352, 214, RED, 3)
    s.text(368, 178, "copy the weights", 24, RED, marker=True)
    s.text(20, 204, "your task", 24, RED)
    s.label_box(20, 224, 130, 66, "your images", RED, 21, "a few hundred")
    s.arrow(156, 257, 196, 257)
    s.label_box(202, 224, 300, 66, "same backbone", INK, 26, "frozen or fine-tuned")
    s.arrow(508, 257, 548, 257)
    s.label_box(554, 224, 150, 66, "new head", RED, 22, "your classes")
    s.text(360, 326, "only the last layer is new", 22, INK, "middle")
    s.save(TL / "source-target.svg")


def strategies():
    s = Sketch(720, 330, "Which blocks of the network are trained in each strategy")
    blocks = ["stem", "layer1", "layer2", "layer3", "layer4", "head"]
    for i, name in enumerate(blocks):
        s.text(218 + 76 * i, 40, name, 21, anchor="middle")
    rows = [("feature extraction", {5}, "3,078"), ("partial fine-tuning", {4, 5}, "8.4 M"),
            ("full fine-tuning", {0, 1, 2, 3, 4, 5}, "11.2 M")]
    for r, (name, trainable, count) in enumerate(rows):
        y = 66 + 70 * r
        s.text(14, y + 30, name, 21)
        for i in range(6):
            x = 190 + 76 * i
            s.box(x, y, 56, 46, RED if i in trainable else PENCIL)
            if i in trainable:
                s.hatch(x + 3, y + 3, 50, 40, RED, 7)
        s.text(708, y + 30, count, 21, RED, "end")
    s.hatch(204, 282, 30, 22, RED, 6)
    s.box(202, 280, 34, 26, RED)
    s.text(246, 300, "learns", 21, RED)
    s.box(346, 280, 34, 26, PENCIL)
    s.text(390, 300, "frozen", 21, PENCIL)
    s.text(704, 300, "weights trained", 19, PENCIL, "end")
    s.save(TL / "strategies.svg")


def choose_strategy():
    s = Sketch(720, 390, "How much to train depends on how much data there is and how similar it is")
    s.arrow(150, 344, 706, 344)
    s.arrow(150, 344, 150, 24)
    s.text(428, 380, "how much data you have", 23, anchor="middle")
    s.text(34, 188, "how different from ImageNet", 23, anchor="middle", angle=-90)
    s.text(126, 92, "very", 20, PENCIL, "middle")
    s.text(112, 280, "similar", 20, PENCIL, "middle")
    s.text(290, 338, "little", 20, PENCIL, "middle")
    s.text(566, 338, "a lot", 20, PENCIL, "middle")
    s.line(428, 36, 428, 320, PENCIL, 1.4)
    s.line(164, 180, 700, 180, PENCIL, 1.4)
    for x, y, name, note, colour in [
            (292, 100, "fine-tune a bit", "last block, small rate", GREEN),
            (568, 100, "fine-tune it all", "or train from scratch", RED),
            (292, 246, "only the head", "safest: least overfitting", BLUE),
            (568, 246, "head, then last block", "small learning rate", INK)]:
        s.text(x, y, name, 25, colour, "middle", marker=True)
        s.text(x, y + 34, note, 19, PENCIL, "middle")
    s.save(TL / "choose-strategy.svg")


def multitask():
    s = Sketch(720, 320, "One backbone feeding three heads, with a weighted sum of losses")
    s.label_box(20, 128, 110, 60, "image", INK, 23)
    s.arrow(136, 158, 172, 158)
    s.label_box(178, 118, 180, 80, "backbone", BLUE, 26, "shared")
    for y, name, loss, colour in [(34, "age", "MSE", RED), (128, "expression", "cross-entropy", GREEN),
                                  (222, "glasses", "binary CE", INK)]:
        s.arrow(364, 158, 436, y + 30, colour)
        s.label_box(442, y, 140, 60, name, colour, 22)
        s.text(596, y + 38, loss, 20, colour)
    s.text(268, 296, "total loss = a·MSE + b·CE + c·BCE", 23, anchor="middle", marker=True)
    s.save(TL / "multitask.svg")


def federated():
    s = Sketch(720, 330, "Federated learning: the data stays with each client and only weights travel")
    s.label_box(238, 20, 250, 76, "server", RED, 28, "averages the updates")
    for x, name in [(30, "client 1"), (275, "client 2"), (520, "client 3")]:
        s.box(x, 206, 170, 90, BLUE)
        s.text(x + 85, 238, name, 25, BLUE, "middle")
        s.text(x + 85, 276, "data stays here", 19, PENCIL, "middle")
    for x1, x2 in [(268, 96), (362, 345), (458, 590)]:
        s.arrow(x1, 100, x2, 198, PENCIL, bend=16)
    for x1, x2 in [(130, 306), (374, 386), (622, 456)]:
        s.arrow(x1, 200, x2, 102, RED, bend=14)
    s.text(78, 128, "shared model", 21, PENCIL)
    s.text(548, 128, "only weights", 21, RED, marker=True)
    s.save(TL / "federated.svg")


# ---------------------------------------------------------------- unit 6
def learning_rate():
    s = Sketch(720, 300, "Gradient descent with a learning rate that is too small, good and too large")
    for k, (rate, title, colour, note) in enumerate([(0.05, "too small", BLUE, "it crawls"),
                                                     (0.3, "good", GREEN, "gets there fast"),
                                                     (1.05, "too big", RED, "jumps away")]):
        cx = 120 + 240 * k
        s.plot(cx - 100, 230, 200, 170, lambda w: w * w, (-2.6, 2.6), (0, 6.8), PENCIL, 2)
        s.text(cx, 34, title, 26, colour, "middle", marker=k == 1)
        w, previous = -1.7, None
        for _ in range(5):
            if abs(w) > 2.6:
                break
            px, py = cx + w * 100 / 2.6, 230 - 170 * w * w / 6.8
            if previous:
                s.arrow(*previous, px, py, colour, head=8)
            s.dot(px, py, 4.5, colour)
            previous = (px, py)
            w -= rate * 2 * w
        s.text(cx, 272, note, 21, PENCIL, "middle")
    s.save(OPT / "learning-rate.svg")


def normalisation():
    s = Sketch(720, 310, "BatchNorm normalises each column, LayerNorm normalises each row")
    values = [["", "", "", ""] for _ in range(4)]
    for x0, title, colour, note in [(78, "BatchNorm", BLUE, "one feature, all the samples"),
                                    (444, "LayerNorm", RED, "one sample, all its features")]:
        s.text(x0 + 100, 36, title, 28, colour, "middle")
        s.cells(x0, 70, values, cw=50, ch=40, color=PENCIL)
        if colour == BLUE:
            s.hatch(x0 + 52, 72, 46, 156, BLUE, 8)
            s.box(x0 + 50, 70, 50, 160, BLUE, 3)
        else:
            s.hatch(x0 + 2, 112, 196, 36, RED, 8)
            s.box(x0, 110, 200, 40, RED, 3)
        s.text(x0 + 100, 62, "features", 18, PENCIL, "middle")
        s.text(x0 - 14, 150, "samples", 18, PENCIL, "middle", angle=-90)
        s.text(x0 + 100, 262, note, 20, anchor="middle")
    s.text(178, 294, "usual in CNNs", 20, BLUE, "middle")
    s.text(544, 294, "usual in Transformers", 20, RED, "middle")
    s.save(OPT / "batchnorm-layernorm.svg")


def early_stopping():
    s = Sketch(720, 330, "Stop after some epochs without improvement and go back to the best weights")
    s.axes(60, 276, 620, 240, "epochs", "validation loss")
    loss = lambda t: 0.2 + 0.75 * math.exp(-t / 6) + 0.0009 * max(t - 18, 0) ** 2
    s.plot(64, 276, 560, 240, loss, (0, 36), (0, 1.0), RED, 3, 36)
    best_x, best_y = 64 + 560 * 19 / 36, 276 - 240 * loss(19)
    stop_x = 64 + 560 * 31 / 36
    s.dot(best_x, best_y, 8, GREEN)
    s.line(stop_x, 60, stop_x, 276, INK, 2, dash="7 8")
    s.text(best_x, best_y - 66, "best epoch", 24, GREEN, "middle", marker=True)
    s.arrow(best_x, best_y - 56, best_x, best_y - 14, GREEN)
    s.text(stop_x, 48, "stop", 24, anchor="middle")
    s.arrow(best_x + 6, 110, stop_x - 6, 110, PENCIL)
    s.arrow(stop_x - 6, 110, best_x + 6, 110, PENCIL)
    s.text((best_x + stop_x) / 2, 100, "patience", 21, PENCIL, "middle")
    s.arrow(stop_x - 8, 246, best_x + 10, best_y + 14, GREEN, bend=30)
    s.text(496, 262, "restore", 21, GREEN, "middle")
    s.save(OPT / "early-stopping.svg")


def clipping():
    s = Sketch(720, 340, "Clipping by norm keeps the direction of the gradient, clipping by value does not")
    for x0, title, colour in [(40, "by norm", GREEN), (400, "by value", RED)]:
        s.text(x0 + 130, 36, title, 28, colour, "middle")
        ox, oy = x0 + 20, 280
        s.axes(ox, oy, 250, 222)
        s.arrow(ox, oy, ox + 150, oy - 200, PENCIL, 2.4)
        s.text(ox + 160, oy - 196, "g = (3, 4)", 21, PENCIL)
        if colour == GREEN:
            s.arrow(ox, oy, ox + 36, oy - 48, GREEN, 4)
            s.text(ox + 52, oy - 40, "(0.6, 0.8)", 22, GREEN, marker=True)
            s.text(x0 + 140, 320, "same direction, shorter", 21, PENCIL, "middle")
        else:
            s.arrow(ox, oy, ox + 50, oy - 50, RED, 4)
            s.text(ox + 66, oy - 40, "(1, 1)", 22, RED, marker=True)
            s.text(x0 + 140, 320, "cuts each part: it turns", 21, PENCIL, "middle")
    s.line(360, 20, 360, 320, PENCIL, 1.4)
    s.save(OPT / "gradient-clipping.svg")


def schedulers():
    s = Sketch(720, 290, "Three learning rate schedules: steps, cosine and reduce on plateau")
    panels = [("StepLR", BLUE, lambda t: 1.0 if t < 10 else 0.45 if t < 20 else 0.2, "a fixed timetable"),
              ("cosine", GREEN, lambda t: 0.5 * (1 + math.cos(math.pi * t / 30)), "a smooth way down"),
              ("on plateau", RED, lambda t: 1.0 if t < 17 else 0.5 if t < 25 else 0.25, "waits for the val loss")]
    for k, (name, colour, f, note) in enumerate(panels):
        x0 = 40 + 236 * k
        s.axes(x0, 222, 190, 160, "epoch", "lr" if k == 0 else "")
        s.plot(x0 + 3, 222, 176, 140, f, (0, 30), (0, 1.05), colour, 3, 60)
        s.text(x0 + 95, 40, name, 27, colour, "middle")
        s.text(x0 + 95, 278, note, 20, PENCIL, "middle")
    s.save(OPT / "schedulers.svg")


if __name__ == "__main__":
    for draw in (source_target, strategies, choose_strategy, multitask, federated,
                 learning_rate, normalisation, early_stopping, clipping, schedulers):
        draw()
