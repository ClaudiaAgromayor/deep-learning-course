"""Hand-drawn diagrams of units 7 and 8.    python scripts/diagrams_units7_8.py"""
import math
from pathlib import Path

from sketch import BLUE, GREEN, INK, PENCIL, RED, Sketch

ROOT = Path(__file__).resolve().parent.parent
RNN = ROOT / "07-rnn/images"
TF = ROOT / "08-transformers/images"


# ---------------------------------------------------------------- unit 7
def unrolled():
    s = Sketch(720, 330, "The same cell used three times, passing its memory forward")
    h = 0.0
    for t, x in enumerate([1, 2, 0]):
        h = math.tanh(0.5 * x + 0.8 * h)
        cx = 120 + 220 * t
        s.label_box(cx - 66, 130, 132, 66, "same cell", INK, 23)
        s.arrow(cx, 258, cx, 200, BLUE)
        s.text(cx, 290, f"x = {x}", 26, BLUE, "middle")
        s.arrow(cx, 126, cx, 92)
        s.text(cx, 76, f"h = {h:.2f}", 26, RED, "middle")
        if t < 2:
            s.arrow(cx + 70, 163, cx + 150, 163, RED, 2.8)
            s.text(cx + 110, 148, "memory", 19, RED, "middle")
    s.text(360, 32, "h new = tanh(0.5·x + 0.8·h old)", 27, INK, "middle", marker=True)
    s.save(RNN / "unrolled.svg")


def bptt():
    s = Sketch(720, 300, "The gradient shrinks or grows by one factor at every step back")
    for row, (factor, colour, title) in enumerate([(0.5, BLUE, "× 0.5 each step: it vanishes"),
                                                   (1.5, RED, "× 1.5 each step: it explodes")]):
        y = 92 + 136 * row
        s.text(20, y - 56, title, 25, colour)
        for i in range(5):
            x = 80 + 140 * i
            s.label_box(x - 36, y - 24, 72, 48, f"h{i + 1}", INK, 23)
            value = factor ** (4 - i)
            s.text(x, y + 56, f"{value:g}" if value < 5 else f"{value:.1f}", 24, colour, "middle")
            if i < 4:
                s.arrow(x + 100, y, x + 40, y, colour, 1.2 + 2.6 * (factor ** (3 - i)) / max(1, factor ** 3))
    s.text(700, 36, "going back from the loss", 19, PENCIL, "end")
    s.save(RNN / "bptt.svg")


def lstm():
    s = Sketch(720, 380, "An LSTM cell: a memory line with a forget, an input and an output gate")
    s.box(60, 40, 600, 270, PENCIL)
    s.arrow(14, 96, 706, 96, GREEN, 4)
    s.text(360, 30, "cell state c: the long memory", 23, GREEN, "middle")
    for x, y, sign in [(170, 96, "×"), (380, 96, "+")]:
        s.oval(x, y, 18, 18, GREEN)
        s.text(x, y + 9, sign, 28, GREEN, "middle")
    for x, name, question, colour in [(124, "forget", "what to drop?", RED), (334, "input", "what to add?", BLUE),
                                      (538, "output", "what to show?", INK)]:
        s.label_box(x, 184, 94, 50, name, colour, 24)
        s.text(x + 47, 262, question, 19, PENCIL, "middle")
    s.arrow(170, 180, 170, 118, RED)
    s.arrow(380, 180, 380, 118, BLUE)
    s.oval(585, 140, 18, 18)
    s.text(585, 149, "×", 28, anchor="middle")
    s.arrow(585, 100, 585, 119)
    s.arrow(585, 180, 585, 162)
    s.arrow(603, 140, 706, 140)
    s.text(668, 168, "h", 28, anchor="middle", marker=True)
    s.line(20, 290, 586, 290)
    for x in (170, 380, 585):
        s.arrow(x, 290, x, 270, head=7)
    s.text(20, 346, "h before + x now", 24)
    s.arrow(60, 322, 70, 294, PENCIL, head=7)
    s.text(704, 362, "each gate is a sigmoid between 0 and 1", 20, PENCIL, "end")
    s.save(RNN / "lstm-cell.svg")


def task_types():
    s = Sketch(720, 300, "One-to-many, many-to-one and many-to-many")
    panels = [("one to many", "image to caption", [0], [0, 1, 2], BLUE),
              ("many to one", "review to sentiment", [0, 1, 2], [2], RED),
              ("many to many", "tag every word", [0, 1, 2], [0, 1, 2], GREEN)]
    for k, (name, note, inputs, outputs, colour) in enumerate(panels):
        x0 = 45 + 240 * k
        s.text(x0 + 76, 34, name, 26, colour, "middle")
        for i in range(3):
            x = x0 + 14 + 62 * i
            s.box(x - 18, 128, 36, 36)
            if i < 2:
                s.arrow(x + 21, 146, x + 41, 146, head=7)
            if i in inputs:
                s.arrow(x, 206, x, 168, PENCIL, head=8)
                s.dot(x, 218, 8, INK)
            if i in outputs:
                s.arrow(x, 124, x, 88, colour, head=8)
                s.dot(x, 76, 8, colour)
        s.text(x0 + 76, 266, note, 21, PENCIL, "middle")
    s.text(360, 294, "black dots go in, coloured dots come out", 19, INK, "middle")
    s.save(RNN / "task-types.svg")


def windows():
    s = Sketch(720, 300, "Each window of past values is used to predict the next one")
    values = [["d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8"]]
    s.cells(40, 46, values, cw=80, ch=42, size=22)
    s.text(40, 30, "one long series", 23)
    for k in range(3):
        y = 130 + 48 * k
        x = 40 + 80 * k
        s.box(x + 3, y, 314, 34, BLUE)
        s.text(x + 160, y + 25, f"input: d{k + 1} ... d{k + 4}", 21, BLUE, "middle")
        s.box(x + 326, y, 68, 34, RED)
        s.hatch(x + 328, y + 2, 64, 30, RED, 7)
        s.text(x + 360, y + 25, f"d{k + 5}", 22, anchor="middle")
    s.text(640, 154, "guess this", 22, RED, "middle", marker=True)
    s.text(360, 288, "split by time: the past trains, the future tests", 22, INK, "middle")
    s.save(RNN / "windows.svg")


def stacked_bidirectional():
    s = Sketch(720, 370, "Two bidirectional layers: the output and the final states")
    for row, (name, direction, y) in enumerate([("layer 2 back", -1, 80), ("layer 2 ahead", 1, 134),
                                                ("layer 1 back", -1, 208), ("layer 1 ahead", 1, 262)]):
        s.text(20, y + 7, name, 20, BLUE if direction < 0 else GREEN)
        for i in range(4):
            x = 210 + 90 * i
            s.box(x, y - 18, 46, 36, BLUE if direction < 0 else GREEN)
            if i < 3:
                a, b = (x + 86, x + 50) if direction < 0 else (x + 50, x + 86)
                s.arrow(a, y, b, y, head=7)
        last = 210 if direction < 0 else 480
        s.hatch(last + 2, y - 16, 42, 32, RED, 6)
        index = {0: 3, 1: 2, 2: 1, 3: 0}[row]
        s.text(590, y + 7, f"h_n[{index}]", 23, RED)
    s.text(372, 34, "output: top layer, every step, (B, T, 2H)", 23, INK, "middle", marker=True)
    for i in range(4):
        s.text(233 + 90 * i, 318, f"x{i + 1}", 21, anchor="middle")
        s.arrow(233 + 90 * i, 300, 233 + 90 * i, 284, head=6)
    s.text(372, 356, "shaded: the last state of each direction, (4, B, H)", 20, RED, "middle")
    s.save(RNN / "stacked-bidirectional.svg")


# ---------------------------------------------------------------- unit 8
def rnn_vs_attention():
    s = Sketch(720, 280, "An RNN passes information word by word; attention connects every pair at once")
    words = ["the", "cat", "was", "very", "tired"]
    for y, title, colour in [(120, "RNN: one step at a time", INK), (220, "attention: all at once", RED)]:
        s.text(20, y - (82 if y < 200 else 46), title, 25, colour)
        for i, word in enumerate(words):
            s.text(130 + 115 * i, y + 8, word, 25, anchor="middle")
    for i in range(4):
        s.arrow(160 + 115 * i, 120, 214 + 115 * i, 120, INK, head=8)
    for i in range(5):
        for j in range(i + 1, 5):
            x1, x2 = 130 + 115 * i, 130 + 115 * j
            s.curve([(x1, 238), ((x1 + x2) / 2, 238 + 8 * (j - i)), (x2, 238)], RED, 1.3)
    s.text(700, 156, "4 hops from first to last", 19, PENCIL, "end")
    s.save(TF / "rnn-steps.svg")


def seq2seq_attention():
    s = Sketch(720, 320, "One summary vector against attention over all the encoder states")
    for x0, title, colour in [(20, "one vector for all", INK), (380, "with attention", RED)]:
        s.text(x0 + 150, 34, title, 27, colour, "middle")
        for i in range(4):
            s.box(x0 + 20 + 72 * i, 214, 44, 40, BLUE)
            s.text(x0 + 42 + 72 * i, 286, f"w{i + 1}", 21, anchor="middle")
            if i < 3 and x0 < 200:
                s.arrow(x0 + 67 + 72 * i, 234, x0 + 89 + 72 * i, 234, head=6)
        s.label_box(x0 + 94, 62, 112, 50, "decoder", INK, 23)
    s.arrow(258, 210, 180, 118, INK, 3.5)
    s.text(150, 172, "squeezed", 21, PENCIL, "end")
    for i, weight in enumerate([0.10, 0.61, 0.25, 0.04]):
        x = 422 + 72 * i
        s.arrow(x, 182, 502 + 18 * i, 116, RED, 0.8 + 6 * weight, head=8)
        s.text(x, 200, f"{weight:.2f}", 19, RED, "middle")
    s.line(360, 24, 360, 296, PENCIL, 1.4)
    s.text(530, 312, "the decoder picks what to read", 19, INK, "middle", marker=True)
    s.save(TF / "seq2seq-attention.svg")


def query_key_value():
    s = Sketch(720, 310, "A query is compared with the keys and the values are mixed by those shares")
    s.label_box(20, 126, 132, 66, "query", RED, 27, "the word 'it'")
    s.text(312, 36, "keys", 25, BLUE, "middle")
    s.text(474, 36, "share", 25, anchor="middle")
    s.text(632, 36, "values", 25, GREEN, "middle")
    for i, (word, share) in enumerate([("cat", 0.84), ("sat", 0.11), ("mat", 0.04)]):
        y = 82 + 78 * i
        s.label_box(262, y - 24, 100, 48, word, BLUE, 24)
        s.arrow(158, 159, 256, y, PENCIL)
        s.box(420, y - 12, 108 * share + 4, 24, INK)
        s.hatch(422, y - 10, 108 * share, 20, RED, 6)
        s.text(474, y + 34, f"{share:.2f}", 20, anchor="middle")
        s.label_box(582, y - 24, 100, 48, f"v {word}", GREEN, 23)
    s.text(360, 298, "output = 0.84 v cat + 0.11 v sat + 0.04 v mat", 23, INK, "middle", marker=True)
    s.save(TF / "query-key-value.svg")


def multi_head():
    s = Sketch(720, 320, "Several attention heads run in parallel and are mixed at the end")
    s.label_box(14, 132, 96, 56, "X", INK, 28)
    for i, (name, colour) in enumerate([("head 1", RED), ("head 2", BLUE), ("head 3", GREEN), ("head h", INK)]):
        y = 34 + 72 * i + (12 if i == 3 else 0)
        s.arrow(116, 160, 186, y + 24, PENCIL)
        s.label_box(192, y, 170, 50, name, colour, 24)
        s.arrow(368, y + 24, 430, 160, colour)
    for k in range(3):
        s.dot(277, 240 + 8 * k, 2.5)
    s.label_box(436, 132, 110, 56, "concat", INK, 24)
    s.arrow(552, 160, 588, 160)
    s.label_box(594, 132, 108, 56, "W_O", RED, 26)
    s.text(560, 56, "each head has its own", 20, PENCIL, "middle")
    s.text(560, 82, "W_Q, W_K, W_V", 22, anchor="middle", marker=True)
    s.text(648, 224, "(T, D)", 22, anchor="middle")
    s.text(62, 224, "(T, D)", 22, anchor="middle")
    s.save(TF / "multi-head.svg")


def masks():
    s = Sketch(720, 340, "The causal mask hides the future and the padding mask hides empty positions")
    for x0, title, colour, allowed in [
            (70, "causal mask", RED, lambda r, c: c <= r),
            (440, "padding mask", BLUE, lambda r, c: c < 3)]:
        s.text(x0 + 105, 36, title, 27, colour, "middle")
        grid = [["" for _ in range(5)] for _ in range(5)]
        s.cells(x0, 76, grid, cw=42, ch=42, color=PENCIL)
        for r in range(5):
            for c in range(5):
                if not allowed(r, c):
                    s.hatch(x0 + 42 * c + 2, 76 + 42 * r + 2, 38, 38, colour, 7)
        s.text(x0 + 105, 66, "looks at", 18, PENCIL, "middle")
        s.text(x0 - 16, 181, "word", 18, PENCIL, "middle", angle=-90)
    s.text(175, 316, "no peeking ahead", 22, anchor="middle", marker=True)
    s.text(545, 316, "ignore the <pad> columns", 22, anchor="middle")
    s.save(TF / "masks.svg")


def encoder_decoder():
    s = Sketch(720, 430, "An encoder block and a decoder block with cross-attention")
    s.text(160, 34, "encoder block  (× N)", 25, BLUE, "middle")
    s.text(540, 34, "decoder block  (× N)", 25, RED, "middle")
    for y, name in [(276, "self-attention"), (166, "feed-forward")]:
        s.label_box(60, y, 200, 56, name, BLUE, 23, "+ norm")
    for y, name in [(286, "masked self-attention"), (186, "cross-attention"), (86, "feed-forward")]:
        s.label_box(428, y, 228, 56, name, RED, 21, "+ norm")
    s.text(160, 396, "source words", 23, anchor="middle")
    s.text(542, 396, "words written so far", 23, anchor="middle")
    for x, y1, y2 in [(160, 374, 336), (160, 272, 226), (542, 374, 346), (542, 282, 246), (542, 182, 146)]:
        s.arrow(x, y1, x, y2)
    s.arrow(160, 162, 160, 112)
    s.arrow(542, 82, 542, 54)
    s.curve([(160, 108), (290, 120), (330, 214), (420, 214)], GREEN, 3)
    s.arrow(402, 214, 424, 214, GREEN, 3)
    s.text(318, 100, "K, V", 25, GREEN, "middle", marker=True)
    for x, y in [(60, 316), (60, 206), (428, 326), (428, 226), (428, 126)]:
        s.curve([(x + (100 if x < 200 else 114), y + 36), (x - 22, y + 30), (x - 24, y - 26), (x + 6, y - 14)],
                PENCIL, 1.4)
    s.text(24, 424, "grey loops: residual connections", 18, PENCIL)
    s.save(TF / "encoder-decoder.svg")


def positions():
    s = Sketch(720, 250, "Without positions both sentences look like the same set of words")
    for y, words, colour in [(70, ["dog", "bites", "man"], BLUE), (150, ["man", "bites", "dog"], RED)]:
        for i, word in enumerate(words):
            s.label_box(30 + 116 * i, y - 26, 96, 52, word, colour, 26)
            s.text(440 + 92 * i, y + 8, f"+p{i}", 27, GREEN, "middle")
    s.text(532, 30, "add the position", 23, GREEN, "middle")
    s.text(195, 218, "same words, same set", 22, PENCIL, "middle")
    s.text(532, 218, "now the order counts", 23, anchor="middle", marker=True)
    s.save(TF / "positions.svg")


def vit():
    s = Sketch(720, 300, "A Vision Transformer treats image patches as words")
    for r in range(4):
        for c in range(4):
            s.box(24 + 34 * c, 74 + 34 * r, 30, 30, INK)
    s.oval(78, 124, 26, 20, GREEN)
    s.curve([(28, 196), (60, 164), (84, 184), (112, 154), (150, 196)], BLUE, 2.4)
    s.text(91, 244, "cut in patches", 21, anchor="middle")
    s.arrow(172, 140, 214, 140)
    for i, name in enumerate(["cls", "p1", "p2", "p3", "..."]):
        s.label_box(224, 46 + 40 * i, 58, 32, name, RED if i == 0 else INK, 19)
    s.text(253, 276, "one vector each", 21, anchor="middle")
    s.arrow(292, 140, 332, 140)
    s.label_box(340, 80, 170, 120, "Transformer", BLUE, 25, "encoder")
    s.arrow(516, 140, 552, 140)
    s.label_box(558, 112, 70, 56, "cls", RED, 24)
    s.arrow(634, 140, 660, 140)
    s.text(668, 148, "cat!", 25, GREEN, marker=True)
    s.save(TF / "vit.svg")


if __name__ == "__main__":
    for draw in (unrolled, bptt, lstm, task_types, windows, stacked_bidirectional, rnn_vs_attention,
                 seq2seq_attention, query_key_value, multi_head, masks, encoder_decoder, positions, vit):
        draw()
