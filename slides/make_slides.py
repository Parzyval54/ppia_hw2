from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
OUT = ROOT / "slides" / "PPIA_HW2_presentation.pptx"
FONT = "Arial"
GREY = RGBColor(0x6B, 0x6B, 0x6B)
LIGHT = RGBColor(0xEE, 0xF2, 0xF7)
BLUE = RGBColor(0x1F, 0x4E, 0x79)
DARK = RGBColor(0x22, 0x22, 0x22)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
RED = RGBColor(0xC0, 0x00, 0x00)
FOOTER = "Local differential privacy on Vermont Google reviews  ·  PPIA HW2"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]


def rect(slide, x, y, w, h, color):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape


def text(slide, x, y, w, h, lines, size=18, bold=False, color=DARK, bullet=False):
    tf = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(10)
        if bullet:
            mark = p.add_run()
            mark.text = "■  "
            mark.font.name, mark.font.size, mark.font.color.rgb = FONT, Pt(size * 0.6), BLUE
        run = p.add_run()
        run.text = line
        run.font.name, run.font.size, run.font.bold = FONT, Pt(size), bold
        run.font.color.rgb = color
    return tf


def slide(title, notes):
    s = prs.slides.add_slide(BLANK)
    text(s, 0.6, 0.35, 12, 0.9, [title], size=30, bold=True, color=BLUE)
    rect(s, 0.65, 1.15, 1.0, 0.06, BLUE)
    rect(s, 0.6, 6.95, 12.13, 0.01, GREY)
    text(s, 0.6, 7.0, 10, 0.4, [FOOTER], size=11, color=GREY)
    text(s, 12.1, 7.0, 0.7, 0.4, [str(len(prs.slides))], size=11, color=GREY).paragraphs[0].alignment = 3
    s.notes_slide.notes_text_frame.text = notes
    return s


def bullets(s, lines, x=0.6, y=1.6, w=12, size=22):
    return text(s, x, y, w, 5.2, lines, size=size, bullet=True)


s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, 13.333, 7.5, BLUE)
rect(s, 1.2, 4.05, 1.4, 0.07, WHITE)
text(s, 1.2, 1.9, 11, 2.0, ["Local Differential Privacy on Vermont Google Reviews"], size=40, bold=True, color=WHITE)
text(s, 1.2, 4.35, 11, 1.2, ["RAPPOR vs. a central Laplace baseline", "Ivan Radovanovic  ·  Laszlo Kosa  ·  Maxime Henry"],
     size=20, color=LIGHT)
text(s, 1.2, 6.6, 11, 0.5, ["PPIA  ·  Homework 2"], size=14, color=LIGHT)
s.notes_slide.notes_text_frame.text = "Maxime: introduce the group and the topic in one sentence."

bullets(slide("Lightweight background", (
    "In HW1 we anonymised the Vermont Google Local reviews and released the data. "
    "In HW2 we flip the setting: the sensitive value never leaves the phone in clear. "
    "Each user has one private value, the category they review most. 288k users, 1,306 possible "
    "categories, a long tail of rare ones, which is exactly what makes users identifiable.")), [
    "HW1: anonymise the dataset, then release it",
    "HW2: the sensitive value never leaves the phone in clear",
    "Google Local reviews, Vermont: 852k reviews, 288,178 users",
    "Private value per user: favourite place category (the type they review most)",
    "1,306 possible categories, long tail: top-10 cover only 29% of users",
])

s = slide("Differential privacy: the query and the risk", (
    "Our query is a histogram: how many users per favourite category, and which are the top 10. "
    "Risk: if the platform publishes these counts every week, Bob subtracts two releases and sees "
    "Alice's category grow by one. Without DP he is right 100% of the time. With Laplace noise the "
    "attack drops to chance level for every epsilon we use."))
bullets(s, [
    "Query: users per favourite category → top-10",
    "Weekly release: Bob subtracts week 2 − week 1",
    "The bin that grew by 1 is Alice's category",
    "No DP: 100% success",
    "Laplace(2/ε): chance level for ε ≤ 8",
], w=5.6, size=17)
s.shapes.add_picture(str(FIG / "fig1_attack.png"), Inches(6.5), Inches(1.4), width=Inches(6.3))

bullets(slide("RAPPOR: the phone (client)", (
    "Each phone builds one 128-bit report. It hashes its category into a Bloom filter, two bits set, "
    "with hash functions that depend on one of 32 cohorts. Then the permanent randomized response "
    "flips bits with probability f, which is where the privacy comes from, and the instantaneous "
    "response adds a second layer. Only the noisy 128 bits and the cohort are sent.")), [
    "Bloom filter: category → 128 bits, h = 2 bits set, 32 cohorts",
    "Permanent RR: each bit → 1 with prob. f/2, 0 with prob. f/2, kept otherwise",
    "Instantaneous RR: send 1 with prob. q = 0.75 (bit 1) or p = 0.5 (bit 0)",
    "Privacy: ε = 2h · ln((1 − f/2) / (f/2))   ⇔   f = 2 / (1 + e^(ε/2h))",
    "ε = 0.5 → f = 0.94      ε = 4 → f = 0.54      ε = 8 → f = 0.24",
    "Parameters fixed, nothing tuned (k = 128, h = 2, J = 32)",
])

bullets(slide("RAPPOR: the server", (
    "The server never sees a true answer. It counts how many reports have each bit set per cohort, "
    "subtracts the known noise, and solves non-negative least squares against the Bloom filters of the "
    "public category list. Without noise this recovers the true top-10. With noise, NNLS ranks well "
    "but its counts read low, about 16% on the top-10 at epsilon 4.")), [
    "Count: per cohort, how many reports have each bit = 1",
    "De-bias: subtract the known noise → estimated true bit counts",
    "Decode: non-negative least squares against the 1,306 public categories",
    "Check without noise: top-10 recovered in order, within 1.1%",
    "Check with noise: ranking is good, but counts read ~16% low (ε = 4)",
])

s = slide("Results: the r-u map", (
    "We ran both mechanisms at five epsilons, ten seeds each. Red is the trusted server adding "
    "Laplace noise to the true histogram: perfect top-10 at every epsilon, off by about 2 users. "
    "Blue is RAPPOR: useless at epsilon 1 or below, eight of ten at epsilon 4. On the right, the "
    "error gap is about a thousandfold at every epsilon. That gap is the price of not trusting Google."))
s.shapes.add_picture(str(FIG / "fig2_ru_map.png"), Inches(0.6), Inches(1.3), width=Inches(8.6))
bullets(s, [
    "Central DP: recall 1.0 at every ε, error < 4 users",
    "RAPPOR: recall 0.03 at ε = 0.5, 0.77 at ε = 4, 0.86 at ε = 8",
    "Error gap ≈ 1000× at every ε",
], x=9.4, y=1.6, w=3.6, size=16)

rows = [[c.strip() for c in line.rstrip("\\ \n").split("&")]
        for line in (ROOT / "results" / "top10_eps4.tex").read_text(encoding="utf-8").splitlines() if "&" in line]
s = slide("Results: top-10 at ε = 4", (
    "One concrete run at epsilon 4. Central is off by at most two users. RAPPOR gets the big "
    "categories, sometimes swapping neighbours, but undercounts Ski resort, Diner and Cafe by 15 to 30 "
    "percent and pushes them out of its top-10. That is the NNLS bias Laszlo measured."))
table = s.shapes.add_table(len(rows) + 1, 5, Inches(1.8), Inches(1.5), Inches(9.7), Inches(5.0)).table
for j, (head, width) in enumerate(zip(["#", "Category", "True", "Central", "RAPPOR (rank)"], [0.6, 3.5, 1.6, 1.6, 2.4])):
    table.columns[j].width = Inches(width)
    table.cell(0, j).text = head
for i, row in enumerate(rows, 1):
    for j, value in enumerate(row):
        table.cell(i, j).text = value
for i, row in enumerate(table.rows):
    for j, cell in enumerate(row.cells):
        cell.fill.solid()
        cell.fill.fore_color.rgb = BLUE if i == 0 else (LIGHT if i % 2 else WHITE)
        run = cell.text_frame.paragraphs[0].runs[0]
        run.font.name, run.font.size = FONT, Pt(15)
        run.font.color.rgb, run.font.bold = (WHITE, True) if i == 0 else (DARK, False)
        if i > 0 and j == 4 and int(rows[i - 1][4].split("(")[1].rstrip(")")) > 10:
            run.font.color.rgb, run.font.bold = RED, True

s = slide("Extra: what if Vermont had more users?", (
    "A quick extra test. We copied the Vermont users 2 to 16 times, up to 4.6 million, every copy with its "
    "own fresh noise, and reran both mechanisms. RAPPOR's error falls like one over square root of n, the "
    "dotted line: at epsilon 4 it finds the whole top-10 at 4.6 million users. At epsilon 1, sixteen times "
    "more users give about what epsilon 4 gives at Vermont's size. So the gap is about size, not a flaw "
    "in RAPPOR."))
s.shapes.add_picture(str(FIG / "fig3_scale.png"), Inches(0.6), Inches(1.3), width=Inches(8.6))
bullets(s, [
    "Vermont × 1, 2, 4, 8, 16 (up to 4.6M users), fresh noise per copy",
    "RAPPOR error falls ≈ 1/√n",
    "ε = 4: recall 0.78 → 1.0",
    "ε = 1 at 16× ≈ ε = 4 at Vermont size",
], x=9.4, y=1.6, w=3.6, size=16)

bullets(slide("Conclusion", (
    "If we had to deploy this on Vermont we would pick epsilon 4: one report costs about 1, the attack "
    "is at chance, and the six largest categories are found. But local DP is expensive at 288k users, "
    "which is why Google and Apple only use it with millions of devices. RAPPOR also needs a known list "
    "of candidates; Apple's sequence fragment puzzle removes that, and is the natural next step.")), [
    "Local DP: users do not have to trust Google, a breach reveals nothing",
    "Price at 288k users: ~1000× more error than a trusted server",
    "Our choice: ε = 4 (one report costs ε₁ ≈ 1, attack at chance, top-6 correct)",
    "Why Google and Apple need millions of users: noise ~ √n, counts ~ n (measured)",
    "Limitation: RAPPOR needs a known candidate list → Apple's fragment puzzle",
])

prs.save(OUT)
print(f"wrote {OUT}")
