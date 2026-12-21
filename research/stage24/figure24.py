"""Draw all Stage 24 source proposals from results/diagnosis.csv.

Run with Python 3 and ReportLab from any directory. The output is a one-page
vector PDF beside this script. Horizontal positions are exact. Vertical offsets
within each strip only separate markers.
"""
from pathlib import Path
import csv
import math
from statistics import mean

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.pdfbase.pdfmetrics import registerFont, stringWidth
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parent
INK, MUTED = '#182b38', '#475c6b'
GRID, DIVIDER = '#d6dfe4', '#b5c4cd'
TEAL, RUST = '#016957', '#b24823'
LO, HI, L, R = -.2, 1., 68., 368.
W, H = 488, 146
FAMILIES = [('a', 'Dispenser'), ('b', 'Harvester'), ('c', 'Magnetic')]


def horizontal(value):
    assert LO <= value <= HI
    return L + (R - L) * (value - LO) / (HI - LO)


def swarm(group):
    """Move only vertically, by the smallest distance to avoid each neighbor."""
    gap = 3.90
    placed = []
    for r in sorted(group, key=lambda row: float(row['within'])):
        x = horizontal(float(r['within']))
        nearby = [(a, b) for a, b, _ in placed if x - a < gap]
        candidates = [0.]
        for a, b in nearby:
            step = math.sqrt(gap**2 - (x - a)**2)
            candidates.extend((b + step, b - step))
        feasible = (z for z in candidates
                    if all(math.hypot(x - a, z - b) >= gap - 1.e-7 for a, b in nearby))
        y = min(feasible, key=abs)
        placed.append((x, y, int(r['written'])))
    mid = (max(y for _, y, _ in placed) + min(y for _, y, _ in placed)) / 2.
    return [(x, y-mid, kept) for x, y, kept in placed]


def render():
    with (ROOT/'results'/'diagnosis.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 72
    fonts = Path(reportlab.__file__).resolve().parent/'fonts'
    registerFont(TTFont('Vera', str(fonts/'Vera.ttf')))
    registerFont(TTFont('VeraBold', str(fonts/'VeraBd.ttf')))
    c = Canvas(str(ROOT/'latent24.pdf'), pagesize=(W, H), invariant=1,
               initialFontName='Vera')
    c.setTitle('Study 24. Held-out alignment of inferred and simulated state')
    c.setAuthor('Research figures')
    labels = []

    def text(x, y, s, size=8, bold=False, col=INK, mid=False):
        font = 'VeraBold' if bold else 'Vera'
        width = stringWidth(s, font, size)
        left = x - width/2 if mid else x
        assert 0 <= left <= left + width <= W and size*.25 <= y <= H - size*.8
        box = (left, y-.22*size, left+width, y+.78*size)
        for a, b, d, e in labels:
            assert box[0] >= d or box[1] >= e or box[2] <= a or box[3] <= b, s
        labels.append(box)
        c.setFillColor(HexColor(col))
        c.setFont(font, size)
        c.drawString(left, y, s)

    def line(a, b, d, e, color=GRID, width=.42):
        c.setLineWidth(width)
        c.setStrokeColor(HexColor(color))
        c.line(a, b, d, e)

    def mark(x, y, kept):
        if kept:
            c.setFillColor(HexColor(TEAL))
            c.circle(x, y, 1.68, fill=1, stroke=0)
        else:
            c.setStrokeColor(HexColor(RUST))
            c.setFillColor(HexColor('#ffffff'))
            c.setLineWidth(.83)
            c.setLineJoin(1)
            c.rect(x-1.14, y-1.14, 2.28, 2.28, fill=1, stroke=1)

    def dashed(x1, y1, x2, y2):
        c.setDash([2.5, 1.8])
        line(x1, y1, x2, y2, MUTED, .82)
        c.setDash()

    mark(84, 132, 1)
    text(90, 129, 'Written to memory', 8.2)
    mark(177, 132, 0)
    text(183, 129, 'Rejected', 8.2)
    dashed(243, 132, 257, 132)
    text(262, 129, '0.80 threshold', 8.2)
    text(1, 122.8, 'Family', 8.2, True)
    text(409, 137, 'Mean R²', 8.2, True, mid=True)
    line(379, 133.4, 439, 133.4, DIVIDER)
    for x, s in ((392, 'Pooled'), (426, 'Within')):
        text(x, 122.8, s, 7.8, col=MUTED, mid=True)
    text(466, 122.8, 'Written', 8.2, True, mid=True)
    for y in (118., 91., 64., 26.):
        line(1, y, W-1, y, DIVIDER if y in (118., 26.) else GRID)
    for tick in range(-1, 6):
        x = horizontal(tick/5)
        if tick == 4:
            dashed(x, 26., x, 118.)
        else:
            line(x, 26., x, 118., DIVIDER if tick == 0 else GRID, .7 if tick == 0 else .4)
        label = '−0.2' if tick == -1 else f'{tick/5:.1f}'
        text(x, 15.8, label, 7.8, tick == 4, MUTED, mid=True)
    text((L+R)/2, 3.0, 'Within-time R² on held-out paths', 8.5, mid=True)
    for (code, name), y, limit in zip(FAMILIES, [104.5, 77.5, 45.], [13.5, 13.5, 19.]):
        group = [r for r in rows if r['family'] == code]
        assert {(r['setting'], int(r['acq'])) for r in group} == {
            (code+str(setting), acq) for setting in range(8) for acq in range(3)}
        assert all(int(r['trigger']) == 1 and r['written'] in ('0', '1') for r in group)
        text(1, y-2.9, code.upper(), 8.2, True, MUTED)
        text(12, y-2.9, name, 8.4)
        for px, dy, kept in swarm(group):
            assert abs(dy) + 2 < limit
            mark(px, y+dy, kept)
        for x, key in ((392, 'r2'), (426, 'within')):
            text(x, y-3., f"{mean(float(r[key]) for r in group):.3f}", 8.6, mid=True)
        n = sum(int(r['written']) for r in group)
        text(466, y-3., f'{n}/{len(group)}', 8.6, True, TEAL, mid=True)
    c.showPage()
    c.save()


if __name__ == '__main__':
    render()
