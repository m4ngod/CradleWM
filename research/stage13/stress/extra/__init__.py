"""Two finite-state tabletop toys. All tables start in state zero."""


def _warehouse(g):
    left = 2 + (g & 1)
    right = 2 + ((g >> 1) & 1)

    def step(s, a):
        x, y = divmod(s, right + 1)
        if a == 0 or a == 1:
            if (x == left if a == 0 else y == right):
                return s, -1
            x += int(a == 0)
            y += int(a == 1)
            signal = 1
        elif a == 2:
            d = -1 if g & 4 else 1
            if not (0 <= x - d <= left and 0 <= y + d <= right):
                return s, -1
            x, y, signal = x - d, y + d, 1
        elif a == 3:
            need_x, need_y = (2, 1) if g & 8 else (1, 1)
            if x < need_x or y < need_y:
                return s, -2
            x, y, signal = x - need_x, y - need_y, 2
        else:
            return s, max(-2, min(2, x - y))
        return x * (right + 1) + y, signal

    return (left + 1) * (right + 1), step


def _pottery(g):
    # 0 = clay. Each later phase has a plain and a painted version.
    def step(s, a):
        if not s:
            return (1, 1) if a == 0 else (0, 0)
        phase, painted = divmod(s - 1, 2)
        if a == 1 and phase == (g & 1):
            return s + 1 - painted, 0
        if a == 2 and phase == 0:
            return s + 2, 1
        if a == 3 and phase in (1, 2):
            return s + 2, 1
        if a == 4 and phase >= 2:
            pattern = painted == ((g >> 1) & 1)
            thickness = phase == 2 + ((g >> 2) & 1)
            if pattern and thickness:
                return 0, 2
            if not (pattern or thickness):
                return 0, -2
            return 0, -1 if g & 8 else 1
        return s, 0

    return 9, step


_LABELS = (
    ("左仓入货", "右仓入货", "转仓", "配货", "称差"),
    ("成型", "绘花", "素烧", "施釉", "出窑"),
)


def _order(g, k):
    if g not in range(16) or k not in (0, 1):
        raise ValueError("expected group 0..15 and instrument 0 or 1")
    index = (37 * g + 53 * k + 17) % 120
    pool = list(range(5))
    order = []
    while pool:
        index, pos = divmod(index, len(pool))
        order.append(pool.pop(pos))
    return order


def names(g, k):
    """Button labels in the same order as the table columns."""
    order = _order(g, k)
    return [_LABELS[k][a] for a in order]


def make(g, k):
    """Return independent next-state and immediate-output tables."""
    order = _order(g, k)
    size, step = (_warehouse, _pottery)[k](g)
    go, out = [], []
    for s in range(size):
        row = [step(s, a) for a in order]
        go.append([t for t, _ in row])
        out.append([v for _, v in row])
    return go, out
