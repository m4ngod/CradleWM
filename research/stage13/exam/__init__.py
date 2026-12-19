"""Deterministic button-operated apparatuses. No training dependencies."""

_BUTTONS = (
    ("接通电源", "切断电源", "切换电源", "拉开遮光板", "合上遮光板"),
    ("送入白珠", "送入黑珠", "空推一格", "查看出口格", "清空滑槽"),
    ("顺转一格", "逆转一格", "顺转两格", "逆转两格", "回到原点"),
    ("最低音", "低音", "中音", "高音", "最高音"),
)


def _order(g, k):
    if not (0 <= g < 16 and 0 <= k < 4):
        raise ValueError("expected 0 <= g < 16 and 0 <= k < 4")
    rank = (int(g) * (31, 37, 43, 49)[k]) % 120
    left = list(range(5))
    order = []
    while left:
        rank, j = divmod(rank, len(left))
        order.append(left.pop(j))
    return order


def names(g, k):
    """Return labels in action-index order."""
    return [_BUTTONS[k][a] for a in _order(g, k)]


def make(g, k):
    """Return fresh (transition, reading) tables indexed by state, action."""
    order = _order(g, k)
    group = int(g)
    light = 1 + group % 2
    beads = (0, 1 + group % 2, -1 - (group // 2) % 2)
    ring = (0, 1, -2, 2, -1, 1, -1, 2, -2)[:7 + group % 3]
    size = (4, 9, len(ring), 1)[k]

    def step(s, a):
        if k == 0:
            power, opened = divmod(s, 2)
            if a < 3:
                power = (1, 0, 1 - power)[a]
            else:
                opened = int(a == 3)
            return 2 * power + opened, light * power * opened
        if k == 1:
            front, back = divmod(s, 3)
            if a < 3:
                return 3 * back + (1, 2, 0)[a], beads[front]
            if a == 3:
                return s, beads[front]
            return 0, 0
        if k == 2:
            target = 0 if a == 4 else (s + (1, -1, 2, -2)[a]) % size
            return target, ring[target]
        return 0, a - 2

    go, out = [], []
    for s in range(size):
        row = [step(s, a) for a in order]
        go.append([t for t, _ in row])
        out.append([y for _, y in row])
    return go, out
