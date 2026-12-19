"""Four motor primitives, identical duration, displacement and release samples."""
import numpy as np
import itertools


def alphabet(r):
    # Four different gestures. The deviations integrate to zero in each period.
    v = np.full((4, 9), 0.6)
    a = np.arange(1, 8) * np.pi / 4

    def warp(w, height):
        w = w - w.mean()
        return w / abs(w).max() * height
    v[0, :7] += warp(np.sin(a) + r.uniform(-0.26, 0.26) * np.sin(2 * a), r.uniform(0.38, 0.57))
    v[1, :7] += warp(-np.sin(a) + r.uniform(-0.26, 0.26) * np.sin(2 * a), r.uniform(0.38, 0.57))
    v[2, :7] += warp(np.cos(a) + r.uniform(-0.45, 0.45) * np.sin(2 * a), r.uniform(0.33, 0.56))
    v[3, :7] += warp(np.sin(2 * a) + r.uniform(-0.6, 0.6) * np.sin(a), r.uniform(0.04, 0.2))
    v = v[r.permutation(4)]
    assert np.allclose(v.sum(1), 5.4) and v.min() > 0 and (np.max(v) < 1.6)
    return v


def motor(v, w):
    return np.concatenate([np.broadcast_to(np.arange(5) * 0.15, (*w.shape[:-1], 5)), v[w].reshape(*w.shape[:-1], 9 * w.shape[-1])], axis=-1)


def crossed(prefix):
    # Left and right prefixes are held fixed across the four last actions.
    pre = np.asarray(prefix).reshape(-1, 1, 2, 3)
    block = np.empty((len(pre), 4, 2, 4), dtype=int)
    block[:, :, :, :3] = pre
    block[:, :, :, 3] = np.arange(4)[None, :, None]
    return block.reshape(-1, 2, 4)


def admissible(seed, pool):
    """Return the local alphabet, 64 candidate pairs and eight independent review pairs."""
    r = np.random.default_rng([seed, pool, 102])
    v = alphabet(r)
    three = np.array(list(itertools.product(range(4), repeat=3)), int)
    r.shuffle(three)
    pre = []
    # Reserve three independent pairs; give the last prefix position a distinct contrast each time.
    order = r.permutation(4)
    for i in range(3):
        for a in [order[i], order[i + 1]]:
            row = next((j for j, m in enumerate(three) if m[-1] == a))
            pre.append(three[row])
            three = np.delete(three, row, axis=0)
    grid = crossed(pre)
    rest = np.column_stack((np.repeat(three[12:], 4, axis=0), np.tile(np.arange(4), len(three) - 12)))
    r.shuffle(rest)
    general = rest.reshape(-1, 2, 4)
    review = general[:8]
    bank = np.concatenate([grid, general[40:]])
    assert len(bank) == 64
    return (v, bank, review)
