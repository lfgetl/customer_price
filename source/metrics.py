# тут тоже клод

"""Метрика задачи (F1 по точному совпадению, макро по вертикалям), пороги NONE, бутстрэп, recall кандидатов."""
import numpy as np

TAU_GRID = np.arange(-10, 10.01, 0.25)
NONE = "NONE"
VERTICALS = ["Goods", "Transport", "Realty", "Services"]


def f1_from(P, T, C):
    """P — сколько цен вернули, T — сколько цен в эталоне, C — совпавших точно."""
    return 2 * C / (P + T) if (P + T) else 0.0


class ScoreBoard:
    """Лучший ответ и «уверенность» (diff) по каждому диалогу + эталон. Все метрики считаются отсюда."""

    def __init__(self, verticals, best, diff, targets, weights=None):
        self.vert = np.asarray(verticals)
        self.best = np.asarray(best, dtype=object)
        self.diff = np.asarray(diff, dtype=float)
        self.target = np.asarray(targets, dtype=object)
        self.pos = self.target != NONE
        self.correct = (self.best == self.target) & self.pos
        self.w = np.ones(len(self.vert)) if weights is None else np.asarray(weights, dtype=float)

    @classmethod
    def from_results(cls, results, targets, weights=None):
        return cls([r.vertical for r in results], [r.best for r in results],
                   [r.diff for r in results], targets, weights)

    def _thr(self, taus):
        taus = taus or {}
        return np.array([taus.get(v, 0.0) for v in self.vert])

    def predictions(self, taus=None):
        """Строки-ответы: best, если diff выше порога вертикали, иначе NONE."""
        take = self.diff > self._thr(taus)
        return np.array([b if (t and str(b).strip()) else NONE for b, t in zip(self.best, take)], dtype=object)

    def f1(self, taus=None, mask=None):
        """-> ({вертикаль: F1}, макро-F1). mask — подмножество диалогов."""
        thr, per = self._thr(taus), {}
        for v in VERTICALS:
            sel = self.vert == v
            if mask is not None:
                sel = sel & mask
            if not sel.any():
                continue
            m = self.diff[sel] > thr[sel]
            per[v] = f1_from(int(m.sum()), int(self.pos[sel].sum()), int((m & self.correct[sel]).sum()))
        return per, float(np.mean(list(per.values()))) if per else 0.0

    def tune_taus(self, grid=TAU_GRID):
        """Порог для каждой вертикали: максимум сглаженной (по 5 соседним значениям) взвешенной F1."""
        taus = {}
        for v in VERTICALS:
            sel = self.vert == v
            if not sel.any():
                continue
            d, c, p, w = self.diff[sel], self.correct[sel], self.pos[sel], self.w[sel]
            T = float((w * p).sum())
            if T == 0:                       # в вертикали нет цен — никогда не предсказываем цену
                taus[v] = float(grid[-1])
                continue
            f1s = []
            for tau in grid:
                m = d > tau
                f1s.append(f1_from(float((w * m).sum()), T, float((w * (m & c)).sum())))
            smooth = np.convolve(np.pad(f1s, 2, mode="edge"), np.ones(5) / 5, mode="valid")
            taus[v] = float(grid[int(np.argmax(smooth))])
        return taus

    def bootstrap(self, taus, n=300, seed=0):
        """95% интервал макро-F1 и F1 по вертикалям (ресэмплинг диалогов внутри вертикали)."""
        rng = np.random.default_rng(seed)
        thr = self._thr(taus)
        idx_by_v = {v: np.where(self.vert == v)[0] for v in VERTICALS if (self.vert == v).any()}
        macro, per = [], {v: [] for v in idx_by_v}
        for _ in range(n):
            fs = []
            for v, idx in idx_by_v.items():
                b = rng.choice(idx, size=len(idx), replace=True)
                m = self.diff[b] > thr[b]
                f = f1_from(int(m.sum()), int(self.pos[b].sum()), int((m & self.correct[b]).sum()))
                per[v].append(f)
                fs.append(f)
            macro.append(np.mean(fs))
        q = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
        return q(macro), {v: q(a) for v, a in per.items()}


def _fmt(d):
    return ", ".join(f"{v}={d[v]:.3f}" for v in VERTICALS if v in d)


def report(name, board):
    """Печатает F1 при tau=0 и с подобранными порогами; возвращает (taus, макро-F1 с порогами)."""
    per0, m0 = board.f1()
    taus = board.tune_taus()
    per1, m1 = board.f1(taus)
    print(f"[{name}] tau=0:  макро-F1={m0:.4f}  ({_fmt(per0)})")
    print(f"[{name}] подобр.: макро-F1={m1:.4f}  ({_fmt(per1)})  taus={ {k: round(v, 2) for k, v in taus.items()} }")
    return taus, m1


def apply_taus(results, taus):
    """Ответы по списку DialogResult: best, если diff выше порога вертикали, иначе NONE."""
    return [r.best if (r.diff > taus.get(r.vertical, 0.0) and r.best.strip()) else NONE for r in results]


def candidate_recall(verticals, cand_texts, targets, ks=(1, 3, 5, 99)):
    """Среди диалогов с ценой: как часто таргет входит в топ-k кандидатов (без решения про NONE).
    cand_texts[i] — список строк-кандидатов диалога i по убыванию."""
    print("Recall кандидатов среди диалогов с ценой, без решения про NONE:")
    verticals, targets = np.asarray(verticals), list(targets)
    for v in VERTICALS:
        idx = [i for i in range(len(targets)) if verticals[i] == v and targets[i] != NONE]
        if not idx:
            continue
        r = {k: np.mean([targets[i] in cand_texts[i][:k] for i in idx]) for k in ks}
        print(f"  {v:10s} n={len(idx):5d}  @1={r[1]:.3f}  @3={r[3]:.3f}  @5={r[5]:.3f}  @все={r[99]:.3f}")
