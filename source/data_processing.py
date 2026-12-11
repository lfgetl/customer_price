import numpy as np
from dataclasses import dataclass, field
from .text_processing import mask_input, postprocess
import re
from typing import List, NamedTuple, Optional

NO_CANDIDATE_DIFF = -99.0

class Batcher:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    @staticmethod
    def batches(features, bs, shuffle, rng=None):
        idx = list(range(len(features)))
        if shuffle:
            rng.shuffle(idx)
            chunk = bs * 50
            idx = [j for i in range(0, len(idx), chunk)
                   for j in sorted(idx[i:i + chunk], key=lambda j: len(features[j].ids))]
            out = [idx[i:i + bs] for i in range(0, len(idx), bs)]
            rng.shuffle(out)
            return out
        idx.sort(key=lambda j: len(features[j].ids))
        return [idx[i:i + bs] for i in range(0, len(idx), bs)]


    def collate(self, features, idxs, with_labels):
        L, B = max(len(features[i].ids) for i in idxs), len(idxs)
        ids = np.full((B, L), self.pad_id, dtype=np.int64)
        attention_mask = np.zeros((B, L), dtype=np.int64)
        allowed = np.zeros((B, L), dtype=bool)
        correct_start = np.zeros((B, L), dtype=bool)
        correct_end = np.zeros((B, L), dtype=bool)
        for b, i in enumerate(idxs):
            f, n = features[i], len(features[i].ids)
            ids[b, :n] = f.ids
            attention_mask[b, :n] = 1
            allowed[b, :n] = f.tok_msg >= 0
            allowed[b, 0] = True
            if with_labels:
                correct_start[b, f.correct_start] = True
                correct_end[b, f.correct_end] = True
        return ids, attention_mask, allowed, correct_start, correct_end


class Bound(NamedTuple):
    body_start: int
    body_end: int
    side: bool
    raw: str
    msg_idx: int

@dataclass
class DialogFeatures:
    ids: np.ndarray
    offsets: np.ndarray
    tok_msg: np.ndarray
    bounds: List[Bound]
    correct_start: Optional[List[int]] = None
    correct_end: Optional[List[int]] = None

SIDE = {False: "Покупатель: ", True: "Продавец: "}

class FeatureExtractor:
    def __init__(self, tokenizer, max_len=512):
        self.tokenizer = tokenizer
        self.max_len = max_len

    @staticmethod
    def _assemble(vertical, items):
        head = vertical + "\n"
        parts, pos, bounds = [head], len(head), []
        for side, raw, masked, msg_idx in items:
            parts.append((SIDE[side]))
            pos += len(SIDE[side])
            bounds.append(Bound(pos, pos + len(masked), side, raw, msg_idx))
            parts.append(masked + "\n")
            pos += len(masked) + 1
        return "".join(parts), bounds

    def encode(self, vertical, msgs):
        items = []
        for msg_idx, m in enumerate(msgs):
            raw = m["text"]
            masked = mask_input(raw)
            if masked.strip():
                items.append((bool(m["side"]), raw, masked, msg_idx))
        tokenizer, max_len = self.tokenizer, self.max_len
        start = 0
        #этот кусок от клода
        while True:
            text, bounds = self._assemble(vertical, items[start:])
            enc = tokenizer(text, return_offsets_mapping=True)
            n = len(enc["input_ids"])
            if n <= max_len or start >= len(items) - 1:
                break
            budget, total = len(text) * (max_len * 0.95) / n, len(text)
            while start < len(items) - 1 and total > budget:
                total -= len(items[start][2]) + len(SIDE[items[start][0]]) + 3
                start += 1
        if len(enc["input_ids"]) > max_len:     # одна гигантская реплика
            enc = tokenizer(text, return_offsets_mapping=True, truncation=True, max_length=max_len)

        offsets = np.array(enc["offset_mapping"], dtype=np.int64).reshape(-1, 2)
        tok_msg = np.full(len(enc["input_ids"]), -1, dtype=np.int64)
        if bounds:
            bs = np.array([b.body_start for b in bounds])
            be = np.array([b.body_end for b in bounds])
            buyer = np.array([not b.side for b in bounds])
            a, e = offsets[:, 0], offsets[:, 1]
            k = np.searchsorted(bs, e - 1, side="right") - 1      # по последнему символу токена
            kk = np.clip(k, 0, None)
            ok = (e > a) & (k >= 0) & (e - 1 >= bs[kk]) & (e <= be[kk] + 1) & buyer[kk]
            tok_msg = np.where(ok, k, -1)
        return DialogFeatures(ids=np.array(enc["input_ids"], dtype=np.int64), offsets=offsets, tok_msg=tok_msg, bounds=bounds)

    #эти 2 функции тоже
    @staticmethod
    def find_occurrences(target, bounds):
        """Вхождения таргета в репликах покупателя: сначала по границам слов, потом любые."""
        for pat in (re.compile(r"(?<!\w)" + re.escape(target) + r"(?!\w)"), re.compile(re.escape(target))):
            occ = [(k, m.start(), m.end()) for k, b in enumerate(bounds) if not b.side for m in pat.finditer(b.raw)]
            if occ:
                return occ
        return []


    def add_labels(self, f, target):
        """Заполняет f.vs/f.ve. False, если таргет не найден в окне (шум разметки / обрезка)."""
        if target == "NONE":
            f.correct_start, f.correct_end = [0], [0]
            return True
        correct_start, correct_end = [], []
        for k, ls, le in self.find_occurrences(target, f.bounds):
            cs, ce = f.bounds[k].body_start + ls, f.bounds[k].body_start + le
            t = np.where((f.tok_msg == k) & (f.offsets[:, 0] < ce) & (f.offsets[:, 1] > cs))[0]
            if len(t):
                correct_start.append(int(t.min()))
                correct_end.append(int(t.max()))
        if not correct_start:
            return False
        f.correct_start, f.correct_end = sorted(set(correct_start)), sorted(set(correct_end))
        return True
    
    def featurize(self, df, with_labels):
        features, kept, skipped = [], [], 0
        for i, r in enumerate(df.itertuples()):
            f = self.encode(r.vertical, r.msgs)
            if with_labels and not self.add_labels(f, r.target):
                skipped += 1
                continue
            features.append(f)
            kept.append(i)
        if with_labels:
            print(f"  признаки: {len(features)} примеров, пропущено (таргет не найден в окне): {skipped}")
        return features, kept


#  DECODER


@dataclass
class Mention:
    msg_idx: int          # индекс реплики в исходном списке сообщений
    start: int        # символьные оффсеты внутри реплики
    end: int
    text: str
    score: float      # лог-вероятность спана минус лог-вероятность «цены нет» (>0: спан вероятнее NONE)

@dataclass
class DialogResult:
    chat_id: str
    vertical: str
    mentions: List[Mention] = field(default_factory=list)

    @property
    def cands(self):
        """Уникальные строки-кандидаты (лучший скор), по убыванию."""
        out, seen = [], set()
        for m in self.mentions:
            if m.text not in seen:
                seen.add(m.text)
                out.append((m.text, m.score))
        return out

    @property
    def best(self):
        c = self.cands
        return c[0][0] if c else "NONE"

    @property
    def diff(self):
        c = self.cands
        return c[0][1] if c else NO_CANDIDATE_DIFF


@dataclass
class Decoder:
    max_span: int = 16
    raw_k: int = 100
    topk: int = 6

    def top_spans(self, start, end, tok_msg):
        none_score = float(start[0] + end[0])
        idx = np.where(tok_msg >= 0)[0]
        if len(idx) == 0:
            return none_score, []
        scores = start[idx][:, None] + end[idx][None, :]
        dist = idx[None, :] - idx[:, None]
        same_message = tok_msg[idx][:, None] == tok_msg[idx][None, :]
        scores = np.where((dist >= 0) & (dist < self.max_span) & same_message, scores, -np.inf)
        flat = scores.ravel()
        n_ok = int(np.isfinite(flat).sum())
        if n_ok == 0:
            return none_score, []
        k = min(self.raw_k, n_ok)
        top = np.argpartition(-flat, k - 1)[:k]
        top = top[np.argsort(-flat[top])]
        return none_score, [(float(flat[t]), int(idx[t // len(idx)]), int(idx[t % len(idx)])) for t in top]

    def span_info(self, features, i, j):
        start, end = int(features.offsets[i][0]), int(features.offsets[j][1])
        b = features.bounds[int(features.tok_msg[i])]
        raw = b.raw
        s, e = max(start - b.body_start, 0), min(end - b.body_start, len(raw))
        seg = raw[s:e]
        s += len(seg) - len(seg.lstrip())
        seg = seg.strip()
        e = s + len(seg)
        if seg:
            t2 = postprocess(seg)
            k = seg.find(t2) if t2 else -1
            if t2 and k >= 0:
                s, e, seg = s + k, e + k + len(t2), t2
            elif not t2:
                seg = ""
        return seg, b.msg_idx, s, e

    def decode(self, df, features, kept, spans):
        pos_in_features = {orig: p for p, orig in enumerate(kept)}
        res = []
        for i, r in enumerate(df.itertuples()):
            p = pos_in_features[i]
            mentions = []
            none_score, sp = spans[p]
            for score, a, b in sp:
                t, msg_idx, s, e = self.span_info(features[p], a, b)
                if not t or any(m.msg_idx == msg_idx and s < m.end and e > m.start for m in mentions):
                    continue
                mentions.append(Mention(msg_idx, s, e, t, score - none_score))
                if len(mentions) >= self.topk:
                    break
            res.append(DialogResult(r.chat_id, r.vertical, mentions))
        return res
