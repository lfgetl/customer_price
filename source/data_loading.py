import json
import os
import pandas as pd


def load_csv(path):
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["msgs"] = df["payload"].map(json.loads)
    return df

def load_data(data_dir, limit=0):
    train, val, test = (load_csv(os.path.join(data_dir, f"{n}.csv")) for n in ("train", "val", "test"))
    if limit:
        train, val, test = train.head(limit), val.head(max(50, limit // 4)), test.head(max(50, limit // 4))
    return train, val, test


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def write_jsonl(rows, path):
    with open(path, 'w', encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

def result_record(r):
    """DialogResult -> строка valid_scores.jsonl / test_scores.jsonl."""
    return dict(chat_id=r.chat_id, vertical=r.vertical, best=r.best, diff=round(r.diff, 4),
                cands=[[c, round(s, 4)] for c, s in r.cands],
                mentions=[[m.msg, m.start, m.end, m.text, round(m.score, 4)] for m in r.mentions])


def save_results(results, path):
    write_jsonl([result_record(r) for r in results], path)

def save_answer(chat_ids, preds, path):
    """answer.csv: chat_id как строки, пустой ответ -> NONE."""
    ans = pd.DataFrame({"chat_id": [str(c) for c in chat_ids],
                        "target_price": [p if str(p).strip() else "NONE" for p in preds]})
    ans.to_csv(path, index=False)
    return ans