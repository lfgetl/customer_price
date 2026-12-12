
import json
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import DataCollatorWithPadding, BitsAndBytesConfig
from .data_loading import read_jsonl
from .metrics import f1_from

MAX_LENGTH = 768


def build_prompt(tokenizer, vertical, msgs, candidates):
    dialogue = []
    for m in msgs:
        speaker = "Продавец" if m["side"] else "Покупатель"
        dialogue.append(f"{speaker}: {m['text']}")
    candidate_lines = []
    for i, c in enumerate(candidates[:5]):
        candidate_lines.append(
            f"[{i}] price={json.dumps(c['text'], ensure_ascii=False)}; "
            f"score={c.get('score', 0)}; msg_idx={c.get('msg_idx')}"
        )
    content = (
        "Определи максимальную цену, которую покупатель готов заплатить. "
        "Учитывай весь диалог, особенно сообщения покупателя. "
        "Выбери один из предложенных кандидатов или NONE.\n\n"
        "Диалог:\n" + "\n".join(dialogue) +
        f"\n\nВертикаль: {vertical}\n"
        "Кандидаты:\n" +
        ("\n".join(candidate_lines) if candidate_lines else "Нет кандидатов") +
        "\n\nОтвет: выбери индекс кандидата либо NONE."
    )
    messages = [
        {
            "role": "system",
            "content": "Ты классификатор цен в диалогах маркетплейса."
        },
        {"role": "user", "content": content},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )


class CandidateDataset(Dataset):
    def __init__(self, prompts, labels, tokenizer, max_length=MAX_LENGTH):
        self.prompts = prompts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, idx):
        item = self.tokenizer(
            self.prompts[idx],
            truncation=True,
            max_length=self.max_length,
        )
        if self.labels is not None:
            item["labels"] = self.labels[idx]
        return item


def load_split(candidates_path, csv_path, tokenizer, with_labels):
    records = read_jsonl(candidates_path)
    records.sort(key=lambda x: int(x["row_idx"]))
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    prompts, labels, targets, verticals = [], [], [], []
    for rec in records:
        idx = int(rec["row_idx"])
        row = df.iloc[idx]
        if str(row["chat_id"]) != str(rec["chat_id"]):
            raise ValueError(
                f"chat_id mismatch at row_idx={idx}: "
                f"{row['chat_id']} != {rec['chat_id']}"
            )
        msgs = json.loads(row["payload"])
        vertical = rec.get("vertical", row["vertical"])
        candidates = rec.get("candidates", [])[:5]
        prompts.append(build_prompt(tokenizer, vertical, msgs, candidates))
        verticals.append(vertical)
        if with_labels:
            target = rec.get("target", row.get("target", "NONE"))
            target = str(target).strip() or "NONE"
            targets.append(target)
            if target == "NONE":
                label = 5
            else:
                label = next(
                    (i for i, c in enumerate(candidates)
                     if str(c["text"]) == target),
                    5,
                )
            labels.append(label)
    dataset = CandidateDataset(
        prompts, labels if with_labels else None, tokenizer
    )
    return dataset, records, targets, verticals


def decode_classes(class_ids, records):
    predictions = []
    for cls, rec in zip(class_ids, records):
        candidates = rec.get("candidates", [])[:5]
        if 0 <= int(cls) < len(candidates):
            predictions.append(str(candidates[int(cls)]["text"]))
        else:
            predictions.append("NONE")
    return predictions


def evaluate_predictions(predictions, targets, verticals):
    if not (len(predictions) == len(targets) == len(verticals)):
        raise ValueError(
            "predictions, targets и verticals должны иметь одинаковую длину"
        )
    scores = {}
    for vertical in sorted(set(verticals)):
        idx = [i for i, v in enumerate(verticals) if v == vertical]
        P = sum(predictions[i] != "NONE" for i in idx)
        T = sum(targets[i] != "NONE" for i in idx)
        C = sum(
            targets[i] != "NONE" and predictions[i] == targets[i]
            for i in idx
        )
        scores[vertical] = f1_from(P, T, C)
        print(
            f"{vertical}: F1={scores[vertical]:.4f} | "
            f"P={P} T={T} C={C}"
        )
    macro = float(np.mean(list(scores.values()))) if scores else 0.0
    print(f"Macro-F1: {macro:.4f}")
    return macro


def get_bnb_config():
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def make_collator(tokenizer):
    return DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=8,
        return_tensors="pt",
    )
