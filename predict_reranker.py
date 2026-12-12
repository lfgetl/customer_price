import hydra
import os
import numpy as np
import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from peft import PeftModel

from source.reranker import (
    load_split, decode_classes, get_bnb_config, make_collator,
)

DATA_DIR = "data"
TEST_CANDIDATES = "out/full/test_candidates.jsonl"

@hydra.main(version_base=None, config_path="source/configs", config_name="reranker")
def main(config):
    adapter_dir = config.out_dir
    out_path = config.answer_path
    if not torch.cuda.is_available():
        raise RuntimeError("Для загрузки 4-bit модели нужен CUDA GPU")

    tokenizer = AutoTokenizer.from_pretrained(adapter_dir)
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "left"
    test_ds, test_records, _, _ = load_split(
        TEST_CANDIDATES,
        os.path.join(DATA_DIR, "test.csv"),
        tokenizer,
        with_labels=False,
    )
    base = AutoModelForSequenceClassification.from_pretrained(
        config.model,
        num_labels=config.num_labels,
        pad_token_id=tokenizer.pad_token_id,
        quantization_config=get_bnb_config(),
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    args = TrainingArguments(
        output_dir=config.tmp_dir,
        per_device_eval_batch_size=4,
        fp16=True,
        report_to="none",
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=args,
        data_collator=make_collator(tokenizer),
    )

    output = trainer.predict(test_ds)
    logits = output.predictions
    if isinstance(logits, tuple):
        logits = logits[0]

    classes = np.argmax(logits, axis=-1)
    predictions = decode_classes(classes, test_records)

    answer = pd.DataFrame({
        "chat_id": [str(r["chat_id"]) for r in test_records],
        "target_price": predictions,
    })
    answer.to_csv(out_path, index=False)
    print(f"Saved {out_path}: {len(answer)} rows")
    print(f"Share with price: {(answer.target_price != 'NONE').mean():.4f}")


if __name__ == "__main__":
    main()
