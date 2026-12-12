import hydra
import inspect
import os
import random
import numpy as np
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
)
from peft import (
    LoraConfig,
    TaskType,
    get_peft_model,
    prepare_model_for_kbit_training,
)

from source.reranker import (
    load_split, decode_classes, evaluate_predictions,
    get_bnb_config, make_collator,
)

DATA_DIR = "data"

TRAIN_CANDIDATES = "out/folds/train_oof.jsonl"
VAL_CANDIDATES = "out/full/val_candidates.jsonl"

@hydra.main(version_base=None, config_path="source/configs", config_name="reranker")
def main(config):

    out_dir = config.out_dir
    seed = int(config.seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if not torch.cuda.is_available():
        raise RuntimeError("Для QLoRA нужен CUDA GPU")
    base_model = config.model
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    tokenizer.truncation_side = "left"

    train_ds, train_records, train_targets, _ = load_split(
        TRAIN_CANDIDATES,
        os.path.join(DATA_DIR, "train.csv"),
        tokenizer,
        with_labels=True,
    )
    val_ds, val_records, val_targets, val_verticals = load_split(
        VAL_CANDIDATES,
        os.path.join(DATA_DIR, "val.csv"),
        tokenizer,
        with_labels=True,
    )

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)}")

    model = AutoModelForSequenceClassification.from_pretrained(
        base_model,
        num_labels=config.num_labels,
        pad_token_id=tokenizer.pad_token_id,
        quantization_config=get_bnb_config(),
        device_map="auto",
    )
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
    )

    lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=int(config.lora.r),
    lora_alpha=int(config.lora.alpha),
    lora_dropout=float(config.lora.dropout),
    target_modules=list(config.lora.target_modules),
    modules_to_save=(
        list(config.lora.modules_to_save)
        if config.lora.modules_to_save is not None
        else None
    ),
)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Имя аргумента оценки зависит от версии transformers.
    eval_arg = (
        "eval_strategy"
        if "eval_strategy" in inspect.signature(TrainingArguments).parameters
        else "evaluation_strategy"
    )

    def compute_metrics(eval_prediction):
        logits = eval_prediction.predictions
        if isinstance(logits, tuple):
            logits = logits[0]
        predictions = decode_classes(np.argmax(logits, axis=-1), val_records)
        macro_f1 = evaluate_predictions(predictions, val_targets, val_verticals)
        return {"macro_f1": macro_f1}

    training_args = TrainingArguments(
            output_dir=str(out_dir),
            num_train_epochs=float(config.training.num_train_epochs),
            per_device_train_batch_size=int(config.training.per_device_train_batch_size),
            per_device_eval_batch_size=int(config.training.per_device_eval_batch_size),
            gradient_accumulation_steps=int(config.training.gradient_accumulation_steps),
            learning_rate=float(config.training.learning_rate),
            warmup_steps=config.training.warmup_steps,
            weight_decay=float(config.training.weight_decay),
            max_grad_norm=float(config.training.max_grad_norm),
            lr_scheduler_type=str(config.training.lr_scheduler_type),
            optim=str(config.training.optim),
            fp16=bool(config.training.fp16),
            bf16=bool(config.training.bf16),
            gradient_checkpointing=bool(config.training.gradient_checkpointing),
            logging_steps=int(config.training.logging_steps),
            # Оценка и сохранение на одной и той же границе эпохи.
            save_strategy="epoch",
            **{eval_arg: "epoch"},
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            save_total_limit=int(config.training.save_total_limit),
            report_to=str(config.training.report_to),
            remove_unused_columns=bool(config.training.remove_unused_columns),
            dataloader_num_workers=int(config.training.dataloader_num_workers),
            dataloader_pin_memory=bool(config.training.dataloader_pin_memory),
            seed=int(config.seed),
            train_sampling_strategy="group_by_length",
        )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        compute_metrics=compute_metrics,
        data_collator=make_collator(tokenizer),
    )

    trainer.train()
    print(f"\nЛучший checkpoint: {trainer.state.best_model_checkpoint}")
    print(f"Лучшая validation macro-F1: {trainer.state.best_metric}")
    # После train() Trainer уже восстановил лучший checkpoint.
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)

    # Повторная оценка подтверждает результат загруженного лучшего checkpoint.
    print("\nValidation лучшего checkpoint:")
    trainer.evaluate()

    positive = [i for i, t in enumerate(val_targets) if t != "NONE"]
    covered = sum(
        any(str(c["text"]) == val_targets[i]
            for c in val_records[i].get("candidates", [])[:5])
        for i in positive
    )
    recall = covered / max(len(positive), 1)
    print(f"Candidate Recall@5: {recall:.4f}")

    print(f"\nAdapter сохранён в {out_dir}")


if __name__ == "__main__":
    main()
