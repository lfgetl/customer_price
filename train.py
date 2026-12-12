import os
import json
from sklearn.model_selection import StratifiedKFold
import hydra
import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from source.model import EncoderModel
from source.trainer import Trainer
from source.data_loading import load_data, save_answer, save_results, write_jsonl
from source.data_processing import FeatureExtractor, Batcher, Decoder
from source.metrics import ScoreBoard, report, candidate_recall, apply_taus

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def candidate_record(r, row_idx, target=None):
    mention_by_text = {}
    for m in r.mentions:
        mention_by_text.setdefault(m.text, m)

    candidates = []
    for text, score in r.cands:
        m = mention_by_text.get(text)
        candidates.append({
            "text": text,
            "score": round(float(score), 6),
            "msg_idx": m.msg_idx if m else None,
            "start": m.start if m else None,
            "end": m.end if m else None,
        })

    record = {
        "row_idx": int(row_idx),
        "chat_id": str(r.chat_id),
        "vertical": r.vertical,
        "best": r.best,
        "diff": round(float(r.diff), 6),
        "candidates": candidates,
    }
    if target is not None:
        record["target"] = str(target)
    return record



def save_candidates(df, results, path, row_indices=None):
    if row_indices is None:
        row_indices = range(len(df))

    rows = []
    for i, (r, row_idx) in enumerate(zip(results, row_indices)):
        target = df.iloc[i]["target"] if "target" in df.columns else None
        rows.append(candidate_record(r, row_idx, target))

    write_jsonl(rows, path)


@hydra.main(version_base=None, config_path="source/configs", config_name="baseline")
def main(config):
    if config.trainer.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(config.trainer.device)

    os.makedirs(config.out_dir, exist_ok=True)
    train, val, test = load_data(config.data_dir, config.limit)
    print(f"train {len(train)} | valid {len(val)} | test {len(test)}")

    tokenizer = AutoTokenizer.from_pretrained(config.encoder)
    tokenizer.model.max_length = 10 ** 6

    fe = FeatureExtractor(tokenizer, config.max_len)
    ftrain, ktrain = fe.featurize(train, True)
    fval, kval = fe.featurize(val, False)
    ftest, ktest = fe.featurize(test, False)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    decoder = Decoder(config.max_span, config.raw_k, config.top_k)
    val_targets = val["target"].tolist()

    def make_trainer(seed):
        set_seed(seed)
        model = EncoderModel(config.encoder).to(device)
        trainer = Trainer(model, config.trainer, device, Batcher(pad_id))
        return model, trainer

    def validate(trainer, name="valid"):
        pred = trainer.predict(fval, decoder)
        res = decoder.decode(val, fval, kval, pred)
        board = ScoreBoard.from_results(res, val_targets)
        taus, macro = report(name, board)
        candidate_recall(board.vert, [[c for c, _ in r.cands] for r in res], val_targets)
        return res, taus, macro

    # ---------------------------------------------------------
    # 5-fold OOF для train
    # ---------------------------------------------------------
    if config.folds.enabled:
        n_splits = config.folds.n_splits
        seed = config.folds.seed

        print(f"\nЗапускаю {n_splits}-fold OOF")

        strata = (
            train["vertical"].astype(str)
            + "_"
            + (train["target"] != "NONE").astype(str)
        )
        counts = strata.value_counts()
        if counts.min() < n_splits:
            raise ValueError(
                f"Для StratifiedKFold нужно минимум {n_splits} примеров "
                f"в каждой группе. Минимальный размер группы: {counts.min()}"
            )

        splitter = StratifiedKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=seed,
        )

        # ftrain содержит только примеры, для которых удалось найти target.
        # ktrain хранит индексы этих примеров в исходном train.
        oof_rows = [None] * len(train)

        for fold, (train_idx, valid_idx) in enumerate(
            splitter.split(train, strata)
        ):
            print(f"\n========== FOLD {fold + 1}/{n_splits} ==========")

            train_idx_set = set(train_idx.tolist())

            fold_train_features = [
                f for f, orig_idx in zip(ftrain, ktrain)
                if orig_idx in train_idx_set
            ]

            fold_valid_df = train.iloc[valid_idx].reset_index(drop=True)
            fold_valid_features, fold_valid_kept = fe.featurize(
                fold_valid_df, False
            )

            print(
                f"fold train: {len(fold_train_features)} | "
                f"fold valid: {len(fold_valid_features)}"
            )

            model, trainer = make_trainer(seed + fold)
            trainer.fit(fold_train_features)

            # Предсказываем только на holdout-части этого фолда.
            fold_pred = trainer.predict(fold_valid_features, decoder)
            fold_results = decoder.decode(
                fold_valid_df,
                fold_valid_features,
                fold_valid_kept,
                fold_pred,
            )

            for local_idx, (orig_idx, result) in enumerate(
                zip(valid_idx, fold_results)
            ):
                target = fold_valid_df.iloc[local_idx]["target"]
                oof_rows[orig_idx] = candidate_record(
                    result, orig_idx, target
                )

            if config.save_model:
                fold_dir = os.path.join(
                    config.out_dir, "folds", f"fold_{fold}"
                )
                os.makedirs(fold_dir, exist_ok=True)
                torch.save(
                    {k: v.half() for k, v in model.state_dict().items()},
                    os.path.join(fold_dir, "encoder.pt"),
                )

            del model, trainer

        if any(r is None for r in oof_rows):
            raise RuntimeError("Не для всех train-примеров получены OOF-кандидаты")

        folds_dir = os.path.join(config.out_dir, "folds")
        os.makedirs(folds_dir, exist_ok=True)
        oof_path = os.path.join(folds_dir, "train_oof.jsonl")
        write_jsonl(oof_rows, oof_path)
        print(f"\nOOF-кандидаты сохранены: {oof_path}")

    # ---------------------------------------------------------
    # Full-train model: обучение на всём train
    # ---------------------------------------------------------
    print("\n========== FULL TRAIN ==========")

    model, trainer = make_trainer(config.trainer.seed)

    def on_epoch_end(ep):
        pred = trainer.predict(fval, decoder)
        res = decoder.decode(val, fval, kval, pred)
        report(f"valid ep{ep}", ScoreBoard.from_results(res, val_targets))

    trainer.fit(ftrain, on_epoch_end)

    if config.save_model:
        model_path = os.path.join(
            config.out_dir,
            "encoder_full.pt" if config.folds.enabled else "encoder.pt",
        )
        torch.save(
            {k: v.half() for k, v in model.state_dict().items()},
            model_path,
        )

    # ---------------------------------------------------------
    # Validation и test от модели, обученной на всём train
    # ---------------------------------------------------------
    res_val, taus, macro = validate(trainer, "final")
    print(f"F1 on validation: {macro:.4f}")

    res_test = decoder.decode(
        test, ftest, ktest, trainer.predict(ftest, decoder)
    )

    if config.folds.enabled:
        full_dir = os.path.join(config.out_dir, "full")
        os.makedirs(full_dir, exist_ok=True)

        save_candidates(
            val, res_val,
            os.path.join(full_dir, "val_candidates.jsonl"),
        )
        save_candidates(
            test, res_test,
            os.path.join(full_dir, "test_candidates.jsonl"),
        )
        print(f"Кандидаты val/test сохранены в {full_dir}")

    ans = save_answer(
        test["chat_id"],
        apply_taus(res_test, taus),
        os.path.join(config.out_dir, "answer.csv"),
    )
    share = float(np.mean([p != "NONE" for p in ans["target_price"]]))
    print(
        f"\nготово: {config.out_dir}/answer.csv "
        f"({len(ans)} строк, доля с ценой {share:.3f})"
    )



if __name__ == "__main__":
    main()