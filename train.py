import os
import hydra
import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer
from source.model import EncoderModel
from source.trainer import Trainer
from source.data_loading import load_data, save_answer, save_results
from source.data_processing import FeatureExtractor, Batcher, Decoder
from source.metrics import ScoreBoard, report, candidate_recall, apply_taus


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
    ftrain, _ = fe.featurize(train, True)
    fval, kval = fe.featurize(val, False)
    ftest, ktest = fe.featurize(test, False)

    model = EncoderModel(config.encoder).to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    trainer = Trainer(model, config.trainer, device, Batcher(pad_id))
    val_targets = val["target"].tolist()
    decoder = Decoder(config.max_span, config.raw_k, config.top_k)

    def on_epoch_end(ep):
        pred = trainer.predict(fval, decoder)
        res = decoder.decode(val, fval, kval, pred)
        report(f"valid ep{ep}", ScoreBoard.from_results(res, val_targets))

    trainer.fit(ftrain, on_epoch_end)
    if config.save_model:
        torch.save({k: v.half() for k, v in model.state_dict().items()}, os.path.join(config.out_dir, "encoder.pt"))

    pred_val = trainer.predict(fval, decoder)
    res = decoder.decode(val, fval, kval, pred_val)
    board = ScoreBoard.from_results(res, val_targets)
    taus, macro = report("final", board)
    print(f"F1 on validation: {macro:.4f}")
    candidate_recall(board.vert, [[c for c, _ in r.cands] for r in res], val_targets)

    res_test = decoder.decode(test, ftest, ktest, trainer.predict(ftest, decoder))
    ans = save_answer(test["chat_id"], apply_taus(res_test, taus), os.path.join(config.out_dir, "answer.csv"))
    share = float(np.mean([p != "NONE" for p in ans["target_price"]]))
    print(f"\nготово: {config.out_dir}/answer.csv ({len(ans)} строк, доля с ценой {share:.3f})")




if __name__ == "__main__":
    main()