"""加载 SST-2 + ChnSentiCorp，划分训练/验证/测试集，构建词表并编码。

数据来源（公开数据集，Hugging Face 官方 parquet 转换导出）：
  - stanfordnlp/sst2       英文 SST-2
    注意：该数据集官方 test 段没有公开标签（全部为 -1），不能用来算准确率。
    因此本脚本用固定随机种子，从官方 train 中分层抽取 1821 条作为"英文测试集"，
    它们不参与训练与调参；官方 validation(872) 用作验证集。
  - lansinuote/ChnSentiCorp  中文 ChnSentiCorp
    官方 train / validation / test = 9600 / 1200 / 1200，测试集只在最终评估使用。

用法: python3 data.py [--vocab-size 4000] [--seed 20261218]
输出: data/prepared_<vocab>.npz, data/vocab.json, data/split_meta.json
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tokenizer import normalize_token_key, tokenize_sentence

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
MAX_TOKENS = 20  # 与网页 MAX_TOKENS 一致，超出时截取前 20 个 token
ENGLISH_HOLDOUT_TEST = 1821  # 与官方 SST-2 test 条数相同
SPLIT_SEED = 20261218


def _read() -> dict[str, pd.DataFrame]:
    sst_tr = pd.read_parquet(DATA / "sst2_train.parquet").rename(columns={"sentence": "text"})
    sst_va = pd.read_parquet(DATA / "sst2_validation.parquet").rename(columns={"sentence": "text"})
    sst_te = pd.read_parquet(DATA / "sst2_test.parquet").rename(columns={"sentence": "text"})
    chn_tr = pd.read_parquet(DATA / "chnsenticorp_train.parquet")
    chn_va = pd.read_parquet(DATA / "chnsenticorp_validation.parquet")
    chn_te = pd.read_parquet(DATA / "chnsenticorp_test.parquet")
    for df in (sst_tr, sst_va, sst_te, chn_tr, chn_va, chn_te):
        df["text"] = df["text"].astype(str)
        df["label"] = df["label"].astype(int)
    return dict(sst_tr=sst_tr, sst_va=sst_va, sst_te=sst_te,
                chn_tr=chn_tr, chn_va=chn_va, chn_te=chn_te)


def build_splits(seed: int = SPLIT_SEED, holdout: int = ENGLISH_HOLDOUT_TEST) -> dict:
    raw = _read()
    rng = np.random.default_rng(seed)
    sst_tr = raw["sst_tr"].reset_index(drop=True)

    # 英文：从官方 train 分层抽取 held-out test（官方 test 无标签）
    test_pos = []
    for label, idx in sst_tr.groupby("label").groups.items():
        idx = np.asarray(idx)
        n = int(round(holdout * len(idx) / len(sst_tr)))
        test_pos.append(rng.choice(idx, size=n, replace=False))
    test_pos = np.sort(np.concatenate(test_pos)).tolist()
    train_pos = np.setdiff1d(np.arange(len(sst_tr)), test_pos)

    sst_train = sst_tr.iloc[train_pos].reset_index(drop=True).assign(dataset="sst2")
    sst_holdout = sst_tr.iloc[test_pos].reset_index(drop=True).assign(dataset="sst2")
    sst_val = raw["sst_va"].reset_index(drop=True).assign(dataset="sst2")
    chn_train = raw["chn_tr"].reset_index(drop=True).assign(dataset="chnsenticorp")
    chn_val = raw["chn_va"].reset_index(drop=True).assign(dataset="chnsenticorp")
    chn_test = raw["chn_te"].reset_index(drop=True).assign(dataset="chnsenticorp")

    train = pd.concat([sst_train, chn_train], ignore_index=True)
    val = pd.concat([sst_val, chn_val], ignore_index=True)
    test = pd.concat([sst_holdout, chn_test], ignore_index=True)
    return dict(train=train, val=val, test=test, sst_holdout=sst_holdout, sst_val=sst_val)


def tokenize_frame(df: pd.DataFrame) -> list[list[str]]:
    return [tokenize_sentence(t) for t in df["text"]]


def build_vocab(texts: list[str], vocab_size: int) -> tuple[list[str], collections.Counter]:
    counter: collections.Counter = collections.Counter()
    for text in texts:
        for tk in tokenize_sentence(text):
            counter[normalize_token_key(tk)] += 1
    top = [tok for tok, _ in counter.most_common(vocab_size)]
    # 0 号位置保留给 <UNK>；若原始数据里出现过字面量 <UNK> 则跳过，保持语义清晰
    top = [t for t in top if t != "<UNK>"][:vocab_size]
    return ["<UNK>"] + top, counter


def encode(df: pd.DataFrame, vocab: dict[str, int]) -> dict[str, np.ndarray]:
    toks = tokenize_frame(df)
    lens = np.array([min(len(t), MAX_TOKENS) for t in toks], dtype=np.int32)
    ids = np.zeros((len(toks), MAX_TOKENS), dtype=np.int32)
    for i, t in enumerate(toks):
        for j, tk in enumerate(t[:MAX_TOKENS]):
            ids[i, j] = vocab.get(normalize_token_key(tk), 0)
    labels = df["label"].to_numpy(dtype=np.int64)
    dataset = (df["dataset"].to_numpy() == "chnsenticorp").astype(np.int8)
    return dict(ids=ids, labels=labels, lengths=lens, dataset=dataset)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = ap.parse_args()

    split = build_splits(args.seed)
    train, val, test = split["train"], split["val"], split["test"]
    vocab_list, counter = build_vocab(train["text"].tolist(), args.vocab_size)
    vocab = {t: i for i, t in enumerate(vocab_list)}
    print(f"vocab size: {len(vocab_list)} (<UNK> + top {args.vocab_size})")

    enc = {name: encode(df, vocab) for name, df in [("train", train), ("val", val), ("test", test)]}
    # 丢掉 tokenize 后为空的样本（理论上不会出现）
    for name in ("train", "val", "test"):
        keep = enc[name]["lengths"] > 0
        if (~keep).any():
            print(f"{name}: dropping {(~keep).sum()} empty sequences")
            for k in enc[name]:
                enc[name][k] = enc[name][k][keep]

    output = DATA / f"prepared_{args.vocab_size}.npz"
    np.savez_compressed(output, **{f"{split_name}_{k}": v for split_name, d in enc.items()
                                  for k, v in d.items()})
    (DATA / f"vocab_{args.vocab_size}.json").write_text(json.dumps(vocab_list, ensure_ascii=False), encoding="utf-8")

    def ds_counts(df: pd.DataFrame) -> dict:
        return {d: {str(int(lbl)): int(n) for lbl, n in grp["label"].value_counts().sort_index().items()}
                for d, grp in df.groupby("dataset")}

    meta = {
        "dataset": {
            "english": "stanfordnlp/sst2 (Hugging Face)",
            "chinese": "lansinuote/ChnSentiCorp (Hugging Face)",
            "note": "SST-2 official test has no public labels (all -1); the English test is a stratified holdout "
                    "from the official train split, fixed seed, never used for training or tuning.",
        },
        "max_tokens": MAX_TOKENS,
        "vocab_size": len(vocab_list),
        "unk_id": 0,
        "split_seed": args.seed,
        "sizes": {"train": int(len(train)), "validation": int(len(val)), "test": int(len(test))},
        "per_dataset_counts": {"train": ds_counts(train), "validation": ds_counts(val), "test": ds_counts(test)},
        "label_distribution": {
            "train": {str(k): int(v) for k, v in train["label"].value_counts().sort_index().items()},
            "validation": {str(k): int(v) for k, v in val["label"].value_counts().sort_index().items()},
            "test": {str(k): int(v) for k, v in test["label"].value_counts().sort_index().items()},
        },
        "english_holdout_from_sst2_train": len(split["sst_holdout"]),
        "vocab_token_coverage_train": float(sum(c for t, c in counter.most_common(args.vocab_size) if t != "<UNK>")
                                            / sum(counter.values())),
        "length_stats": {
            "train": {"mean": float(enc["train"]["lengths"].mean()),
                       "median": float(np.median(enc["train"]["lengths"]))},
        },
    }
    (DATA / "split_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("saved", output)
    print(json.dumps(meta["sizes"], ensure_ascii=False), json.dumps(meta["label_distribution"], ensure_ascii=False))
    print("OOV rate (train):", 1 - meta["vocab_token_coverage_train"])


if __name__ == "__main__":
    main()
