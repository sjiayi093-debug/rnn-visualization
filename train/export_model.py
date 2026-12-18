"""把验证集最优的 3 维 RNN 权重四舍五入到 2 位小数，评估，并导出 model.json。

- 四舍五入: 真正的四舍五入（half-up），不是银行家舍入。
- 用四舍五入后的权重重新在测试集上评估，报告的数字以这个为准。
- 测试集全程只在这里做最终评估，不参与训练与调参。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"
sys.path.insert(0, str(HERE))

from data import MAX_TOKENS  # noqa: E402
from tokenizer import normalize_token_key, tokenize_sentence  # noqa: E402
from train import accuracy, forward, round_params  # noqa: E402


def _load(state_path: Path):
    state = json.loads(state_path.read_text())
    args = state["args"]
    vocab_size = args["vocab_size"]
    suffix = f"_{args['data_tag']}" if args.get("data_tag") else ""
    z = np.load(DATA / f"prepared_{vocab_size}{suffix}.npz")
    vocab_list = json.loads((DATA / f"vocab_{vocab_size}{suffix}.json").read_text())
    return state, z, vocab_list


def _evaluate(params, ids, lengths, labels, dataset=None):
    scores, _ = forward(params, ids, lengths)
    pred = (scores >= 0).astype(np.int64)
    acc = float(np.mean(pred == labels))
    result = {"accuracy": acc, "correct": int((pred == labels).sum()), "total": int(len(labels))}
    if dataset is not None:
        for name, m in (("english", dataset == 0), ("chinese", dataset != 0),
                        ("chnsenticorp", dataset == 1), ("weibo", dataset == 2)):
            if m.any():
                result[name] = {"accuracy": float(np.mean(pred[m] == labels[m])),
                                "correct": int((pred[m] == labels[m]).sum()), "total": int(m.sum())}
    return result, scores


def _forward_one(params, tokens, vectors, vocab_keys):
    """完全按网页 computeStep 的方式逐 token 前向；返回最终的 steps。"""
    E, Wxh, Whh, bh = params
    h = np.zeros(3)
    out = []
    for tk in tokens:
        key = normalize_token_key(tk)
        is_oov = key not in vocab_keys
        x = np.array(vectors.get(key, vectors["<UNK>"]), dtype=np.float64)
        u = Wxh @ x
        v = Whh @ h
        z = u + v + bh
        h = np.tanh(z)
        score = float(h.sum())
        out.append({"token": tk, "key": key, "oov": is_oov, "x": x.tolist(),
                    "u": u.tolist(), "v": v.tolist(), "z": z.tolist(), "h": h.tolist(),
                    "score": score, "pred": "积极" if score >= 0 else "消极"})
    return out


def export_model(best_path: Path, state_path: Path, vocab_size: int = 4000, tag: str = "exp"):
    dp = np.load(best_path)
    raw = [dp["E"].astype(np.float64), dp["Wxh"].astype(np.float64),
           dp["Whh"].astype(np.float64), dp["bh"].astype(np.float64)]
    state, z, vocab_list = _load(state_path)
    vocab = {t: i for i, t in enumerate(vocab_list)}

    rounded = round_params(raw)
    E2, Wxh2, Whh2, bh2 = rounded
    tok_to_vec = {t: [float(v) for v in E2[i]] for i, t in enumerate(vocab_list) if t != "<UNK>"}
    unk_vec = [float(v) for v in E2[0]]
    vectors = dict(tok_to_vec)
    vectors["<UNK>"] = unk_vec

    test = {k: z[f"test_{k}"] for k in ("ids", "labels", "lengths", "dataset")}
    val = {k: z[f"val_{k}"] for k in ("ids", "labels", "lengths", "dataset")}

    test_raw, _ = _evaluate(raw, **test)
    test_rounded, test_scores = _evaluate(rounded, **test)
    val_rounded, _ = _evaluate(rounded, **val)

    # 多数类基线（在同一个测试集上）
    test_labels = test["labels"]
    pos = int((test_labels == 1).sum())
    neg = int((test_labels == 0).sum())
    majority = "positive" if pos >= neg else "negative"
    baseline_acc = max(pos, neg) / len(test_labels)

    n_params = int(E2.size + Wxh2.size + Whh2.size + bh2.size)
    split_meta = json.loads((DATA / "split_meta.json").read_text())
    sizes = {"train": int(len(z["train_labels"])), "validation": int(len(z["val_labels"])),
             "test": int(len(z["test_labels"]))}

    # 8 个指定句子的预测（用四舍五入后的参数和网页同一分词规则）
    sample_sentences = [
        "I love you, China!",
        "This movie is great!",
        "This is terrible.",
        "I do not like it.",
        "我今天很开心",
        "这个产品太差了",
        "服务很好,下次还会来",
        "一点都不好用。",
    ]
    sample_predictions = []
    for s in sample_sentences:
        toks = tokenize_sentence(s)
        toks = toks[:MAX_TOKENS]
        steps = _forward_one(rounded, toks, vectors, vocab)
        last = steps[-1] if steps else None
        sample_predictions.append({
            "sentence": s,
            "tokens": toks,
            "score": (round(last["score"], 6) if last else None),
            "prediction": (last["pred"] if last else None),
            "oov_tokens": [x["token"] for x in steps if x["oov"]],
        })

    meta = {
        "schema": "rnn-sentiment-3d-v1",
        "dim": 3,
        "vocabSize": len(vocab_list),
        "nParams": n_params,
        "testAccuracy": round(test_rounded["accuracy"], 6),
        "testCorrect": test_rounded["correct"],
        "testTotal": test_rounded["total"],
        "baselineAccuracy": round(baseline_acc, 6),
        "baselineMajority": majority,
        "trainSize": sizes["train"],
        "validationSize": sizes["validation"],
        "testSize": sizes["test"],
        "datasetLabel": ("SST-2（英文）+ ChnSentiCorp（中文）" if not split_meta.get("weibo_used")
                         else "SST-2（英文）+ ChnSentiCorp + weibo_senti_100k（中文）"),
        "datasetNote": "公开情感数据集，train/validation/test 固定划分；测试集不参与训练与调参",
        "disclaimer": "模型很小，对反讽、否定、长句等情况可能出错。",
        "maxTokens": MAX_TOKENS,
        "trainCommand": "python3 train/data.py --vocab-size 5000 --vocab-mode raw --exclude-weibo && "
                        "python3 train/train.py --vocab-size 5000 --data-tag noweibo --seeds 41 42 43 44 45 "
                        "--epochs 40 --lr 0.005 --dropout 0.1 --label-smoothing 0.05 --tag final --export",
        "rounding": "所有权重与词向量四舍五入到 2 位小数后固定；刷新页面不再改变参数。",
        "seed": int(dp["seed"]) if "seed" in dp else None,
        "bestValAccuracy": round(float(dp["val_acc"]), 6) if "val_acc" in dp else None,
        "bestEpoch": int(dp["epoch"]) if "epoch" in dp else None,
        "tag": tag,
    }

    model = {
        "meta": meta,
        "Wxh": [[float(v) for v in row] for row in Wxh2],
        "Whh": [[float(v) for v in row] for row in Whh2],
        "bh": [float(v) for v in bh2],
        "vocab": tok_to_vec,
        "unk": unk_vec,
    }
    (ROOT / "model.json").write_text(json.dumps(model, ensure_ascii=False, separators=(",", ":")),
                                       encoding="utf-8")

    report = {
        "tag": tag,
        "state": state,
        "rounding": "half-up to 2 decimals",
        "test_accuracy_raw_weights": test_raw,
        "test_accuracy_rounded_weights": test_rounded,
        "validation_accuracy_rounded_weights": val_rounded,
        "sizes": sizes,
        "baseline": {"majority_class": majority, "accuracy": baseline_acc,
                     "positive": pos, "negative": neg, "total": int(len(test_labels))},
        "n_params": n_params,
        "vocab_size": len(vocab_list),
        "split": split_meta,
        "sample_predictions": sample_predictions,
    }
    (HERE / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", ROOT / "model.json")
    print("test accuracy (rounded weights):", test_rounded["accuracy"], test_rounded["correct"], "/", test_rounded["total"])
    print("test accuracy (raw weights):", test_raw["accuracy"])
    print("baseline majority:", baseline_acc, majority)
    print("per-language:", test_rounded.get("english"), test_rounded.get("chinese"))
    print("n_params:", n_params)
    for p in sample_predictions:
        print(f"  {p['sentence']!r} -> score {p['score']} {p['prediction']} oov={p['oov_tokens']}")
    return report


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="final")
    ap.add_argument("--vocab-size", type=int, default=4000)
    args = ap.parse_args()
    out_dir = HERE / "runs" / args.tag
    export_model(out_dir / "best_params.npz", out_dir / "final_state.json",
                 vocab_size=args.vocab_size, tag=args.tag)


if __name__ == "__main__":
    main()
