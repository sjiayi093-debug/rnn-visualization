"""用 NumPy 从零训练与网页公式严格一致的 3 维 RNN 情感分类模型。

网络结构（与 index.html 的 computeStep 完全一致）：
    h_t = tanh(Wxh · x_t + Whh · h_{t-1} + bh),  h_0 = [0, 0, 0]
    score = sum(h_T)
    p = sigmoid(score), 二分类交叉熵损失
    score >= 0 → 积极,否则 → 消极

训练: Adam + 梯度裁剪 + 按验证集准确率早停 + 多个随机种子取验证集最优。
训练结束后把参数四舍五入到 2 位小数,并用四舍五入后的参数重新在测试集上评估,
最后写出仓库根目录的 model.json 以及训练报告 train/training_report.json。

用法示例:
    python3 train.py --seeds 1 2 3 4 5 --epochs 40 --lr 0.01 --batch-size 256 --tag exp_lr01
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"
RUNS = HERE / "runs"


# --------------------------------------------------------------------------
# 数据
# --------------------------------------------------------------------------
def load_prepared(vocab_size: int, data_tag: str = ""):
    name = f"prepared_{vocab_size}" + (f"_{data_tag}" if data_tag else "") + ".npz"
    z = np.load(DATA / name)
    out = {}
    for split in ("train", "val", "test"):
        out[split] = {
            "ids": z[f"{split}_ids"],
            "labels": z[f"{split}_labels"],
            "lengths": z[f"{split}_lengths"],
            "dataset": z[f"{split}_dataset"],
        }
    return out


# --------------------------------------------------------------------------
# 模型
# --------------------------------------------------------------------------
def init_params(vocab_size: int, rng: np.random.Generator, emb_std: float, w_std: float):
    E = rng.normal(0.0, emb_std, size=(vocab_size, 3)).astype(np.float64)
    Wxh = rng.normal(0.0, w_std, size=(3, 3)).astype(np.float64)
    Whh = rng.normal(0.0, w_std, size=(3, 3)).astype(np.float64)
    bh = np.zeros(3, dtype=np.float64)
    return [E, Wxh, Whh, bh]


def forward(params, ids, lengths=None, rng=None, dropout=0.0):
    """返回 (scores, cache)。cache 用于反向传播；也用于无梯度评估。"""
    E, Wxh, Whh, bh = params
    B, T = ids.shape
    x = E[ids]  # (B,T,3)
    drop_mask = None
    if dropout > 0.0 and rng is not None:
        keep = 1.0 - dropout
        # embedding dropout（元素级、inverted dropout）；只在训练时启用
        drop_mask = (rng.random(x.shape) < keep).astype(np.float64) / keep
        x = x * drop_mask
    if lengths is None:
        lengths = np.full(B, T, dtype=np.int32)
    mask = np.arange(T)[None, :] < lengths[:, None]
    hs = np.empty((B, T, 3), dtype=np.float64)
    hprev = np.empty((B, T, 3), dtype=np.float64)
    h = np.zeros((B, 3), dtype=np.float64)
    for t in range(T):
        hprev[:, t] = h
        z = x[:, t] @ Wxh.T + h @ Whh.T + bh
        h_new = np.tanh(z)
        h = np.where(mask[:, t, None], h_new, h)
        hs[:, t] = h
    scores = hs[:, T - 1].sum(axis=1)
    return scores, (x, hs, hprev, mask, drop_mask)


def sigmoid(x):
    # 数值稳定版
    out = np.empty_like(x)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ez = np.exp(x[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def bce_loss(scores, labels):
    """mean( log(1+exp(score)) - label*score ), 对 score 完全稳定。"""
    return float(np.mean(np.logaddexp(0.0, scores) - labels * scores))


def loss_and_grads(params, ids, lengths, labels, rng=None, dropout=0.0, label_smoothing=0.0):
    E, Wxh, Whh, bh = params
    B, T = ids.shape
    scores, (x, hs, hprev, mask, drop_mask) = forward(params, ids, lengths, rng=rng, dropout=dropout)
    if label_smoothing > 0.0:
        labels = labels * (1.0 - label_smoothing) + 0.5 * label_smoothing
    loss = bce_loss(scores, labels)

    # dL/dscore: sigmoid(score) - label, 平均到 batch
    ds = (sigmoid(scores) - labels) / B
    dh = np.repeat(ds[:, None], 3, axis=1)
    dE = np.zeros_like(E)
    dWxh = np.zeros_like(Wxh)
    dWhh = np.zeros_like(Whh)
    dbh = np.zeros_like(bh)

    for t in range(T - 1, -1, -1):
        active = mask[:, t]
        z_t = hs[:, t]  # tanh 输出
        dz = dh * (1.0 - z_t * z_t) * active[:, None]
        dWxh += dz.T @ x[:, t]
        dWhh += dz.T @ hprev[:, t]
        dbh += dz.sum(axis=0)
        dx = dz @ Wxh
        if drop_mask is not None:
            dx *= drop_mask[:, t]
        np.add.at(dE, ids[:, t], dx)
        dh = np.where(active[:, None], dz @ Whh, dh)

    grads = [dE, dWxh, dWhh, dbh]
    return loss, grads


def accuracy(params, ids, lengths, labels):
    scores, _ = forward(params, ids, lengths)
    pred = (scores >= 0).astype(np.int64)
    return float(np.mean(pred == labels)), scores


def accuracy_breakdown(params, ids, lengths, labels, dataset):
    """整体验证集及各数据来源的准确率（用于判断中英文分别有没有变好）。"""
    scores, _ = forward(params, ids, lengths)
    pred = (scores >= 0).astype(np.int64)
    out = {"overall": float(np.mean(pred == labels))}
    for idx, name in [(0, "english"), (1, "chnsenticorp"), (2, "weibo")]:
        m = dataset == idx
        if m.any():
            out[name] = float(np.mean(pred[m] == labels[m]))
    m = dataset != 2
    if m.any() and not np.all(m):
        out["legacy"] = float(np.mean(pred[m] == labels[m]))
    return out


def flatten_pack(params):
    """序列化 params 为可 .npz 保存的数组字典（float64）。"""
    E, Wxh, Whh, bh = params
    return dict(E=E, Wxh=Wxh, Whh=Whh, bh=bh)


# --------------------------------------------------------------------------
# Adam
# --------------------------------------------------------------------------
class Adam:
    def __init__(self, params, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, weight_decay=0.0):
        self.lr = lr
        self.b1, self.b2, self.eps, self.wd = beta1, beta2, eps, weight_decay
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.step = 0

    def update(self, params, grads, lr=None):
        lr = self.lr if lr is None else lr
        self.step += 1
        b1, b2 = self.b1, self.b2
        bc1 = 1.0 - b1 ** self.step
        bc2 = 1.0 - b2 ** self.step
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = b1 * self.m[i] + (1 - b1) * g
            self.v[i] = b2 * self.v[i] + (1 - b2) * (g * g)
            mhat = self.m[i] / bc1
            vhat = self.v[i] / bc2
            if self.wd:
                p -= lr * self.wd * p
            p -= lr * mhat / (np.sqrt(vhat) + self.eps)


def clip_global_norm(grads, max_norm):
    if max_norm is None or max_norm <= 0:
        return
    total = math.sqrt(sum(float(np.sum(g * g)) for g in grads))
    if total > max_norm:
        scale = max_norm / (total + 1e-12)
        for g in grads:
            g *= scale


# --------------------------------------------------------------------------
# 训练单个种子
# --------------------------------------------------------------------------
def train_one_seed(data, args, seed, out_dir: Path):
    rng = np.random.default_rng(seed)
    V = int(data["train"]["ids"].max()) + 1
    # 以 prepared 的词表大小为准（ids 中出现过的最大 id + 1 可能小于词表，这里从数据传进来）
    V = data["vocab_size"]

    params = init_params(V, rng, args.emb_std, args.w_std)
    opt = Adam(params, lr=args.lr, weight_decay=args.weight_decay)

    train = data["train"]
    val = data["val"]
    N = len(train["labels"])
    best = {"val_acc": -1.0, "epoch": 0, "params": None}

    history = []
    epochs_without_improve = 0
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        perm = rng.permutation(N)
        total_loss = 0.0
        nb = 0
        # 线性学习率衰减: 每 epoch 结束时 cosine -> lr * (0.05 + 0.95*(1+cos)/2)
        if args.lr_schedule == "cosine":
            progress = (epoch - 1) / max(1, args.epochs)
            lr_epoch = args.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * progress)))
        else:
            lr_epoch = args.lr

        for start in range(0, N, args.batch_size):
            idx = perm[start:start + args.batch_size]
            ids = train["ids"][idx]
            lengths = train["lengths"][idx]
            labels = train["labels"][idx].astype(np.float64)
            loss, grads = loss_and_grads(params, ids, lengths, labels, rng=rng,
                                          dropout=args.dropout, label_smoothing=args.label_smoothing)
            clip_global_norm(grads, args.clip)
            opt.update(params, grads, lr=lr_epoch)
            total_loss += loss
            nb += 1

        val_metrics = accuracy_breakdown(params, val["ids"], val["lengths"], val["labels"], val["dataset"])
        val_acc = val_metrics["overall"]
        select_acc = val_metrics.get(args.select_metric, val_acc)
        train_acc, _ = accuracy(params, train["ids"][:5000], train["lengths"][:5000],
                                 train["labels"][:5000])
        history.append({"epoch": epoch, "train_loss": total_loss / nb, "val_acc": val_acc,
                        "val_select": select_acc, "val_breakdown": val_metrics,
                        "train_acc_subset": train_acc, "lr": lr_epoch,
                        "elapsed": round(time.time() - t0, 1)})
        marker = ""
        if select_acc > best["val_acc"]:
            best = {"val_acc": select_acc, "val_metrics": val_metrics,
                    "epoch": epoch, "params": [p.copy() for p in params]}
            epochs_without_improve = 0
            marker = " *best*"
        else:
            epochs_without_improve += 1
        by = " ".join(f"{k}={v:.3f}" for k, v in val_metrics.items() if k != "overall")
        print(f"[seed {seed}] epoch {epoch:2d} loss {total_loss / nb:.4f} "
              f"val_acc {val_acc:.4f} [select {args.select_metric}={select_acc:.4f}; {by}] "
              f"train_acc {train_acc:.3f}{marker}", flush=True)

        if epochs_without_improve >= args.patience:
            print(f"[seed {seed}] early stop at epoch {epoch} (best epoch {best['epoch']}, "
                  f"best val_acc {best['val_acc']:.4f})", flush=True)
            break
        if args.stop_if_perfect and best["val_acc"] >= 0.999:
            break

    # 保存该种子最优参数
    seed_dir = out_dir / f"seed{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    np.savez(seed_dir / "best_params.npz", **flatten_pack(best["params"]), epoch=best["epoch"],
             val_acc=best["val_acc"])
    (seed_dir / "history.json").write_text(json.dumps(history, ensure_ascii=False, indent=1), encoding="utf-8")

    return {"seed": seed, "best_val_acc": best["val_acc"], "best_epoch": best["epoch"],
            "best_val_metrics": best.get("val_metrics", {}),
            "epochs_run": len(history), "elapsed_sec": round(time.time() - t0, 1),
            "best_params": best["params"]}


# --------------------------------------------------------------------------
# 四舍五入到 2 位小数（不是 Python/Numpy 的银行家舍入）
# --------------------------------------------------------------------------
def round_half_up_2(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    sign = np.sign(a)
    return sign * np.floor(np.abs(a) * 100.0 + 0.5 + 1e-9) / 100.0


def round_params(params):
    return [round_half_up_2(p) for p in params]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=4000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--lr-schedule", choices=["constant", "cosine"], default="cosine")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--dropout", type=float, default=0.0, help="embedding dropout 概率（训练时）")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--select-metric", choices=["overall", "legacy", "english", "chnsenticorp", "weibo"],
                    default="overall", help="按哪个验证指标选择最佳 epoch / 种子")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--emb-std", type=float, default=0.1)
    ap.add_argument("--w-std", type=float, default=0.5)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--stop-if-perfect", action="store_true")
    ap.add_argument("--tag", type=str, default="exp")
    ap.add_argument("--data-tag", type=str, default="", help="备用数据文件后缀，如 noweibo")
    ap.add_argument("--export", action="store_true", help="把验证集最优模型的四舍五入权重写入 model.json")
    ap.add_argument("--skip-training", action="store_true",
                    help="不训练，直接用已有 runs/<tag>/final_state.json 导出")
    args = ap.parse_args()

    data = load_prepared(args.vocab_size, args.data_tag)
    data["vocab_size"] = args.vocab_size + 1  # prepared_<N> 有 <UNK> + N 个词

    out_dir = RUNS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    state_path = out_dir / "final_state.json"
    if args.skip_training and state_path.exists():
        state = json.loads(state_path.read_text())
        print("skip training; loaded", state_path)
    else:
        results = []
        for seed in args.seeds:
            print(f"=== seed {seed} ===", flush=True)
            r = train_one_seed(data, args, seed, out_dir)
            results.append({k: v for k, v in r.items() if k != "best_params"})
            # 顺便把该种子最优的 val_acc 也存到 json（train_one_seed 已存 npz）

        best = max(results, key=lambda r: r["best_val_acc"])
        best_seed = best["seed"]

        # 重新载入最优种子的参数
        npz = np.load(out_dir / f"seed{best_seed}" / "best_params.npz")
        params = [npz["E"].copy(), npz["Wxh"].copy(), npz["Whh"].copy(), npz["bh"].copy()]

        state = dict(args=vars(args), best_seed=best_seed, results=results,
                     best_val_acc=best["best_val_acc"], best_epoch=best["best_epoch"])
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        np.savez(out_dir / "best_params.npz", **flatten_pack(params),
                 seed=best_seed, val_acc=best["best_val_acc"], epoch=best["best_epoch"])

    # ---------- 导出：验证集最优模型 → 四舍五入 → 用四舍五入后的权重重新测测试集 ----------
    if args.export:
        best_path = out_dir / "best_params.npz"
        import sys
        sys.path.insert(0, str(HERE))
        from export_model import export_model  # 延迟导入，避免循环
        export_model(best_path=best_path, state_path=state_path, vocab_size=args.vocab_size,
                     tag=args.tag)


if __name__ == "__main__":
    main()
