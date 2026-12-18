"""对照测试：Python tokenizer 与网页 index.html 里的 JS tokenizer 是否逐 token 完全一致。

用法:
    python3 tokenize_parity.py                # 固定边界用例 + 数据集抽样
    python3 tokenize_parity.py --all          # 额外跑全部数据集句子（约 8 万句）
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tokenizer import normalize_token_key, tokenize_sentence  # noqa: E402

CURATED = [
    "I love you, China!",
    "我今天很开心",
    "This movie is great!",
    "This is terrible.",
    "I do not like it.",
    "这个产品太差了",
    "服务很好,下次还会来",
    "一点都不好用。",
    "我爱AI2026",
    "太棒了！🎉❤️",
    "I love love you Love",
    "  mixed   CASE 0123 ...  ",
    "Hello,world! 100% 7.5 A1B2 中英 mixed 😀😃😄",
    "👨‍👩‍👧‍👦 家庭 👍🏽 🇨🇳 1️⃣ ❤️",
    "e\u0301 vs é, ñ, ﬀ, ℃, ½",
    "A1B2 C++ c# foo_bar 3.14 1,000",
    "😀a😀 😀1😀 😀\u0020😀",
    "“你好”……——！？《书名》",
    "第一行\n第二行\t第三列",
    "\u00a0全角空格\u3000和\r\n换行\ufeffBOM\u200b零宽",
    "",
    "     ",
    "a\r\nb",
    "🇨🇳🇨🇳🇨🇳",
    "🏳️‍🌈🏴‍☠️",
    "❤️‍🔥",
    "12abc34DEF56",
    "abc-def_ghi/jkl",
    "。《》{}[]()<>+=*/\\%$#@!?;:\"'`~^|&",
]


def load_dataset_sentences(limit_per_file: int | None) -> list[str]:
    import pandas as pd

    data_dir = HERE / "data"
    if not data_dir.exists():
        return []
    texts: list[str] = []
    text_cols = ("sentence", "text", "review")
    for path in sorted(data_dir.glob("*.parquet")):
        df = pd.read_parquet(path)
        col = next(c for c in text_cols if c in df.columns)
        series = df[col].astype(str)
        if limit_per_file is not None and len(series) > limit_per_file:
            series = series.sample(limit_per_file, random_state=20261218)
        texts.extend(series.tolist())
    return texts


def main() -> int:
    all_mode = "--all" in sys.argv
    cases = list(dict.fromkeys(CURATED))
    ds = load_dataset_sentences(None if all_mode else 4000)
    cases.extend(ds)
    # 去重以减小 payload；仍覆盖所有见到过的文本
    cases = list(dict.fromkeys(cases))
    print(f"cases: {len(cases)} sentences ({len(CURATED)} curated + dataset sample)")

    payload_path = Path(tempfile.mkstemp(suffix=".json")[1])
    payload_path.write_text(json.dumps(cases, ensure_ascii=False), encoding="utf-8")
    try:
        proc = subprocess.run(
            ["node", str(HERE / "tokenize_parity.mjs"), str(payload_path)],
            capture_output=True, text=True, timeout=300,
        )
    finally:
        payload_path.unlink(missing_ok=True)
    if proc.returncode != 0:
        print("node failed:", proc.stderr[-2000:])
        return 1
    js_out = json.loads(proc.stdout)

    mismatches = 0
    for text, js in zip(cases, js_out):
        py = tokenize_sentence(text)
        py_keys = [normalize_token_key(t) for t in py]
        if py != js["tokens"] or py_keys != js["keys"]:
            mismatches += 1
            if mismatches <= 10:
                print("MISMATCH:", repr(text))
                print("  py:", py[:50])
                print("  js:", js["tokens"][:50])
    print(f"checked {len(cases)} sentences, mismatches: {mismatches}")
    if mismatches == 0:
        print("PASS: Python and JS tokenizers produce identical tokens.")
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
