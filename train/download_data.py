"""下载公开情感数据集（Hugging Face 的 parquet 转换导出）。

  来源:
  - stanfordnlp/sst2（英文 SST-2）: train / validation / test
  - lansinuote/ChnSentiCorp（中文 ChnSentiCorp）: train / validation / test
  - dirtycomputer/weibo_senti_100k（中文 weibo_senti_100k）: train

注意: stanfordnlp/sst2 的官方 test 标签全部为 -1（未公开），
data.py 不会使用它作为准确率评估集，而是从官方 train 中分层留出一部分作为英文测试集。

用法: python3 download_data.py
"""
from __future__ import annotations

from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

URLS = {
    "sst2_train.parquet": "https://huggingface.co/datasets/stanfordnlp/sst2/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
    "sst2_validation.parquet": "https://huggingface.co/datasets/stanfordnlp/sst2/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet",
    "sst2_test.parquet": "https://huggingface.co/datasets/stanfordnlp/sst2/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet",
    "chnsenticorp_train.parquet": "https://huggingface.co/datasets/lansinuote/ChnSentiCorp/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
    "chnsenticorp_validation.parquet": "https://huggingface.co/datasets/lansinuote/ChnSentiCorp/resolve/refs%2Fconvert%2Fparquet/default/validation/0000.parquet",
    "chnsenticorp_test.parquet": "https://huggingface.co/datasets/lansinuote/ChnSentiCorp/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet",
    "weibo_senti_100k_train.parquet": "https://huggingface.co/datasets/dirtycomputer/weibo_senti_100k/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
}


def main() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        out = DATA / name
        if out.exists() and out.stat().st_size > 0:
            print("exists, skip:", name, out.stat().st_size)
            continue
        print("download:", name)
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        out.write_bytes(r.content)
        print("  saved", len(r.content), "bytes")
    print("done ->", DATA)


if __name__ == "__main__":
    main()
