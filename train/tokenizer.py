"""与网页 index.html 中 tokenizeSentence / normalizeTokenKey 完全一致的 Python 分词实现。

规则（与网页 JS 保持一致）：
- 用字素簇（grapheme cluster）遍历 Unicode 文本，组合 emoji 不会被拆开；
- 中文按单字切分；
- 连续 ASCII 英文字母合并为一个 token；
- 连续 ASCII 数字合并为一个 token；
- 空白只作分隔，不产生 token；
- 其余字符（标点、符号、emoji 等）每个字素簇一个 token。
- 英文词在查词表 / 词向量缓存时按小写归一（normalize_token_key）。
"""
from __future__ import annotations

import regex

# 与 JS 的 Unicode 正则 \s 完全一致（Python 的 \s 不包含 U+FEFF，JS 包含）
_WS_RE = regex.compile(
    r"^[\t\n\v\f\r \u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000\ufeff]+$"
)
_ENG_RE = regex.compile(r"^[A-Za-z]$")
_NUM_RE = regex.compile(r"^[0-9]$")
_ENG_FULL_RE = regex.compile(r"[A-Za-z]+")


def tokenize_sentence(text: str) -> list[str]:
    """与网页 JS tokenizeSentence 逐条同规则的分词实现。"""
    raw = text if isinstance(text, str) else ""
    tokens: list[str] = []
    buf = ""
    mode = ""  # 'eng' | 'num' | ''

    def flush() -> None:
        nonlocal buf, mode
        if buf:
            tokens.append(buf)
            buf = ""
            mode = ""

    for g in regex.findall(r"\X", raw):
        if _WS_RE.match(g):
            flush()
        elif _ENG_RE.match(g):
            if mode == "eng":
                buf += g
            else:
                flush()
                buf = g
                mode = "eng"
        elif _NUM_RE.match(g):
            if mode == "num":
                buf += g
            else:
                flush()
                buf = g
                mode = "num"
        else:
            flush()
            tokens.append(g)
    flush()
    return tokens


def normalize_token_key(token: str) -> str:
    """网页 normalizeTokenKey：纯英文 token 转小写，其余原样。"""
    return token.lower() if _ENG_FULL_RE.fullmatch(token) else token


def encode_tokens(tokens: list[str], vocab: dict[str, int], max_tokens: int | None = None) -> list[int]:
    """把 token 列表转成词表 id；未登录词（含空串）映射到 <UNK>=0，并按网页上限截断。"""
    if max_tokens is not None:
        tokens = tokens[:max_tokens]
    return [vocab.get(normalize_token_key(t), 0) for t in tokens]
