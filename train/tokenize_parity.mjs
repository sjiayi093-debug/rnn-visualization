// 从 index.html 中提取网页实际使用的 tokenizeSentence / normalizeTokenKey，
// 在 Node 中执行，并把结果输出为 JSON，供 tokenize_parity.py 与 Python 实现逐句比对。
// 用法: node tokenize_parity.mjs <sentences.json>
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const html = fs.readFileSync(path.join(here, '..', 'index.html'), 'utf8');

function extractFunction(name) {
  const marker = 'function ' + name + '(';
  const start = html.indexOf(marker);
  if (start < 0) throw new Error('function not found: ' + name);
  let i = start;
  let depth = 0;
  let seenBrace = false;
  let quote = null;
  let esc = false;
  let lineComment = false;
  let blockComment = false;
  for (; i < html.length; i++) {
    const c = html[i];
    const n = html[i + 1];
    if (lineComment) { if (c === '\n') lineComment = false; continue; }
    if (blockComment) { if (c === '*' && n === '/') { blockComment = false; i++; } continue; }
    if (quote) {
      if (esc) { esc = false; continue; }
      if (c === '\\') { esc = true; continue; }
      if (c === quote) quote = null;
      continue;
    }
    if (c === '/' && n === '/') { lineComment = true; i++; continue; }
    if (c === '/' && n === '*') { blockComment = true; i++; continue; }
    if (c === "'" || c === '"' || c === '`') { quote = c; continue; }
    if (c === '{') { depth++; seenBrace = true; }
    else if (c === '}') { depth--; if (seenBrace && depth === 0) { i++; break; } }
  }
  if (depth !== 0) throw new Error('unbalanced braces for ' + name);
  return html.slice(start, i);
}

const tokenizeSentence = new Function(
  extractFunction('tokenizeSentence') + '\nreturn tokenizeSentence;'
)();
const normalizeTokenKey = new Function(
  extractFunction('normalizeTokenKey') + '\nreturn normalizeTokenKey;'
)();

const payload = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const out = payload.map((text) => {
  const tokens = tokenizeSentence(text);
  return { tokens, keys: tokens.map(normalizeTokenKey) };
});
process.stdout.write(JSON.stringify(out));
