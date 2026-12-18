// 真实 Chrome 端到端测试（通过 Chrome DevTools Protocol 驱动网页）。
// 前置: Chrome 已开启远程调试（chrome://inspect/#remote-debugging），
//       DevToolsActivePort 位于 ~/Library/Application Support/Google/Chrome/DevToolsActivePort。
// 用法: node e2e_test.mjs
//
// 会在本地启动临时静态服务器，新建一个后台标签页进行测试，结束后关闭该标签页。

import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..');
const MODEL = JSON.parse(fs.readFileSync(path.join(ROOT, 'model.json'), 'utf8'));
const META = MODEL.meta;
const REPORT = JSON.parse(fs.readFileSync(path.join(HERE, 'training_report.json'), 'utf8'));
const SAMPLE = Object.fromEntries(REPORT.sample_predictions.map((p) => [p.sentence, p]));
const P_EXPR = 'app._container._vnode.component.proxy';
const READY_EXPR = 'typeof app !== "undefined" && app._container && app._container._vnode && app._container._vnode.component && app._container._vnode.component.proxy && (app._container._vnode.component.proxy.modelReady || app._container._vnode.component.proxy.modelError)';

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let failures = 0;
const results = [];
function check(name, cond, detail) {
  results.push({ name, pass: !!cond, detail });
  if (!cond) failures++;
  console.log(`${cond ? 'PASS' : 'FAIL'}  ${name}${detail ? '  — ' + detail : ''}`);
}
function approx(a, b, eps = 1e-9) { return Math.abs(a - b) <= eps; }
function to2(v) { return (Math.round(v * 100) / 100).toFixed(2); }

// ---------------------------------------------------------------------------
// 静态 HTTP 服务器
// ---------------------------------------------------------------------------
function startServer() {
  const mime = { '.html': 'text/html; charset=utf-8', '.json': 'application/json; charset=utf-8',
    '.js': 'text/javascript; charset=utf-8', '.md': 'text/plain; charset=utf-8' };
  const srv = http.createServer((req, res) => {
    let p;
    try { p = decodeURIComponent(new URL(req.url, 'http://localhost').pathname); } catch { p = '/'; }
    if (p === '/favicon.ico') { res.writeHead(204); res.end(); return; }
    if (p === '/') p = '/index.html';
    const f = path.join(ROOT, p);
    if (!f.startsWith(ROOT)) { res.writeHead(403); res.end(); return; }
    fs.readFile(f, (err, data) => {
      if (err) { res.writeHead(404, { 'content-type': 'text/plain' }); res.end('not found'); return; }
      res.writeHead(200, { 'content-type': mime[path.extname(f)] || 'application/octet-stream' });
      res.end(data);
    });
  });
  return new Promise((resolve) => srv.listen(0, '127.0.0.1', () => resolve({ srv, port: srv.address().port })));
}

// ---------------------------------------------------------------------------
// 极简 CDP 客户端（Node 24 内置 WebSocket）
// ---------------------------------------------------------------------------
class CDP {
  constructor(url) {
    this.url = url;
    this.ws = new WebSocket(url);
    this.nextId = 0;
    this.pending = new Map();
    this.handlers = [];
  }
  async open() {
    await new Promise((resolve, reject) => {
      this.ws.addEventListener('open', resolve, { once: true });
      this.ws.addEventListener('error', reject, { once: true });
    });
    this.ws.addEventListener('message', (ev) => {
      const m = JSON.parse(ev.data);
      if (m.id) {
        const p = this.pending.get(m.id);
        if (!p) return;
        this.pending.delete(m.id);
        if (m.error) p.reject(new Error(`${m.error.message} (${m.error.code})`));
        else p.resolve(m.result);
      } else {
        for (const h of this.handlers) h(m);
      }
    });
  }
  send(method, params = {}, sessionId) {
    const id = ++this.nextId;
    const msg = { id, method, params };
    if (sessionId) msg.sessionId = sessionId;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify(msg));
    });
  }
  onEvent(h) { this.handlers.push(h); }
}

function getBrowserWs() {
  const portFile = path.join(process.env.HOME, 'Library/Application Support/Google/Chrome/DevToolsActivePort');
  const [port, wsPath] = fs.readFileSync(portFile, 'utf8').trim().split('\n');
  return `ws://127.0.0.1:${port}${wsPath}`;
}

async function main() {
  if (typeof WebSocket === 'undefined') {
    throw new Error('需要 Node.js 24+（内置 WebSocket）');
  }
  const { srv, port } = await startServer();
  const url = `http://127.0.0.1:${port}/index.html`;
  console.log('local server:', url);

  const browser = new CDP(getBrowserWs());
  await browser.open();

  const consoleRecords = [];
  browser.onEvent((m) => {
    if (m.method === 'Runtime.consoleAPICalled') {
      const { type, args } = m.params;
      const text = (args || []).map((a) => (a.value !== undefined ? String(a.value) : (a.description || ''))).join(' ');
      consoleRecords.push({ kind: 'console', type, text });
    } else if (m.method === 'Runtime.exceptionThrown') {
      const d = m.params.exceptionDetails;
      consoleRecords.push({ kind: 'exception', text: d.exception?.description || d.text });
    } else if (m.method === 'Log.entryAdded') {
      const e = m.params.entry;
      consoleRecords.push({ kind: 'log', type: e.level, text: e.text, source: e.source });
    }
  });

  async function newPage() {
    const { targetId } = await browser.send('Target.createTarget', { url: 'about:blank' });
    const { sessionId } = await browser.send('Target.attachToTarget', { targetId, flatten: true });
    const send = (m, p) => browser.send(m, p, sessionId);
    await send('Page.enable');
    await send('Runtime.enable');
    await send('Log.enable');
    await send('Network.enable');
    await send('Page.addScriptToEvaluateOnNewDocument', {
      source: 'window.__pageErrors=[];window.addEventListener("error",e=>window.__pageErrors.push(String(e.message||e.error)));window.addEventListener("unhandledrejection",e=>window.__pageErrors.push("unhandledrejection: "+String(e.reason)));',
    });
    const page = {
      targetId, sessionId, send,
      async ev(expression) {
        const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true });
        if (r.exceptionDetails) {
          throw new Error('page eval exception: ' + (r.exceptionDetails.exception?.description || r.exceptionDetails.text));
        }
        return r.result.value;
      },
      async waitFor(expr, timeout = 30000) {
        const t0 = Date.now();
        for (;;) {
          let v = false;
          try { v = await page.ev(`Boolean(${expr})`); } catch (e) { v = false; }
          if (v) return true;
          if (Date.now() - t0 > timeout) throw new Error('waitFor timeout: ' + expr.slice(0, 120));
          await sleep(100);
        }
      },
      async navigate(u) {
        await send('Page.navigate', { url: u });
        await page.waitFor('document.readyState === "complete"');
        await page.waitFor(READY_EXPR);
      },
      async close() { try { await browser.send('Target.closeTarget', { targetId }); } catch {} },
    };
    await page.navigate(url);
    return page;
  }

  const page = await newPage();
  await page.send('Page.bringToFront');
  // 页面内常用脚本片段
  const P = P_EXPR;
  const setInputAndConfirm = `(async (s) => { const inp=document.querySelector('.sentence-input'); inp.value=s; inp.dispatchEvent(new Event('input',{bubbles:true})); await Vue.nextTick(); document.querySelector('.sentence-form .btn-primary').click(); await Vue.nextTick(); return true; })`;
  const clickNext = `(async () => { document.querySelector('button[aria-label="下一步"]').click(); await Vue.nextTick(); })()`;

  console.log('\n=== 1. 初始加载 / model.json 接入 ===');
  const init = await page.ev(`(async()=>{ const p=${P}; await Vue.nextTick();
    const pick=(s)=>{const el=document.querySelector(s);return el?el.innerText:''};
    return { ready:p.modelReady, loading:p.modelLoading, error:p.modelError,
      inputValue:document.querySelector('.sentence-input').value,
      tokensStr:JSON.stringify(p.tokens), total:p.total, maxStep:p.maxStep,
      timelineNodes:document.querySelectorAll('.tl-node').length,
      prog:pick('.prog-text'),
      metaText:pick('.model-meta'), bodyHasRandom:document.body.innerText.includes('随机'),
      formulaGuide:pick('.formula-guide'), transferWhy:pick('.transfer-why'),
      oov:JSON.stringify(p.xOOV), oovNoteCount:document.querySelectorAll('.oov-note').length,
      meta: p.modelMeta, weightsJson: JSON.stringify({Wxh:p.Wxh, Whh:p.Whh, bh:p.bh}),
      pageErrors:window.__pageErrors||[],
      accuracyText:pick('.model-meta'),
      embRows:document.querySelectorAll('.emb-row').length
    };})()`);
  console.log(JSON.stringify({ ready: init.ready, tokens: init.tokensStr, total: init.total, maxStep: init.maxStep,
    timelineNodes: init.timelineNodes, prog: init.prog, oov: init.oov, oovNoteCount: init.oovNoteCount, embRows: init.embRows }));
  console.log('META TEXT:', init.metaText);
  const W = JSON.parse(init.weightsJson);
  const Wxh = W.Wxh, Whh = W.Whh, bh = W.bh;
  check('model.json 已加载成功，无加载错误', init.ready === true && !init.error, init.error || '');
  check('默认输入值为 "I love you, China!"', init.inputValue === 'I love you, China!');
  check('默认分词为 I/love/you/,/China/!', init.tokensStr === JSON.stringify(['I','love','you',',','China','!']));
  check('默认总时间步 6，初始 maxStep 0', init.total === 6 && init.maxStep === 0);
  check('时间轴节点数 8（h0 + 6 步 + 输出）', init.timelineNodes === 8, String(init.timelineNodes));
  check('进度文字为 时间步 0 / 6', init.prog.trim() === '时间步 0 / 6', init.prog);
  check('页面不再出现“随机”旧文案', init.bodyHasRandom === false);
  check('P0: 公式符号说明可见（先认符号 / Wxh / Whh / bh）', init.formulaGuide.includes('先认符号') && init.formulaGuide.includes('Wxh') && init.formulaGuide.includes('Whh') && init.formulaGuide.includes('bh'));
  check('P0: 隐藏状态传递的“为什么”说明可见', init.transferWhy.includes('为什么还要上一步的 h') && init.transferWhy.includes('Whh'));
  check('默认句子的 6 个词都在词表中（无 OOV 标注）', init.oovNoteCount === 0 && init.oov === JSON.stringify([false,false,false,false,false,false]), init.oov);
  check('词向量表按当前 6 个 token 渲染', init.embRows === 6, String(init.embRows));
  check('模型参数数值为 2 位小数', [...Wxh.flat(), ...Whh.flat(), ...bh].every(n => Math.abs(n*100 - Math.round(n*100)) < 1e-7));
  check('测试集准确率展示正确', init.metaText.includes((META.testAccuracy*100).toFixed(1)+'%'), init.metaText.slice(0,200));
  check('展示数据来源 / 参数量 / 免责声明', init.metaText.includes('SST-2') && init.metaText.includes(META.nParams.toLocaleString('en-US')) && init.metaText.includes('模型很小'));
  check('页面级 window error 为 0', init.pageErrors.length === 0, JSON.stringify(init.pageErrors));

  console.log('\n=== 2. 默认句子逐步点击渲染 ===');
  const defaultSteps = await page.ev(`(async()=>{ const p=${P}; const out=[]; const btn=()=>document.querySelector('button[aria-label="下一步"]');
    for(let k=0;k<6;k++){btn().click(); await Vue.nextTick(); out.push({maxStep:p.maxStep, view:p.view});}
    await Vue.nextTick();
    const verdict=document.querySelector('.verdict-card .badge.lg');
    return {seq:out, finalScore:p.finalScore, finalPred:p.finalPred, done:p.done,
      verdictText:verdict?verdict.innerText:'', prog:document.querySelector('.prog-text').innerText,
      bodyText:document.body.innerText.includes('score = '+p.finalScore.toFixed(2)),
      doneDisable: btn().disabled};
  })()`);
  console.log('default step result:', JSON.stringify(defaultSteps));
  check('6 步点击后 maxStep=6 且 done', defaultSteps.seq.every((x,i)=>x.maxStep===i+1) && defaultSteps.done);
  const defSample = SAMPLE['I love you, China!'];
  check('默认句最终分数 ' + defaultSteps.finalScore.toFixed(2) + ' / ' + defaultSteps.finalPred, defaultSteps.finalPred === defSample.prediction && Math.abs(defaultSteps.finalScore - defSample.score) < 0.01);
  check('DOM 显示 score = ' + defaultSteps.finalScore.toFixed(2), defaultSteps.bodyText);
  check('完成后下一步按钮禁用', defaultSteps.doneDisable === true);

  // 点击已计算节点回顾该步
  const review = await page.ev(`(async()=>{ document.querySelector('.tl-node[data-step="3"]').click(); await Vue.nextTick();
    const p=${P}; const cur=p.cur;
    const detail=document.querySelector('.fblock')?.innerText.slice(0,400)||'';
    return {view:p.view, curJson:cur?JSON.stringify(cur):null,
      uRows: p.uRows.map(r=>r.res), detail,
      transferText: document.querySelector('.transfer-live')?.innerText || '',
      flowSub: document.querySelector('.flow-sub')?.innerText || '' };} )()`);
  const cur3 = JSON.parse(review.curJson);
  // 在 Node 中对返回的 x/prev 做独立计算：
  const prev = JSON.parse(await page.ev(`JSON.stringify(${P}.steps[1].h)`));
  function fwd1(x, hPrev) {
    const u=[0,1,2].map(r=>Wxh[r][0]*x[0]+Wxh[r][1]*x[1]+Wxh[r][2]*x[2]);
    const v=[0,1,2].map(r=>Whh[r][0]*hPrev[0]+Whh[r][1]*hPrev[1]+Whh[r][2]*hPrev[2]);
    const z=[0,1,2].map(r=>u[r]+v[r]+bh[r]);
    const h=z.map(Math.tanh); const score=h[0]+h[1]+h[2];
    return {u,v,z,h,score};
  }
  const expect3 = fwd1(cur3.x, prev);
  let maxDiff = 0;
  for (const k of ['u','v','z','h']) for (let i=0;i<3;i++) maxDiff = Math.max(maxDiff, Math.abs(expect3[k][i]-cur3[k][i]));
  maxDiff = Math.max(maxDiff, Math.abs(expect3.score-cur3.score));
  check('点击节点回顾: view=3 显示 t=3 的 token', review.view===3 && cur3.t===3, JSON.stringify({view:review.view,t:cur3.t,token:cur3.token}));
  check('独立复算 t=3 的 u/v/z/h/score 一致 (maxDiff ' + maxDiff.toExponential(2) + ')', maxDiff < 1e-9);
  check('详细展开面板有数值行', /u\[0\]/.test(review.detail));
  check('P0: 当前步的动态传递说明出现（上一步 h₂ → v → h₃）', review.transferText.includes('上一步的 h₂') && review.transferText.includes('v ='), review.transferText.slice(0,120));
  check('P0: 时间轴当前箭头标出“传给 t = 3”', /传给\s*t\s*=\s*3/.test(review.flowSub), review.flowSub);
  // 复算 t=1 也核对一下
  const step1 = JSON.parse(await page.ev(`JSON.stringify(${P}.steps[0])`));
  const expect1 = fwd1(step1.x, [0,0,0]);
  let md1=0; for (const k of ['u','v','z','h']) for (let i=0;i<3;i++) md1=Math.max(md1, Math.abs(expect1[k][i]-step1[k][i]));
  md1=Math.max(md1, Math.abs(expect1.score-step1.score));
  check('独立复算 t=1 的数值一致 (maxDiff ' + md1.toExponential(2) + ')', md1 < 1e-9);
  const step1Transfer = await page.ev(`(async()=>{ document.querySelector('.tl-node[data-step="1"]').click(); await Vue.nextTick(); return document.querySelector('.transfer-live')?.innerText || ''; })()`);
  check('P0: t=1 的说明解释 h₀ 全零（无上一步）', step1Transfer.includes('第 1 步还没有上一步') && step1Transfer.includes('h₀') && step1Transfer.includes('0.00'), step1Transfer.slice(0,120));

  console.log('\n=== 3. 8 个指定句子（页面中实际运行） ===');
  const sentences = [
    ['I love you, China!', '积极'],
    ['This movie is great!', '积极'],
    ['This is terrible.', '消极'],
    ['I do not like it.', '消极'],
    ['我今天很开心', '积极'],
    ['这个产品太差了', '消极'],
    ['服务很好,下次还会来', '积极'],
    ['一点都不好用。', '消极'],
  ];
  const sampleOut = [];
  for (const [s] of sentences) {
    const r = await page.ev(`(async()=>{ await ${setInputAndConfirm}('${s.replace(/\\/g,'\\\\').replace(/'/g,"\\'")}'); const p=${P};
      for(let i=0;i<p.total;i++){document.querySelector('button[aria-label="下一步"]').click(); await Vue.nextTick();}
      return {tokensStr:JSON.stringify(p.tokens), total:p.total, score:p.finalScore, pred:p.finalPred, done:p.done,
        verdictText:document.querySelector('.verdict-card .badge.lg')?.innerText||'',
        bodyHasScore:document.body.innerText.includes('score = '+p.finalScore.toFixed(2))};})()`);
    sampleOut.push({ sentence: s, ...r });
    console.log(`  ${JSON.stringify(s)} -> tokens=${r.tokensStr} score=${r.score?.toFixed(2)} ${r.pred}`);
  }
  check('8 句都完成时间步（done）并给出最终分数', sampleOut.every(x=>x.done && typeof x.score==='number'));
  check('8 句的 token 数与页面 total 一致', sampleOut.every(x=>x.total===JSON.parse(x.tokensStr).length));
  check('8 句的显示预测与 score 符号一致', sampleOut.every(x=>(x.score>=0?'积极':'消极')===x.pred));
  check('8 句预测与离线导出的 prediction 一致', sampleOut.every(x => x.pred === SAMPLE[x.sentence].prediction));
  const correctCount = sampleOut.filter((x, i) => x.pred === sentences[i][1]).length;
  check('8 句实测与人工标签一致（' + correctCount + '/8）', correctCount === 8, sampleOut.map(x => x.pred).join(','));

  console.log('\n=== 4. 重复词 / 大小写归一 / 跨句向量复用 ===');
  const vec = await page.ev(`(async()=>{ const p=${P};
    await ${setInputAndConfirm}('I love love you');
    const a=p.tokens; const va=JSON.stringify(p.x);
    await ${setInputAndConfirm}('今天');
    const vToday=JSON.stringify(p.x);
    await ${setInputAndConfirm}('I love love you');
    const vb=JSON.stringify(p.x);
    await ${setInputAndConfirm}('Love');
    const vCap=JSON.stringify(p.x);
    return {a, va, vb, same:va===vb, pairEq: JSON.stringify(p.x)===JSON.stringify(p.x),
      p0:p.x[0], cap:vCap, tokensAfterCap:p.tokens, curLoadedModel:p.modelReady};})()`);
  // 重新取一次 I love love you 的 vectors
  const vec2 = await page.ev(`(async()=>{ await ${setInputAndConfirm}('I love love you'); const p=${P};
    return {xJson:JSON.stringify(p.x), tokensStr:JSON.stringify(p.tokens)};})()`);
  const vec2x = JSON.parse(vec2.xJson);
  check('"I love love you" 切分为 4 个 token', vec2.tokensStr===JSON.stringify(['I','love','love','you']), vec2.tokensStr);
  check('两个 love 的词向量完全相等', JSON.stringify(vec2x[1])===JSON.stringify(vec2x[2]), JSON.stringify(vec2x[1]));
  check('切换句子再切回，同一 token 词向量不变', vec.same, vec.va);
  check('"Love" 与 "love" 使用同一词向量', JSON.stringify(JSON.parse(vec.cap)[0])===JSON.stringify(vec2x[1]), vec.cap);
  // OOV 使用 <UNK> 向量
  const oovTest = await page.ev(`(async()=>{ await ${setInputAndConfirm}('zxqwv'); const p=${P}; await Vue.nextTick();
    return {oovStr:JSON.stringify(p.xOOV), xStr:JSON.stringify(p.x), unkStr:JSON.stringify(p.modelUnk),
      vocabHas:Object.prototype.hasOwnProperty.call(p.modelVocab,'zxqwv'),
      noteText:document.querySelector('.oov-note')?.innerText||''};})()`);
  check('OOV 词使用 <UNK> 词向量并显示提示', JSON.parse(oovTest.oovStr)[0]===true && JSON.stringify(JSON.parse(oovTest.xStr)[0])===JSON.stringify(JSON.parse(oovTest.unkStr)) && oovTest.noteText.includes('未登录词'), oovTest.noteText);

  console.log('\n=== 5. 切换句子清零状态、停止自动播放 ===');
  const sw = await page.ev(`(async()=>{ const p=${P};
    await ${setInputAndConfirm}('I love you, China!');
    document.querySelector('button[aria-label="自动播放"]').click();
    await new Promise(r=>setTimeout(r,50));
    const afterStart={maxStep:p.maxStep, playing:p.playing};
    await new Promise(r=>setTimeout(r,1650));
    const afterWait={maxStep:p.maxStep, playing:p.playing};
    await ${setInputAndConfirm}('测试切换');
    await Vue.nextTick();
    const afterSwitch={maxStep:p.maxStep, view:p.view, playing:p.playing, timer:p.timer};
    await new Promise(r=>setTimeout(r,1700));
    const afterIdle={maxStep:p.maxStep, playing:p.playing};
    return {afterStart, afterWait, afterSwitch, afterIdle, tokens:p.tokens};})()`);
  console.log(JSON.stringify(sw));
  check('自动播放会推进步骤', sw.afterStart.playing && sw.afterWait.maxStep>sw.afterStart.maxStep);
  check('切换新输入后 maxStep=0 / view=0 / playing=false / timer=null',
    sw.afterSwitch.maxStep===0 && sw.afterSwitch.view===0 && sw.afterSwitch.playing===false && sw.afterSwitch.timer===null);
  check('切换后等待 1.7s 未再自动推进（旧 timer 已清）', sw.afterIdle.maxStep===0 && sw.afterIdle.playing===false);

  console.log('\n=== 6. 按钮 & 快捷键 & 重置不改参数 ===');
  const weightsBefore = await page.ev(`JSON.stringify({Wxh:${P}.Wxh,Whh:${P}.Whh,bh:${P}.bh})`);
  await page.ev(`(async()=>{ await ${setInputAndConfirm}('测试切换'); })()`);
  const btns = await page.ev(`(async()=>{ const p=${P};
    document.querySelector('button[aria-label="下一步"]').click(); await Vue.nextTick();
    const s1=p.maxStep;
    document.querySelector('button[aria-label="自动播放"]').click(); await new Promise(r=>setTimeout(r,40));
    const s2={playing:p.playing, step:p.maxStep};
    await new Promise(r=>setTimeout(r,1600));
    const s3={playing:p.playing, step:p.maxStep};
    document.querySelector('button[aria-label="自动播放"]').click(); await Vue.nextTick();
    document.querySelector('button[aria-label="重置"]').click(); await Vue.nextTick();
    return {s1,s2,s3, afterPause:{playing:p.playing,step:p.maxStep}, afterReset:{maxStep:p.maxStep,view:p.view}};})()`);
  console.log('buttons test:', JSON.stringify(btns));
  check('下一步按钮 +1', btns.s1===1, String(btns.s1));
  check('自动播放启动并推进，再点暂停', btns.s2.playing && btns.s3.step>btns.s2.step && btns.afterPause.playing===false);
  check('重置后回到 t=0', btns.afterReset.maxStep===0 && btns.afterReset.view===0);

  // 真实键盘输入（CDP Input.dispatchKeyEvent）
  async function key(keyName, code, vk, text) {
    await page.send('Input.dispatchKeyEvent', { type: 'keyDown', key: keyName, code, windowsVirtualKeyCode: vk, nativeVirtualKeyCode: vk, text: text || undefined });
    await page.send('Input.dispatchKeyEvent', { type: 'keyUp', key: keyName, code, windowsVirtualKeyCode: vk, nativeVirtualKeyCode: vk });
    await page.ev('Vue.nextTick()');
  }
  await page.ev('document.activeElement && document.activeElement.blur(); true');
  await key('ArrowRight', 'ArrowRight', 39);
  let afterArrow = await page.ev(`${P}.maxStep`);
  check('快捷键 → 前进一步', afterArrow===1, String(afterArrow));
  await key(' ', 'Space', 32, ' ');
  let spaceState = await page.ev(`JSON.stringify({playing:${P}.playing,maxStep:${P}.maxStep})`).then(JSON.parse);
  check('快捷键 空格 开始自动播放', spaceState.playing===true);
  await key(' ', 'Space', 32, ' ');
  let spaceState2 = await page.ev(`JSON.stringify({playing:${P}.playing,maxStep:${P}.maxStep,timer:${P}.timer})`).then(JSON.parse);
  check('再按空格暂停并清掉 timer', spaceState2.playing===false && spaceState2.timer===null);
  await key('r', 'KeyR', 82);
  let afterR = await page.ev(`${P}.maxStep`);
  check('快捷键 R 重置到 t=0', afterR===0, String(afterR));
  const weightsAfter = await page.ev(`JSON.stringify({Wxh:${P}.Wxh,Whh:${P}.Whh,bh:${P}.bh})`);
  check('重置 / 快捷键不改变参数', weightsBefore===weightsAfter);

  // 刷新页面后参数不变
  await page.navigate(url);
  const afterReload = await page.ev(`JSON.stringify({Wxh:${P}.Wxh,Whh:${P}.Whh,bh:${P}.bh,tokens:${P}.tokens,maxStep:${P}.maxStep})`);
  const reloadObj = JSON.parse(afterReload);
  check('刷新页面后参数保持不变', JSON.stringify({Wxh:reloadObj.Wxh,Whh:reloadObj.Whh,bh:reloadObj.bh})===weightsBefore);
  check('刷新后回到默认句子且 maxStep=0', reloadObj.maxStep===0 && JSON.stringify(reloadObj.tokens)===JSON.stringify(['I','love','you',',','China','!']));

  console.log('\n=== 7. 空输入 / 全空白 ===');
  const emptyTest = await page.ev(`(async()=>{ await ${setInputAndConfirm}('今天'); const p=${P};
    document.querySelector('button[aria-label="下一步"]').click(); await Vue.nextTick();
    const before={maxStep:p.maxStep,total:p.total};
    const inp=document.querySelector('.sentence-input');
    inp.value=''; inp.dispatchEvent(new Event('input',{bubbles:true})); await Vue.nextTick();
    document.querySelector('.sentence-form .btn-primary').click(); await Vue.nextTick();
    const err1=p.inputError; const msgEl=document.querySelector('.input-msg.err');
    const msg1=msgEl?msgEl.innerText:''; const state1={maxStep:p.maxStep,total:p.total,tokens:JSON.stringify(p.tokens)};
    inp.value='   '; inp.dispatchEvent(new Event('input',{bubbles:true})); await Vue.nextTick();
    document.querySelector('.sentence-form .btn-primary').click(); await Vue.nextTick();
    const err2=p.inputError;
    return {before,err1,msg1,state1,err2,body:document.body.innerText.slice(0,50)};})()`);
  console.log(JSON.stringify(emptyTest));
  check('空输入给出提示且不改变当前结果', emptyTest.err1.includes('不能为空或全空白') && emptyTest.msg1.includes('请输入至少一个有效字符') && emptyTest.state1.maxStep===emptyTest.before.maxStep);
  check('全空白输入同样给出提示', emptyTest.err2.includes('不能为空或全空白'));

  console.log('\n=== 8. 超过 60 token 的长句 ===');
  await browser.send('Target.activateTarget', { targetId: page.targetId });
  await page.send('Page.bringToFront');
  await sleep(200);
  console.log('long-test visibility:', await page.ev('document.visibilityState'));
  const MAXT = Number(META.maxTokens || 60);
  const stepTarget = 40;
  const longStr = Array.from({ length: MAXT + 2 }, (_, i) => String.fromCharCode(97 + (i % 26))).join(' '); // 62 tokens
  const longTest = await page.ev(`(async()=>{ await ${setInputAndConfirm}('${longStr}'); const p=${P}; await Vue.nextTick();
    const tl=document.querySelector('.timeline');
    const beforeScroll={sw:tl.scrollWidth,cw:tl.clientWidth,overflow:getComputedStyle(tl).overflowX};
    const nodes=[...document.querySelectorAll('.tl-node')].map(el=>{const r=el.getBoundingClientRect();return {x:r.x,y:r.y,w:r.width,h:r.height};});
    const pageOverflow=document.documentElement.scrollWidth>window.innerWidth+1;
    // 到第 40 步
    for(let i=0;i<${stepTarget};i++){document.querySelector('button[aria-label="下一步"]').click(); await Vue.nextTick();}
    await new Promise(r=>setTimeout(r,1500));
    const on=document.querySelector('.tl-node.on'); const cr=tl.getBoundingClientRect(); const rr=on.getBoundingClientRect();
    const vis={left:rr.left>=cr.left-1,right:rr.right<=cr.right+1,top:rr.top>=cr.top-1,bottom:rr.bottom<=cr.bottom+1,scrollLeft:tl.scrollLeft,text:on.innerText.split('\\n').slice(0,3).join(' ')};
    return {tokensStr:JSON.stringify(p.tokens), n:p.total, notice:p.inputNotice, embRows:document.querySelectorAll('.emb-row').length,
      timelineNodes:document.querySelectorAll('.tl-node').length, beforeScroll,nodes,pageOverflow,vis,maxStep:p.maxStep,
      visibility:document.visibilityState};})()`);
  console.log(JSON.stringify({n:longTest.n, notice:longTest.notice, scroll:longTest.beforeScroll, vis:longTest.vis, pageOverflow:longTest.pageOverflow, visibility:longTest.visibility}));
  const longTokens = JSON.parse(longTest.tokensStr);
  check(`${MAXT+2} token 截断为 ${MAXT} 并提示`, longTest.n===MAXT && longTokens.length===MAXT && longTest.notice.includes(String(MAXT)) && longTest.notice.includes(String(MAXT+2)), longTest.notice);
  check('词向量表与时间轴节点随 ' + MAXT + ' token 更新', longTest.embRows===MAXT && longTest.timelineNodes===MAXT+2, `${longTest.embRows}/${longTest.timelineNodes}`);
  check('隐藏状态时间轴可横向滚动 (scrollWidth>clientWidth)', longTest.beforeScroll.sw>longTest.beforeScroll.cw, JSON.stringify(longTest.beforeScroll));
  check('整页没有横向溢出', longTest.pageOverflow===false);
  let overlaps=0;
  for(let i=0;i<longTest.nodes.length;i++) for(let j=i+1;j<longTest.nodes.length;j++) {
    const a=longTest.nodes[i], b=longTest.nodes[j];
    if (a.x < b.x+b.w-1 && a.x+a.w > b.x+1 && a.y < b.y+b.h-1 && a.y+a.h > b.y+1) overlaps++;
  }
  check(MAXT + ' 个时间步节点互不重叠', overlaps===0, 'overlaps='+overlaps);
  check('第 ' + stepTarget + ' 步节点自动滚入可见区域', longTest.vis.left && longTest.vis.right && longTest.vis.scrollLeft>0, JSON.stringify(longTest.vis));
  await browser.send('Target.activateTarget', { targetId: page.targetId });
  await page.send('Page.bringToFront');
  await sleep(200);
  const resetPhase = await page.ev(`(async()=>{ const p=${P}; document.querySelector('button[aria-label="重置"]').click(); await Vue.nextTick();
    for (let i=0;i<100;i++) { if (document.querySelector('.timeline').scrollLeft<=1) break; await new Promise(r=>setTimeout(r,100)); }
    return {maxStep:p.maxStep, view:p.view, scrollLeft:document.querySelector('.timeline').scrollLeft, visibility:document.visibilityState}; })()`);
  console.log('reset phase:', JSON.stringify(resetPhase));
  check('重置后时间轴滚动回最左（t=0）', resetPhase.maxStep===0 && resetPhase.scrollLeft<=1, JSON.stringify(resetPhase));

  console.log('\n=== 9. model.json 读取失败时的提示（不白屏） ===');
  await page.send('Network.setBlockedURLs', { urls: ['*model.json*'] });
  await page.send('Page.reload', { ignoreCache: true });
  await page.waitFor(READY_EXPR, 20000).catch(()=>{});
  await sleep(500);
  const failState = await page.ev(`(()=>{const p=${P}; const st=document.querySelector('.model-status'); return {ready:p.modelReady, error:p.modelError, loading:p.modelLoading, statusText:st?st.innerText:'', hasErrClass:!!document.querySelector('.model-status.err'), bodyLen:document.body.innerText.length, hasHeader:document.querySelector('h1')?.innerText||''};})()`);
  console.log(JSON.stringify(failState));
  check('读取 model.json 失败时显示错误提示', failState.ready===false && failState.hasErrClass===true && failState.statusText.includes('模型加载失败'), failState.statusText.slice(0,150));
  check('失败时页面不是白屏（标题仍在）', failState.hasHeader.includes('RNN') && failState.bodyLen>30);
  check('失败时没有 modelReady 的 UI', await page.ev(`!document.querySelector('.controls')`));
  // 解除封禁并重试
  await page.send('Network.setBlockedURLs', { urls: [] });
  await page.ev(`document.querySelector('.model-status .retry-btn').click()`);
  await page.waitFor(`${P}.modelReady === true`, 15000);
  const recovered = await page.ev(`(()=>({ready:${P}.modelReady, tokens:${P}.tokens, total:${P}.total, x:${P}.x}))()`);
  check('点击“重试”后恢复加载并正常渲染', recovered.ready===true && recovered.total===6);

  console.log('\n=== 10. 控制台错误 / 警告 ===');
  const errs = consoleRecords.filter(r => r.type === 'error' || r.type === 'warning' || r.type === 'assert' ||
    (r.kind === 'log' && (r.type === 'error' || r.type === 'warning')) ||
    (r.kind === 'exception' && r.text && !/Failed to load resource/.test(r.text)));
  console.log('console records total:', consoleRecords.length, 'errors/warnings:', JSON.stringify(errs.slice(0,20)));
  const pageErrors = await page.ev('window.__pageErrors || []');
  console.log('window errors:', pageErrors);
  check('正常操作全程控制台无 error/warning', errs.length===0, JSON.stringify(errs.slice(0,5)));
  check('全程无未捕获异常', pageErrors.length===0, JSON.stringify(pageErrors).slice(0,300));

  await page.close();
  srv.close();
  console.log(`\nSUMMARY: ${results.filter(r=>r.pass).length}/${results.length} checks passed; failures=${failures}`);
  process.exit(failures ? 1 : 0);
}

main().catch((e) => { console.error('E2E FATAL', e); process.exit(2); });
