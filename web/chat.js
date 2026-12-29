(function (root) {
  'use strict';

  const SAFE_URL = '(?:https?:\\/\\/|\\/api\\/download\\/)[^\\s)]+';
  const IMG_RE = new RegExp('!\\[([^\\]]*)\\]\\((' + SAFE_URL + ')\\)', 'g');
  const LINK_RE = new RegExp('\\[([^\\]]+)\\]\\((' + SAFE_URL + ')\\)', 'g');
  const EXT = {
    python: 'py', py: 'py', cpp: 'cpp', 'c++': 'cpp', cxx: 'cpp', cc: 'cpp', c: 'c', h: 'h', hpp: 'hpp',
    javascript: 'js', js: 'js', typescript: 'ts', ts: 'ts', json: 'json', bash: 'sh', sh: 'sh', shell: 'sh',
    markdown: 'md', md: 'md', html: 'html', css: 'css', sql: 'sql', rust: 'rs', rs: 'rs', go: 'go',
    yaml: 'yaml', yml: 'yaml', text: 'txt', txt: 'txt', csv: 'csv',
  };

  function escHtml(s) {
    return String(s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function renderInline(line) {
    const codes = [];
    let s = String(line).replace(/`([^`]+)`/g, (_, c) => {
      codes.push('<code>' + escHtml(c) + '</code>');
      return '\u0000C' + (codes.length - 1) + '\u0000';
    });
    s = escHtml(s);
    s = s.replace(IMG_RE, '<a href="$2" target="_blank" rel="noopener noreferrer"><img class="art-img" src="$2" alt="$1" loading="lazy" decoding="async"></a>');
    s = s.replace(LINK_RE, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
    s = s.replace(/\*\*([^*\n]+?)\*\*/g, '<strong>$1</strong>');
    s = s.replace(/(^|[^*\w])\*(?=\S)([^*\n]*?\S)\*(?!\w)/g, '$1<em>$2</em>');
    s = s.replace(/\u0000C(\d+)\u0000/g, (_, i) => codes[Number(i)]);
    return s;
  }

  function renderMarkdownText(md) {
    const lines = String(md).split('\n');
    let html = '';
    let list = '';
    let table = false;
    let quote = false;
    const closeList = () => { if (list) { html += '</' + list + '>'; list = ''; } };
    const closeTable = () => { if (table) { html += '</tbody></table></div>'; table = false; } };
    const closeQuote = () => { if (quote) { html += '</blockquote>'; quote = false; } };
    const openList = (kind) => { closeQuote(); if (list !== kind) { closeList(); html += '<' + kind + '>'; list = kind; } };
    for (const raw of lines) {
      const t = raw.trim();
      if (!t) { closeList(); closeTable(); closeQuote(); continue; }
      if (t.length > 2 && t.startsWith('|') && t.endsWith('|')) {
        closeList(); closeQuote();
        const cells = t.slice(1, -1).split('|').map(c => c.trim());
        if (cells.every(c => /^:?-{2,}:?$/.test(c))) continue;
        if (!table) {
          table = true;
          html += '<div class="table-wrap"><table><thead><tr>' + cells.map(c => '<th>' + renderInline(c) + '</th>').join('') + '</tr></thead><tbody>';
        } else {
          html += '<tr>' + cells.map(c => '<td>' + renderInline(c) + '</td>').join('') + '</tr>';
        }
        continue;
      }
      closeTable();
      const bq = raw.match(/^\s*>\s?(.*)$/);
      if (bq) {
        closeList();
        if (!quote) { quote = true; html += '<blockquote>'; }
        html += '<p>' + renderInline(bq[1]) + '</p>';
        continue;
      }
      closeQuote();
      if (/^(-{3,}|\*{3,}|_{3,})$/.test(t)) { closeList(); html += '<hr>'; continue; }
      const h = t.match(/^(#{1,4})\s+(.*)$/);
      if (h) {
        closeList();
        const n = h[1].length;
        html += '<h' + n + '>' + renderInline(h[2]) + '</h' + n + '>';
        continue;
      }
      const ul = raw.match(/^\s*[-*•]\s+(.*)$/);
      if (ul) { openList('ul'); html += '<li>' + renderInline(ul[1]) + '</li>'; continue; }
      const ol = raw.match(/^\s*\d+[.)]\s+(.*)$/);
      if (ol) { openList('ol'); html += '<li>' + renderInline(ol[1]) + '</li>'; continue; }
      closeList();
      html += '<p>' + renderInline(raw) + '</p>';
    }
    closeList();
    closeTable();
    closeQuote();
    return html;
  }

  const KW_SETS = {
    py: new Set(['def','class','return','import','from','as','if','elif','else','for','while','in','not','and','or','is','None','True','False','try','except','finally','with','yield','lambda','async','await','pass','break','continue','raise','assert','global','nonlocal','del','match','case']),
    cpp: new Set(['int','long','float','double','void','bool','char','auto','const','constexpr','static','inline','struct','class','template','typename','namespace','using','return','if','else','for','while','do','switch','case','break','continue','new','delete','nullptr','true','false','public','private','protected','virtual','override','noexcept','sizeof','try','catch','throw','include']),
    js: new Set(['function','const','let','var','return','if','else','for','while','do','switch','case','break','continue','class','extends','new','this','super','import','export','default','from','async','await','try','catch','finally','throw','typeof','instanceof','null','undefined','true','false','of','in']),
    sh: new Set(['if','then','else','elif','fi','for','in','do','done','while','case','esac','function','export','local','return','exit','set','echo']),
    sql: new Set(['SELECT','FROM','WHERE','INSERT','INTO','VALUES','UPDATE','SET','DELETE','CREATE','TABLE','INDEX','JOIN','LEFT','RIGHT','INNER','ON','GROUP','BY','ORDER','LIMIT','AS','AND','OR','NOT','NULL','PRIMARY','KEY']),
  };

  function _langGroup(lang) {
    const l = String(lang || '').toLowerCase();
    if (l === 'python' || l === 'py') return 'py';
    if (l === 'cpp' || l === 'c++' || l === 'c' || l === 'cc' || l === 'cxx' || l === 'h' || l === 'hpp') return 'cpp';
    if (l === 'js' || l === 'javascript' || l === 'ts' || l === 'typescript') return 'js';
    if (l === 'sh' || l === 'bash' || l === 'shell') return 'sh';
    if (l === 'sql') return 'sql';
    if (l === 'json') return 'json';
    return '';
  }

  function highlightCode(code, lang) {
    const grp = _langGroup(lang);
    const src = String(code || '');
    if (!grp || src.length > 40000) return escHtml(src);
    const kws = KW_SETS[grp];
    const tokRe = (grp === 'py' || grp === 'sh')
      ? /(#[^\n]*|"""[\s\S]*?"""|'''[\s\S]*?'''|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b|\b[A-Za-z_]\w*\b)/g
      : /(\/\/[^\n]*|\/\*[\s\S]*?\*\/|--[^\n]*|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`|\b0x[0-9a-fA-F]+\b|\b\d+(?:\.\d+)?(?:e[+-]?\d+)?\b|\b[A-Za-z_]\w*\b)/g;
    let out = '';
    let last = 0;
    for (const m of src.matchAll(tokRe)) {
      const idx = m.index;
      if (idx > last) out += escHtml(src.slice(last, idx));
      const t = m[0];
      const c0 = t[0];
      let cls = '';
      if ((grp === 'py' || grp === 'sh') && c0 === '#') cls = 'tok-com';
      else if (t.startsWith('//') || t.startsWith('/*') || (grp === 'sql' && t.startsWith('--'))) cls = 'tok-com';
      else if (c0 === '"' || c0 === "'" || c0 === '`') cls = 'tok-str';
      else if (c0 >= '0' && c0 <= '9') cls = 'tok-num';
      else if (kws && (kws.has(t) || (grp === 'sql' && kws.has(t.toUpperCase())))) cls = 'tok-kw';
      else if (grp === 'json' && (t === 'true' || t === 'false' || t === 'null')) cls = 'tok-kw';
      else if (src[idx + t.length] === '(') cls = 'tok-fn';
      out += cls ? '<span class="' + cls + '">' + escHtml(t) + '</span>' : escHtml(t);
      last = idx + t.length;
    }
    if (last < src.length) out += escHtml(src.slice(last));
    return out;
  }

  function splitFences(text) {
    const parts = String(text).split('```');
    const out = [];
    parts.forEach((p, i) => {
      if (i % 2 === 0) {
        if (p) out.push({kind: 'text', text: p});
        return;
      }
      const m = p.match(/^([\w+#.-]*)[ \t]*\n([\s\S]*)$/);
      const lang = m ? m[1] : '';
      const body = (m ? m[2] : p).replace(/\n$/, '');
      out.push({kind: 'code', lang, text: body, open: i === parts.length - 1});
    });
    return out;
  }

  function formatSpikes(v) {
    const n = Number(v);
    if (!Number.isFinite(n) || n <= 0) return '0';
    if (n >= 1e15) return (n / 1e15).toFixed(2) + 'Qd';
    if (n >= 1e12) return (n / 1e12).toFixed(2) + 'T';
    if (n >= 1e9) return (n / 1e9).toFixed(2) + 'B';
    if (n >= 1e6) return (n / 1e6).toFixed(2) + 'M';
    return String(Math.round(n));
  }

  function formatCount(v) {
    if (v === undefined || v === null || v === '') return '—';
    const n = Number(v);
    if (!Number.isFinite(n)) return '—';
    if (Math.abs(n) >= 1e9) return (n / 1e9).toFixed(2) + 'B';
    if (Math.abs(n) >= 1e6) return (n / 1e6).toFixed(2) + 'M';
    if (Math.abs(n) >= 1e3) return (n / 1e3).toFixed(1) + 'K';
    return String(Math.round(n));
  }

  function fileExt(lang) {
    return EXT[String(lang || '').toLowerCase()] || 'txt';
  }

  function speakable(text) {
    return String(text)
      .replace(/```[\s\S]*?(```|$)/g, ' ')
      .replace(/!\[[^\]]*\]\([^)]*\)/g, ' ')
      .replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
      .replace(/[#*_`>|~]/g, '')
      .replace(/\s+/g, ' ')
      .trim()
      .slice(0, 420);
  }

  function parseSse(buf) {
    const chunks = String(buf).split('\n\n');
    const rest = chunks.pop() || '';
    const events = [];
    for (const ev of chunks) {
      const line = ev.split('\n').find(l => l.startsWith('data: '));
      if (!line) continue;
      try { events.push(JSON.parse(line.slice(6))); } catch (e) { continue; }
    }
    return {events, rest};
  }

  const api = {escHtml, renderInline, renderMarkdownText, highlightCode, splitFences, formatSpikes, formatCount, fileExt, speakable, parseSse};

  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  if (typeof document === 'undefined') return;
  root.BioUI = api;

  const $ = (id) => document.getElementById(id);
  const app = $('app');
  const scrollEl = $('scroll');
  const log = $('log');
  const input = $('in');
  const composer = $('composer');
  const sendBtn = $('send');
  const statusEl = $('status');
  const statusText = $('status-text');
  const subLine = $('sub-line');
  const banner = $('banner');
  const jumpBtn = $('jump');
  const panel = $('panel');
  const scrim = $('scrim');
  const narrow = window.matchMedia('(max-width: 1100px)');
  const store = {
    get(k, d) { try { const v = localStorage.getItem('bio.' + k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem('bio.' + k, JSON.stringify(v)); } catch (e) {} },
  };
  const botName = (document.querySelector('.who-name')?.textContent || 'Bio').trim();
  const emptyTpl = $('empty').cloneNode(true);

  const state = {
    busy: false,
    abort: null,
    mode: 'auto',
    speak: store.get('speak', true),
    stick: true,
    lastSent: '',
    lastWorld: null,
    voices: [],
    statusFails: 0,
  };

  function setStatus(kind, text) {
    statusEl.dataset.state = kind;
    statusText.textContent = text;
  }

  function toast(text, isErr) {
    const t = document.createElement('div');
    t.className = 'toast' + (isErr ? ' err' : '');
    t.textContent = text;
    $('toasts').appendChild(t);
    setTimeout(() => { t.classList.add('out'); setTimeout(() => t.remove(), 220); }, 2600);
  }

  function showBanner(html) {
    if (!html) { banner.hidden = true; banner.innerHTML = ''; return; }
    banner.innerHTML = html;
    banner.hidden = false;
  }

  function nearBottom() {
    return scrollEl.scrollHeight - scrollEl.scrollTop - scrollEl.clientHeight < 140;
  }

  function follow(force) {
    if (force) state.stick = true;
    if (state.stick) {
      scrollEl.scrollTop = scrollEl.scrollHeight;
      jumpBtn.hidden = true;
    } else {
      jumpBtn.hidden = false;
    }
  }

  scrollEl.addEventListener('scroll', () => {
    state.stick = nearBottom();
    if (state.stick) jumpBtn.hidden = true;
  }, {passive: true});
  jumpBtn.addEventListener('click', () => {
    state.stick = true;
    scrollEl.scrollTo({top: scrollEl.scrollHeight, behavior: 'smooth'});
    jumpBtn.hidden = true;
  });

  function removeEmpty() {
    const e = $('empty');
    if (e) e.remove();
  }

  function icon(name) {
    const ns = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(ns, 'svg');
    const use = document.createElementNS(ns, 'use');
    use.setAttribute('href', '#i-' + name);
    svg.appendChild(use);
    svg.setAttribute('aria-hidden', 'true');
    return svg;
  }

  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function copyText(text, btn) {
    const done = () => {
      if (!btn) { toast('Copied'); return; }
      const label = btn.querySelector('span');
      if (label) { const old = label.textContent; label.textContent = 'Copied'; setTimeout(() => { label.textContent = old; }, 1400); }
      else toast('Copied');
    };
    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(done, () => toast('Copy failed', true));
      return;
    }
    const ta = el('textarea');
    ta.value = text;
    ta.style.cssText = 'position:fixed;opacity:0';
    document.body.appendChild(ta);
    ta.select();
    try { document.execCommand('copy'); done(); } catch (e) { toast('Copy failed', true); }
    ta.remove();
  }

  function download(name, text) {
    const url = URL.createObjectURL(new Blob([text], {type: 'text/plain;charset=utf-8'}));
    const a = el('a');
    a.href = url;
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function codeCard(part) {
    const card = el('div', 'code');
    const head = el('div', 'code-head');
    head.appendChild(el('span', '', part.lang || 'code'));
    const actions = el('div', 'code-actions');
    const copy = el('button', 'code-btn');
    copy.type = 'button';
    copy.append(icon('copy'), el('span', '', 'Copy'));
    copy.addEventListener('click', () => copyText(part.text, copy));
    const dl = el('button', 'code-btn');
    dl.type = 'button';
    dl.append(icon('down'), el('span', '', 'Save'));
    dl.addEventListener('click', () => download(botName.toLowerCase().replace(/\W+/g, '_') + '_code.' + fileExt(part.lang), part.text));
    actions.append(copy, dl);
    head.appendChild(actions);
    const pre = el('pre');
    const code = el('code');
    code.innerHTML = highlightCode(part.text, part.lang);
    pre.appendChild(code);
    card.append(head, pre);
    return card;
  }

  function renderMath(node) {
    if (!window.renderMathInElement) return;
    try {
      window.renderMathInElement(node, {
        delimiters: [
          {left: '$$', right: '$$', display: true},
          {left: '\\[', right: '\\]', display: true},
          {left: '\\(', right: '\\)', display: false},
          {left: '$', right: '$', display: false},
        ],
        ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'],
        throwOnError: false,
      });
    } catch (e) {}
  }

  function buildBody(text, think, opts) {
    const o = opts || {};
    const wrap = el('div', 'md');
    if (think) {
      const det = el('details', 'think');
      if (o.thinkOpen) det.open = true;
      det.addEventListener('toggle', () => { if (o.onThinkToggle) o.onThinkToggle(det.open); });
      det.appendChild(el('summary', '', 'Reasoning trace'));
      det.appendChild(el('div', 'think-body', think));
      wrap.appendChild(det);
    }
    const parts = splitFences(text);
    parts.forEach((p, i) => {
      if (p.kind === 'code') {
        wrap.appendChild(codeCard(p));
      } else if (p.text.trim()) {
        const seg = el('div');
        seg.innerHTML = renderMarkdownText(p.text);
        if (o.final) renderMath(seg);
        wrap.appendChild(seg);
      }
    });
    if (o.streaming) {
      let t = wrap.lastElementChild || wrap;
      if (t.classList.contains('code')) t = t.querySelector('pre code');
      else while (t.lastElementChild && !t.matches('.table-wrap, details, a, img')) t = t.lastElementChild;
      if (t.matches('.table-wrap, details, a, img')) t = wrap;
      t.classList.add('caret');
    }
    for (const img of wrap.querySelectorAll('img.art-img')) {
      img.addEventListener('load', () => follow(false), {once: true});
    }
    return wrap;
  }

  function botTurn() {
    removeEmpty();
    const row = el('article', 'turn bot');
    const head = el('div', 'bot-head');
    const mark = el('span', 'mark');
    mark.appendChild(icon('mark'));
    head.append(mark, el('span', '', botName));
    const body = el('div', 'bot-body');
    row.append(head, body);
    log.appendChild(row);
    return {row, body};
  }

  function userTurn(text, file, name) {
    removeEmpty();
    const row = el('article', 'turn me');
    const bubble = el('div', 'bubble');
    if (text) bubble.appendChild(document.createTextNode(text));
    if (file) {
      const chip = el('div', 'attach-chip');
      chip.append(icon('file'), el('span', '', (name || file.name) + ' · ' + (file.size / 1024).toFixed(1) + ' KB'));
      bubble.appendChild(chip);
      if (file.type && file.type.startsWith('image/')) {
        const img = el('img');
        const url = URL.createObjectURL(file);
        img.alt = name || file.name;
        img.src = url;
        img.addEventListener('load', () => { URL.revokeObjectURL(url); follow(false); }, {once: true});
        bubble.appendChild(img);
      }
    }
    row.appendChild(bubble);
    log.appendChild(row);
    follow(true);
    return row;
  }

  function addFoot(turn, chips, text) {
    const foot = el('div', 'bot-foot');
    for (const c of chips) foot.appendChild(el('span', 'chip' + (c.accent ? ' accent' : ''), c.text));
    const actions = el('div', 'foot-actions');
    const copy = el('button', 'icon-btn');
    copy.type = 'button';
    copy.setAttribute('aria-label', 'Copy reply');
    copy.title = 'Copy reply';
    copy.appendChild(icon('copy'));
    copy.addEventListener('click', () => copyText(text));
    const say = el('button', 'icon-btn');
    say.type = 'button';
    say.setAttribute('aria-label', 'Read aloud');
    say.title = 'Read aloud';
    say.appendChild(icon('voice'));
    say.addEventListener('click', () => speak(text, true));
    actions.append(copy, say);
    foot.appendChild(actions);
    turn.row.appendChild(foot);
  }

  function showError(turn, message, retryText) {
    turn.body.innerHTML = '';
    const box = el('div', 'error-box');
    box.appendChild(el('span', '', message));
    if (retryText) {
      const b = el('button', '', 'Retry');
      b.type = 'button';
      b.addEventListener('click', () => { turn.row.remove(); send(retryText, {noEcho: true}); });
      box.appendChild(b);
    }
    turn.body.appendChild(box);
    follow(false);
  }

  function thinkingNode(text) {
    const t = el('div', 'thinking');
    const p = el('span', 'pulse');
    for (let i = 0; i < 4; i++) p.appendChild(el('i'));
    const phase = el('span', 'phase', text);
    t.append(p, phase);
    return {node: t, phase};
  }

  function metaChips(meta) {
    const chips = [{text: meta.intent || 'chat', accent: true}];
    const conf = Number(meta.confidence);
    if (Number.isFinite(conf)) chips.push({text: 'conf ' + conf.toFixed(2)});
    const cx = meta.cortex;
    if (cx) {
      const cyc = Number(cx.deliberation_cycles) > 1 ? cx.deliberation_cycles + '× · ' : '';
      chips.push({text: cyc + formatSpikes(cx.spikes) + ' spikes'});
      if (cx.cycle_ms !== undefined) chips.push({text: Number(cx.cycle_ms).toFixed(0) + ' ms'});
    }
    if (meta.feeling) chips.push({text: meta.feeling});
    return chips;
  }

  function httpError(status, j) {
    if (status === 401) return 'Access key missing or wrong. Open the link that includes ?key=…';
    if (status === 413) return 'That is too large for the server (96 MB limit).';
    if (status === 504) return 'The brain took too long to answer.';
    return (j && j.error) ? j.error : 'Request failed (HTTP ' + status + ').';
  }

  function setBusy(on) {
    state.busy = on;
    composer.classList.toggle('busy', on);
    sendBtn.setAttribute('aria-label', on ? 'Stop' : 'Send');
    sendBtn.title = on ? 'Stop (Esc)' : 'Send';
    log.setAttribute('aria-busy', on ? 'true' : 'false');
    setStatus(on ? 'busy' : 'online', on ? 'Thinking' : 'Online');
    updateSend();
  }

  function updateSend() {
    sendBtn.disabled = !state.busy && !input.value.trim();
  }

  async function send(raw, opts) {
    const text = String(raw || '').trim();
    if (!text || state.busy) return;
    const o = opts || {};
    if (!o.noEcho) userTurn(text);
    input.value = '';
    autoResize();
    state.lastSent = text;
    setBusy(true);
    state.abort = new AbortController();
    const turn = botTurn();
    const thinking = thinkingNode('Deliberating…');
    turn.body.appendChild(thinking.node);
    follow(true);

    let full = '';
    let think = '';
    let thinkOpen = false;
    let meta = null;
    let failed = null;
    let pending = 0;
    let lastPaint = 0;
    const paint = (final) => {
      turn.body.innerHTML = '';
      turn.body.appendChild(buildBody(full, think, {streaming: !final, final, thinkOpen, onThinkToggle: v => { thinkOpen = v; }}));
      follow(false);
    };
    const schedule = () => {
      if (pending) return;
      const wait = Math.max(0, 50 - (performance.now() - lastPaint));
      pending = setTimeout(() => { pending = 0; lastPaint = performance.now(); paint(false); }, wait);
    };

    try {
      const r = await fetch('/talk_stream', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
          text,
          mode: state.mode,
          min_spikes: Number($('min-spikes').value || 0),
          art_res: $('art-res').value || '4k',
          art_aspect: ($('art-aspect') && $('art-aspect').value) || '1:1',
          neg_prompt: ($('neg-prompt') && $('neg-prompt').value.trim()) || '',
        }),
        signal: state.abort.signal,
      });
      if (!r.ok || !r.body) {
        const j = await r.json().catch(() => null);
        failed = httpError(r.status, j);
        if (r.status === 401) setLocked();
      } else {
        const reader = r.body.getReader();
        const decoder = new TextDecoder();
        let buf = '';
        for (;;) {
          const {done, value} = await reader.read();
          if (done) break;
          buf += decoder.decode(value, {stream: true});
          const parsed = parseSse(buf);
          buf = parsed.rest;
          for (const msg of parsed.events) {
            if (msg.type === 'phase') thinking.phase.textContent = msg.text || 'Deliberating…';
            else if (msg.type === 'think') think = msg.text || '';
            else if (msg.type === 'error') failed = msg.error || 'The brain hit an error.';
            else if (msg.type === 'token') { full += msg.text || ''; schedule(); }
            else if (msg.type === 'done') meta = msg;
          }
        }
      }
    } catch (e) {
      if (e.name === 'AbortError') failed = full ? null : 'Stopped.';
      else failed = 'Connection lost. Check that the server is still running.';
    }
    if (pending) { clearTimeout(pending); pending = 0; }

    if (full) {
      paint(true);
      if (meta) addFoot(turn, metaChips(meta), full);
      else addFoot(turn, [{text: failed ? 'partial' : 'stopped', accent: true}], full);
      if (failed) toast(failed, true);
      if (meta) speak(String(meta.intent || '').startsWith('tool:') ? full.split('\n')[0] : full);
    } else if (failed) {
      showError(turn, failed, text);
    } else {
      showError(turn, 'No reply came back.', text);
    }
    state.abort = null;
    setBusy(false);
    if (!narrow.matches) input.focus();
  }

  function autoResize() {
    input.style.height = 'auto';
    input.style.height = Math.min(240, input.scrollHeight) + 'px';
    updateSend();
  }

  input.addEventListener('input', autoResize);
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      if (!state.busy) send(input.value);
    }
  });
  composer.addEventListener('submit', (e) => {
    e.preventDefault();
    if (state.busy) { if (state.abort) state.abort.abort(); return; }
    send(input.value);
  });

  log.addEventListener('click', (e) => {
    const s = e.target.closest('.starter');
    if (s) send(s.dataset.q);
  });

  for (const b of document.querySelectorAll('.seg [data-mode]')) {
    b.addEventListener('click', () => {
      state.mode = b.dataset.mode;
      for (const x of document.querySelectorAll('.seg [data-mode]')) x.setAttribute('aria-checked', String(x === b));
      input.placeholder = state.mode === 'code' ? 'Describe the program you want' : state.mode === 'math' ? 'State a problem to solve or prove' : 'Message ' + botName;
      input.focus();
    });
  }

  for (const id of ['min-spikes', 'art-res', 'art-aspect']) {
    const s = $(id);
    if (!s) continue;
    const saved = store.get(id, null);
    if (saved !== null && [...s.options].some(o => o.value === saved)) s.value = saved;
    else if (id === 'art-res') s.value = '4k';
    else if (id === 'art-aspect') s.value = '1:1';
    s.addEventListener('change', () => store.set(id, s.value));
  }
  const negIn = $('neg-prompt');
  if (negIn) {
    negIn.value = String(store.get('neg-prompt', '') || '');
    negIn.addEventListener('input', () => store.set('neg-prompt', negIn.value));
  }

  function loadVoices() {
    if ('speechSynthesis' in window) state.voices = speechSynthesis.getVoices();
  }
  if ('speechSynthesis' in window) {
    loadVoices();
    speechSynthesis.addEventListener?.('voiceschanged', loadVoices);
  }

  function speak(text, force) {
    if ((!state.speak && !force) || !('speechSynthesis' in window)) return;
    const clean = speakable(text);
    if (!clean) return;
    try {
      speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(clean);
      u.lang = 'en-US';
      const v = state.voices.find(x => /en[-_]US/i.test(x.lang) && /natural|neural|google/i.test(x.name)) || state.voices.find(x => /^en/i.test(x.lang));
      if (v) u.voice = v;
      speechSynthesis.speak(u);
    } catch (e) {}
  }

  const voiceBtn = $('btn-voice');
  function paintVoice() {
    voiceBtn.setAttribute('aria-pressed', String(state.speak));
    voiceBtn.querySelector('use').setAttribute('href', state.speak ? '#i-voice' : '#i-voice-off');
    voiceBtn.title = state.speak ? 'Reading replies aloud' : 'Replies are silent';
  }
  voiceBtn.addEventListener('click', () => {
    state.speak = !state.speak;
    store.set('speak', state.speak);
    if (!state.speak && 'speechSynthesis' in window) speechSynthesis.cancel();
    paintVoice();
    toast(state.speak ? 'Replies will be read aloud' : 'Replies are silent');
  });
  paintVoice();

  function setPanel(open, save) {
    app.classList.toggle('panel-closed', !open);
    $('btn-panel').setAttribute('aria-expanded', String(open));
    scrim.hidden = !(open && narrow.matches);
    panel.inert = !open;
    if (save) store.set(narrow.matches ? 'panelNarrow' : 'panel', open);
  }
  const initialPanel = () => narrow.matches ? false : store.get('panel', true);
  setPanel(initialPanel(), false);
  narrow.addEventListener?.('change', () => setPanel(initialPanel(), false));
  $('btn-panel').addEventListener('click', () => setPanel(app.classList.contains('panel-closed'), true));
  $('panel-close').addEventListener('click', () => setPanel(false, true));
  scrim.addEventListener('click', () => setPanel(false, true));

  const popovers = [
    {btn: $('btn-menu'), pop: $('menu')},
    {btn: $('btn-tune'), pop: $('tune')},
  ];
  function closePopovers(except) {
    for (const p of popovers) {
      if (p === except) continue;
      p.pop.hidden = true;
      p.btn.setAttribute('aria-expanded', 'false');
    }
  }
  for (const p of popovers) {
    p.btn.addEventListener('click', (e) => {
      e.stopPropagation();
      const open = p.pop.hidden;
      closePopovers(p);
      p.pop.hidden = !open;
      p.btn.setAttribute('aria-expanded', String(open));
      if (open) p.pop.querySelector('button, select')?.focus();
    });
    p.pop.addEventListener('click', (e) => e.stopPropagation());
  }
  document.addEventListener('click', () => closePopovers());
  $('menu').addEventListener('keydown', (e) => {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    e.preventDefault();
    const items = [...$('menu').querySelectorAll('[role="menuitem"]')];
    const i = items.indexOf(document.activeElement);
    items[(i + (e.key === 'ArrowDown' ? 1 : items.length - 1)) % items.length].focus();
  });

  $('menu').addEventListener('click', async (e) => {
    const b = e.target.closest('[data-act]');
    if (!b) return;
    closePopovers();
    if (b.dataset.act === 'export') {
      window.open('/api/export', '_blank', 'noopener');
    } else if (b.dataset.act === 'clear') {
      if (state.busy && state.abort) state.abort.abort();
      log.innerHTML = '';
      log.appendChild(emptyTpl.cloneNode(true));
      follow(true);
      toast('View cleared. The server keeps its memory.');
    } else if (b.dataset.act === 'clear-all') {
      if (state.busy && state.abort) state.abort.abort();
      log.innerHTML = '';
      log.appendChild(emptyTpl.cloneNode(true));
      follow(true);
      try {
        const r = await fetch('/api/convo/clear', {method: 'POST'});
        if (r.ok) { toast('Working memory reset'); refresh(); }
        else toast('Could not reset working memory', true);
      } catch (err) { toast('Could not reach the server', true); }
    } else if (b.dataset.act === 'checkpoint') {
      toast('Saving checkpoint…');
      try {
        const r = await fetch('/checkpoint', {method: 'POST'});
        const j = await r.json().catch(() => ({}));
        if (r.ok && j.ok) toast('Checkpoint saved to ' + j.ckpt_dir);
        else toast(httpError(r.status, j.error ? j : {error: 'Nothing was saved. The cortices may still be loading.'}), true);
      } catch (err) {
        toast('Could not reach the server', true);
      }
    }
  });

  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      if (state.busy && state.abort) { state.abort.abort(); return; }
      closePopovers();
      if (narrow.matches && !app.classList.contains('panel-closed')) setPanel(false, true);
      return;
    }
    const typing = e.target.closest?.('input, textarea, select, [contenteditable]');
    if (e.key === '/' && !typing && !e.ctrlKey && !e.metaKey) {
      e.preventDefault();
      input.focus();
    }
  });

  async function uploadFile(file) {
    if (!file) return;
    if (state.busy) { toast('Wait for the current reply to finish', true); return; }
    const name = file.name || ('pasted_' + Date.now() + '.png');
    const q = input.value.trim();
    input.value = '';
    autoResize();
    userTurn(q, file, name);
    setBusy(true);
    const turn = botTurn();
    const thinking = thinkingNode('Reading ' + name + '…');
    turn.body.appendChild(thinking.node);
    follow(true);
    const fd = new FormData();
    fd.append('file', file, name);
    fd.append('question', q);
    try {
      const r = await fetch('/api/upload', {method: 'POST', body: fd});
      const j = await r.json().catch(() => null);
      if (!r.ok || !j || j.error) {
        if (r.status === 401) setLocked();
        showError(turn, httpError(r.status, j), null);
      } else {
        turn.body.innerHTML = '';
        turn.body.appendChild(buildBody(j.reply || '', '', {final: true}));
        addFoot(turn, [{text: 'upload · ' + (j.kind || 'file'), accent: true}], j.reply || '');
        follow(false);
      }
    } catch (e) {
      showError(turn, 'Upload failed. Check the connection and try again.', null);
    }
    setBusy(false);
  }

  const fileIn = $('file-in');
  $('attach').addEventListener('click', () => fileIn.click());
  fileIn.addEventListener('change', () => {
    const f = fileIn.files && fileIn.files[0];
    fileIn.value = '';
    if (f) uploadFile(f);
  });

  const drop = $('drop');
  let dragDepth = 0;
  const hasFiles = (e) => e.dataTransfer && [...(e.dataTransfer.types || [])].includes('Files');
  window.addEventListener('dragenter', (e) => { if (!hasFiles(e)) return; e.preventDefault(); dragDepth++; drop.hidden = false; });
  window.addEventListener('dragover', (e) => { if (hasFiles(e)) e.preventDefault(); });
  window.addEventListener('dragleave', (e) => { if (!hasFiles(e)) return; dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) drop.hidden = true; });
  window.addEventListener('drop', (e) => {
    if (!hasFiles(e)) return;
    e.preventDefault();
    dragDepth = 0;
    drop.hidden = true;
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) uploadFile(f);
  });

  window.addEventListener('paste', (e) => {
    const dt = e.clipboardData;
    if (!dt) return;
    if ((dt.getData('text/plain') || '').trim()) return;
    const files = [...(dt.files || [])];
    if (!files.length && dt.items) {
      for (const it of dt.items) if (it.kind === 'file') { const f = it.getAsFile(); if (f) files.push(f); }
    }
    if (!files.length) return;
    e.preventDefault();
    uploadFile(files[0]);
    if (files.length > 1) toast('Uploaded the first file only', true);
  });

  const mic = $('mic');
  const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SR) {
    mic.hidden = false;
    const rec = new SR();
    rec.lang = 'en-US';
    rec.interimResults = false;
    rec.maxAlternatives = 1;
    let on = false;
    const stop = () => { on = false; mic.classList.remove('listening'); mic.setAttribute('aria-pressed', 'false'); };
    mic.addEventListener('click', () => {
      if (on) { rec.stop(); return; }
      try { rec.start(); on = true; mic.classList.add('listening'); mic.setAttribute('aria-pressed', 'true'); } catch (e) { stop(); }
    });
    rec.onresult = (ev) => {
      const t = ev.results[0][0].transcript;
      stop();
      input.value = (input.value ? input.value + ' ' : '') + t;
      autoResize();
      send(input.value);
    };
    rec.onend = stop;
    rec.onerror = (ev) => { stop(); if (ev.error === 'not-allowed') toast('Microphone permission was denied', true); };
  }

  const REGION_LABEL = {thalamus: 'Thalamus', pfc_cortex: 'Prefrontal', cerebellum: 'Cerebellum', basal_ganglia_go: 'Basal ganglia', hippocampus_ca3: 'Hippocampus'};

  function drawRegions(regions) {
    const ul = $('regions');
    const keys = Object.keys(regions || {});
    if (!keys.length) return;
    if (ul.dataset.keys !== keys.join()) {
      ul.innerHTML = '';
      for (const k of keys) {
        const li = el('li');
        li.dataset.k = k;
        const bar = el('span', 'bar');
        bar.appendChild(el('i'));
        li.append(el('span', '', REGION_LABEL[k] || k.replace(/_/g, ' ')), bar, el('b', '', '—'));
        ul.appendChild(li);
      }
      ul.dataset.keys = keys.join();
    }
    for (const li of ul.children) {
      const v = Math.max(0, Math.min(1, Number(regions[li.dataset.k]) || 0));
      li.querySelector('.bar i').style.transform = 'scaleX(' + v.toFixed(3) + ')';
      li.querySelector('b').textContent = v.toFixed(2);
    }
  }

  function drawSpark(hist, chem, stats) {
    const svg = $('spark');
    const W = 280, H = 84;
    const series = [
      {k: 'DA', stroke: '#d9a35b', w: 1.8},
      {k: '5HT', stroke: '#d8d4c8', w: 1.4},
      {k: 'ACh', stroke: '#8b887f', w: 1.4, dash: '4 3'},
      {k: 'ATP', stroke: 'rgba(217,163,91,0.55)', w: 1.6, dash: '1.5 3'},
    ];
    let html = '';
    for (let i = 1; i < 4; i++) html += '<line x1="0" x2="' + W + '" y1="' + (H * i / 4) + '" y2="' + (H * i / 4) + '" stroke="rgba(232,226,214,0.05)"/>';
    if (hist && hist.length > 1) {
      for (const s of series) {
        const pts = hist.map((h, i) => {
          const x = (i / (hist.length - 1)) * (W - 4) + 2;
          const v = Math.max(0, Math.min(1, Number(h[s.k] ?? 0)));
          return x.toFixed(1) + ',' + (H - 4 - v * (H - 8)).toFixed(1);
        }).join(' ');
        html += '<polyline fill="none" stroke="' + s.stroke + '" stroke-width="' + s.w + '" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"' + (s.dash ? ' stroke-dasharray="' + s.dash + '"' : '') + ' points="' + pts + '"/>';
      }
    }
    svg.innerHTML = html;
    const now = {DA: chem && chem.DA, '5HT': chem && chem['5HT'], ACh: chem && chem.ACh, ATP: stats && stats.astro_atp};
    for (const li of $('legend').children) {
      const v = Number(now[li.dataset.k]);
      li.querySelector('b').textContent = Number.isFinite(v) ? v.toFixed(2) : '—';
    }
  }

  function drawWorld(w) {
    const cv = $('world');
    if (!cv || !w) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const size = Math.round(cv.clientWidth * dpr) || 320;
    if (cv.width !== size) { cv.width = size; cv.height = size; }
    const ctx = cv.getContext('2d');
    const n = w.size || 16;
    const c = size / n;
    ctx.clearRect(0, 0, size, size);
    ctx.fillStyle = 'rgba(232,226,214,0.07)';
    for (let x = 0; x < n; x++) for (let y = 0; y < n; y++) ctx.fillRect((x + 0.5) * c - dpr, (y + 0.5) * c - dpr, 2 * dpr, 2 * dpr);
    ctx.fillStyle = '#2a2c30';
    for (const [ox, oy] of (w.obstacles || [])) {
      ctx.beginPath();
      ctx.roundRect ? ctx.roundRect(ox * c + 2 * dpr, oy * c + 2 * dpr, c - 4 * dpr, c - 4 * dpr, 3 * dpr) : ctx.rect(ox * c + 2, oy * c + 2, c - 4, c - 4);
      ctx.fill();
    }
    ctx.strokeStyle = '#93bf8d';
    ctx.lineWidth = 1.5 * dpr;
    for (const [fx, fy] of (w.food || [])) {
      ctx.beginPath();
      ctx.arc((fx + 0.5) * c, (fy + 0.5) * c, c * 0.22, 0, Math.PI * 2);
      ctx.stroke();
    }
    if (w.pos) {
      const [px, py] = w.pos;
      const cx = (px + 0.5) * c, cy = (py + 0.5) * c;
      const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, c * 1.4);
      g.addColorStop(0, 'rgba(217,163,91,0.35)');
      g.addColorStop(1, 'rgba(217,163,91,0)');
      ctx.fillStyle = g;
      ctx.fillRect(cx - c * 1.5, cy - c * 1.5, c * 3, c * 3);
      ctx.fillStyle = '#d9a35b';
      ctx.beginPath();
      ctx.arc(cx, cy, c * 0.3, 0, Math.PI * 2);
      ctx.fill();
      $('world-pos').textContent = 'pos ' + px + ',' + py;
    }
    $('world-score').textContent = 'foraged ' + (w.foraged || 0) + (w.bumps ? ' · bumps ' + w.bumps : '');
    $('world-phase').textContent = w.phase || '—';
  }

  function setText(id, v) { const n = $(id); if (n) n.textContent = v; }

  function setLocked() {
    setStatus('locked', 'Locked');
    showBanner('This server needs an access key. Open the link printed by <code>colab_serve.sh</code>, which ends in <code>?key=…</code>.');
  }

  const grpoBtn = $('btn-grpo');
  if (grpoBtn) {
    grpoBtn.addEventListener('click', async () => {
      grpoBtn.disabled = true;
      const a = 7 + Math.floor(Math.random() * 42);
      const b = 5 + Math.floor(Math.random() * 42);
      toast('Running GRPO self-play…');
      try {
        const r = await fetch('/api/grpo_step', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({prompt: 'Compute ' + a + ' + ' + b + ' =', expected: String(a + b)}),
        });
        const j = await r.json().catch(() => ({}));
        if (r.ok && j.ok) {
          toast('GRPO #' + j.grpo_steps + ' · mean reward ' + Number(j.mean_reward).toFixed(2));
          refresh();
        } else {
          toast(httpError(r.status, j), true);
        }
      } catch (e) {
        toast('Could not reach the server', true);
      }
      grpoBtn.disabled = false;
    });
  }

  function drawVault(vault) {
    const ul = $('vault-list');
    if (!ul) return;
    const docs = (vault && vault.docs) || [];
    if (!docs.length) { ul.hidden = true; ul.innerHTML = ''; return; }
    const sig = docs.map(d => d.filename + ':' + d.chunks).join('|');
    if (ul.dataset.sig === sig) return;
    ul.dataset.sig = sig;
    ul.hidden = false;
    ul.innerHTML = '';
    for (const d of docs.slice(0, 8)) {
      const li = el('li');
      li.appendChild(el('span', 'vault-name', d.filename + ' (' + d.chunks + ')'));
      const del = el('button', 'vault-del', 'remove');
      del.type = 'button';
      del.addEventListener('click', async () => {
        try {
          const r = await fetch('/api/vault/' + encodeURIComponent(d.filename), {method: 'DELETE'});
          if (r.ok) { toast('Removed ' + d.filename); ul.dataset.sig = ''; refresh(); }
          else toast('Could not remove ' + d.filename, true);
        } catch (err) { toast('Could not reach the server', true); }
      });
      li.appendChild(del);
      ul.appendChild(li);
    }
  }

  function drawVisual(vc, engineKind) {
    if (!vc) {
      setText('v-engine', 'offline');
      return;
    }
    const isV6 = vc.dit_steps !== undefined;
    setText('v-engine', engineKind && engineKind !== 'none' ? engineKind.toUpperCase() : (isV6 ? 'V6' : 'V5'));
    setText('v-phase', vc.phase || (vc.ready ? 'Ready' : 'Loading'));
    if (isV6) {
      setText('v-params', vc.params_total_m + 'M (' + vc.params_vae_m + '+' + vc.params_dit_m + ')');
      setText('v-steps', formatCount(vc.vae_steps) + ' VAE · ' + formatCount(vc.dit_steps) + ' DiT');
      setText('v-loss', Number(vc.vae_loss_ema || 0).toFixed(3) + ' · ' + Number(vc.dit_loss_ema || 0).toFixed(3));
    } else {
      const pm = vc.params_m !== undefined ? vc.params_m + 'M' : formatCount(vc.params_count);
      setText('v-params', pm);
      setText('v-steps', formatCount(vc.flow_steps) + ' base · ' + formatCount(vc.sr_steps) + ' SR');
      setText('v-loss', Number(vc.flow_loss_ema || 0).toFixed(3) + (vc.sr_loss_ema ? ' · ' + Number(vc.sr_loss_ema).toFixed(3) : ''));
    }
  }

  async function refresh() {
    if (document.hidden) return;
    try {
      const r = await fetch('/status', {cache: 'no-store'});
      if (r.status === 401) { setLocked(); return; }
      if (!r.ok) throw new Error('HTTP ' + r.status);
      const j = await r.json();
      state.statusFails = 0;
      showBanner('');
      if (!state.busy) setStatus('online', 'Online');
      const bits = [];
      if (j.age_years) bits.push('age ' + j.age_years);
      if (j.feeling) bits.push(j.feeling);
      if (j.memories && j.memories !== '0') bits.push(formatCount(j.memories) + ' memories');
      if (j.qualification) bits.push(j.qualification);
      subLine.textContent = bits.join(' · ') || 'Ready';
      const lc = j.live_cortex;
      if (lc && lc.ready) {
        const s = lc.stats || {};
        drawRegions(lc.regions);
        drawSpark(lc.history, lc.chem, s);
        state.lastWorld = lc.world;
        drawWorld(lc.world);
        setText('tick', 'tick ' + formatCount(s.ticks));
        setText('s-params', formatCount(s.trainable_params));
        setText('s-tile', formatCount(s.hot_tile_neurons) + ' neurons');
        setText('s-hop', formatCount(s.hopfield_memories));
        setText('s-cycle', s.last_cycle_ms !== undefined ? Number(s.last_cycle_ms).toFixed(0) + ' ms · ' + formatSpikes(s.last_spikes) : '—');
        setText('s-studied', formatCount(s.autonomous_studied));
      }
      drawVisual(j.visual_cortex, j.visual_engine);
      const lm = j.lang_cortex;
      if (lm) {
        setText('s-lm', lm.ready ? formatCount(lm.physical_params) + (lm.kv_cache ? ' · KV' : '') : 'loading');
        setText('s-loss', lm.ready && lm.loss_ema ? Number(lm.loss_ema).toFixed(2) + ' · ' + Number(lm.perplexity).toFixed(1) : '—');
        setText('s-grpo', lm.ready ? formatCount(lm.grpo_steps || 0) + ' · ' + formatCount(lm.python_train_steps || 0) + ' py' : '—');
      }
      setText('s-ctx', String(j.context_turns ?? '—'));
      setText('s-vault', j.vault ? String(j.vault.doc_count ?? 0) : '—');
      drawVault(j.vault);
    } catch (e) {
      state.statusFails++;
      if (!state.busy && state.statusFails >= 2) setStatus('offline', 'Offline');
    }
  }

  setStatus('connecting', 'Connecting');
  updateSend();
  refresh();
  setInterval(refresh, 5000);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) refresh(); });
  window.addEventListener('resize', () => { drawWorld(state.lastWorld); });
  if (!narrow.matches) input.focus();
})(typeof window !== 'undefined' ? window : globalThis);
