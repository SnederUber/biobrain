const test = require('node:test');
const assert = require('node:assert/strict');
const ui = require('../chat.js');

test('escHtml escapes markup and quotes', () => {
  assert.equal(ui.escHtml('<a href="x">\'&'), '&lt;a href=&quot;x&quot;&gt;&#39;&amp;');
});

test('link with quote in url cannot break out of href', () => {
  const out = ui.renderInline('[x](https://a.com/"onmouseover="alert(1))');
  assert.ok(!/onmouseover="/.test(out), out);
  assert.ok(!out.includes('"onmouseover'), out);
});

test('javascript urls are not linked', () => {
  const out = ui.renderInline('[x](javascript:alert(1))');
  assert.ok(!out.includes('href'), out);
});

test('download links and https links render', () => {
  assert.match(ui.renderInline('[f](/api/download/a.md)'), /<a href="\/api\/download\/a\.md"/);
  assert.match(ui.renderInline('[w](https://en.wikipedia.org/wiki/X)'), /target="_blank" rel="noopener noreferrer"/);
});

test('image alt is attribute-escaped', () => {
  const out = ui.renderInline('![a" onerror="x](https://i.example/p.png)');
  assert.ok(!out.includes('" onerror="'), out);
  assert.match(out, /<img class="art-img"/);
});

test('inline code is escaped and not formatted', () => {
  assert.equal(ui.renderInline('`<b>**x**</b>`'), '<code>&lt;b&gt;**x**&lt;/b&gt;</code>');
});

test('bold and italic', () => {
  assert.equal(ui.renderInline('**a** and *b*'), '<strong>a</strong> and <em>b</em>');
});

test('multiplication stars are not italic', () => {
  assert.equal(ui.renderInline('2 * 3 * 4'), '2 * 3 * 4');
});

test('raw html in text is escaped', () => {
  assert.equal(ui.renderInline('<img src=x onerror=alert(1)>'), '&lt;img src=x onerror=alert(1)&gt;');
});

test('headings lists tables hr', () => {
  const html = ui.renderMarkdownText('# T\n- a\n- b\n1. c\n\n| h1 | h2 |\n|---|---|\n| x | y |\n---\nend');
  assert.match(html, /<h1>T<\/h1>/);
  assert.match(html, /<ul><li>a<\/li><li>b<\/li><\/ul><ol><li>c<\/li><\/ol>/);
  assert.match(html, /<table><thead><tr><th>h1<\/th><th>h2<\/th><\/tr><\/thead><tbody><tr><td>x<\/td><td>y<\/td><\/tr><\/tbody><\/table>/);
  assert.match(html, /<hr>/);
  assert.match(html, /<p>end<\/p>/);
});

test('table wrapped for horizontal scroll', () => {
  const html = ui.renderMarkdownText('| a |\n|---|\n| b |');
  assert.match(html, /^<div class="table-wrap"><table>/);
  assert.match(html, /<\/table><\/div>$/);
});

test('splitFences handles language and unclosed fence while streaming', () => {
  const parts = ui.splitFences('hi\n```python\nprint(1)\n```\nbye\n```cpp\nint');
  assert.deepEqual(parts, [
    {kind: 'text', text: 'hi\n'},
    {kind: 'code', lang: 'python', text: 'print(1)', open: false},
    {kind: 'text', text: '\nbye\n'},
    {kind: 'code', lang: 'cpp', text: 'int', open: true},
  ]);
});

test('splitFences without language', () => {
  const parts = ui.splitFences('```\nx\n```');
  assert.deepEqual(parts, [{kind: 'code', lang: '', text: 'x', open: false}]);
});

test('formatSpikes scales', () => {
  assert.equal(ui.formatSpikes(0), '0');
  assert.equal(ui.formatSpikes(950), '950');
  assert.equal(ui.formatSpikes(2.5e9), '2.50B');
  assert.equal(ui.formatSpikes(3e12), '3.00T');
  assert.equal(ui.formatSpikes(1e15), '1.00Qd');
  assert.equal(ui.formatSpikes('junk'), '0');
});

test('formatCount', () => {
  assert.equal(ui.formatCount(1073741824), '1.07B');
  assert.equal(ui.formatCount(8388608), '8.39M');
  assert.equal(ui.formatCount(4200), '4.2K');
  assert.equal(ui.formatCount(12), '12');
  assert.equal(ui.formatCount(undefined), '—');
});

test('fileExt maps languages', () => {
  assert.equal(ui.fileExt('python'), 'py');
  assert.equal(ui.fileExt('c++'), 'cpp');
  assert.equal(ui.fileExt('javascript'), 'js');
  assert.equal(ui.fileExt(''), 'txt');
  assert.equal(ui.fileExt('weird lang'), 'txt');
});

test('speakable strips code and markup', () => {
  assert.equal(ui.speakable('# Hi **there**\n```py\nx=1\n```\n[link](https://a.b)'), 'Hi there link');
});

test('parseSse yields complete events and keeps remainder', () => {
  const r = ui.parseSse('data: {"type":"token","text":"a"}\n\ndata: {"type":"done"}\n\ndata: {"ty');
  assert.deepEqual(r.events, [{type: 'token', text: 'a'}, {type: 'done'}]);
  assert.equal(r.rest, 'data: {"ty');
});

test('parseSse skips malformed events', () => {
  const r = ui.parseSse('data: nope\n\n: comment\n\ndata: {"a":1}\n\n');
  assert.deepEqual(r.events, [{a: 1}]);
});

test('renderMarkdownText supports blockquotes', () => {
  const html = ui.renderMarkdownText('> hello **world**\n> second line\n\nafter');
  assert.match(html, /^<blockquote><p>hello <strong>world<\/strong><\/p><p>second line<\/p><\/blockquote><p>after<\/p>$/);
});

test('highlightCode highlights keywords strings comments and escapes html safely', () => {
  const py = ui.highlightCode('def add(x): # <script>alert(1)</script>\n    return "ok" + 42', 'python');
  assert.match(py, /<span class="tok-kw">def<\/span>/);
  assert.match(py, /<span class="tok-fn">add<\/span>/);
  assert.match(py, /<span class="tok-com"># &lt;script&gt;alert\(1\)&lt;\/script&gt;<\/span>/);
  assert.match(py, /<span class="tok-str">&quot;ok&quot;<\/span>/);
  assert.match(py, /<span class="tok-num">42<\/span>/);
  assert.ok(!py.includes('<script>'));
});
