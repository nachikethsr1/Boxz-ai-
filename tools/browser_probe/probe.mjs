// A tiny CLI: run a page's HTML + script and report what the DOM looks like.
// The evaluation suite calls this with a generated page; nothing else uses it.
//
// Input (JSON on stdin):
//   { "html": "...", "script": "...", "actions": [ {"click": "#id"} ],
//     "read": {"text": "#id", "style": {"selector": "#id", "props": ["color"]}},
//     "wait_ms": 50 }
// Output (JSON on stdout):
//   { "ok": bool, "error": str|null, "dom": {...}, "styles": {...}, "console": [...] }
import { JSDOM, VirtualConsole } from 'jsdom';

const chunks = [];
for await (const c of process.stdin) chunks.push(c);
let req;
try {
  req = JSON.parse(Buffer.concat(chunks).toString('utf8'));
} catch (e) {
  console.log(JSON.stringify({ ok: false, error: 'bad input JSON: ' + e.message }));
  process.exit(0);
}

const logs = [];
const vc = new VirtualConsole();
vc.on('error', (m) => logs.push(String(m)));
vc.on('jsdomError', (e) => logs.push('jsdomError: ' + (e && e.message ? e.message : String(e))));

const out = { ok: false, error: null, dom: {}, styles: {}, console: logs };

try {
  const dom = new JSDOM(req.html || '<!doctype html><html><body></body></html>', {
    runScripts: 'dangerously',
    url: 'https://boxz.invalid/',
    pretendToBeVisual: true,
    virtualConsole: vc,
  });
  const { window } = dom;

  if (req.script) {
    try {
      window.eval(req.script);
    } catch (e) {
      out.error = 'script threw: ' + (e && e.message ? e.message : String(e));
    }
  }

  // Fire the requested interactions, letting timers run between them.
  const settle = (ms) => new Promise((r) => setTimeout(r, ms));
  await settle(0);
  for (const action of req.actions || []) {
    if (action.click) {
      const el = window.document.querySelector(action.click);
      if (!el) { out.error = 'no element for click ' + action.click; break; }
      el.click();
      await settle(req.wait_ms || 10);
    }
    if (action.dispatch) {
      const el = window.document.querySelector(action.dispatch.selector);
      if (!el) { out.error = 'no element for dispatch ' + action.dispatch.selector; break; }
      const ev = new window.Event(action.dispatch.type, { bubbles: true });
      if (action.dispatch.value !== undefined) el.value = action.dispatch.value;
      el.dispatchEvent(ev);
      await settle(req.wait_ms || 10);
    }
    if (action.set) {
      const el = window.document.querySelector(action.set.selector);
      if (!el) { out.error = 'no element for set ' + action.set.selector; break; }
      el.value = action.set.value;
      el.dispatchEvent(new window.Event('input', { bubbles: true }));
      await settle(req.wait_ms || 10);
    }
    if (action.eval) {
      try { window.eval(action.eval); } catch (e) { out.error = 'action eval threw: ' + e.message; }
      await settle(req.wait_ms || 10);
    }
  }
  await settle(req.wait_ms || 10);

  const read = req.read || {};
  for (const [name, sel] of Object.entries(read.text || {})) {
    const el = window.document.querySelector(sel);
    out.dom[name] = el ? el.textContent : null;
  }
  for (const [name, spec] of Object.entries(read.style || {})) {
    const el = window.document.querySelector(spec.selector);
    const vals = {};
    if (el) {
      const cs = window.getComputedStyle(el);
      for (const p of spec.props || []) vals[p] = cs.getPropertyValue(p);
    }
    out.styles[name] = el ? vals : null;
  }
  for (const [name, sel] of Object.entries(read.count || {})) {
    out.dom[name] = window.document.querySelectorAll(sel).length;
  }
  for (const [name, sel] of Object.entries(read.exists || {})) {
    out.dom[name] = !!window.document.querySelector(sel);
  }
  if (out.error === null) out.ok = true;
} catch (e) {
  out.error = 'harness failure: ' + (e && e.message ? e.message : String(e));
}
console.log(JSON.stringify(out));
