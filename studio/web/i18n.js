// Microduck Studio language overlay (Vietnamese / English / Chinese).
//
// The stock UI writes Chinese text straight into its Preact templates. Rather than edit every
// template, this module translates what reaches the page: text nodes, a few attributes, the
// document title and alert/confirm/prompt. Dictionaries are keyed by the original Chinese, so a
// new release keeps working; strings it has never seen simply stay in Chinese.
//
// Lookup order for one string: exact entry -> pattern entry ("登记了 {0} 把钥匙") with each capture
// translated in turn -> longest known substrings replaced inside it. Preact diffs against its own
// virtual tree, not the DOM, so rewriting a text node's data does not fight the renderer: when the
// app later changes that text, the observer sees the new Chinese and translates it again.

const LANGS = [['vi', 'VI', 'Tiếng Việt'], ['en', 'EN', 'English'], ['zh', '中', '中文']];
const STORE = 'microduck.lang';
const CJK = /[㐀-鿿豈-﫿]/;
const SKIP_TAGS = new Set(['SCRIPT', 'STYLE', 'TEXTAREA', 'NOSCRIPT', 'CODE', 'PRE', 'KBD', 'SAMP']);
const ATTRS = ['placeholder', 'title', 'aria-label', 'alt', 'data-tip'];
const ATTRS_INPUT = [...ATTRS, 'value'];
const BASE = new URL('.', import.meta.url).href;
const VERSION = new URL(import.meta.url).search;   // "?v=..." added by build-overlay.py

const PUNCT = [
  [/，\s*/g, ', '], [/。\s*/g, '. '], [/：\s*/g, ': '], [/；\s*/g, '; '], [/、\s*/g, ', '],
  [/！\s*/g, '! '], [/？\s*/g, '? '], [/（/g, ' ('], [/）/g, ') '], [/「|『/g, '“'], [/」|』/g, '”'],
  [/【/g, '['], [/】/g, ']'], [/～/g, '~'], [/　/g, ' '],
];

let lang = 'zh';
let exact = new Map();
let patterns = [];
let pieces = null;            // RegExp over every known key, longest first
let cache = new Map();
let knownNumbers = new Set();   // numbers written inside catalog keys ("64 KiB", "6 步"): never masked
const original = new WeakMap(); // Text/Element -> { text | attrs }
let observer = null;

function chooseLang() {
  const saved = localStorage.getItem(STORE);
  if (LANGS.some(([code]) => code === saved)) return saved;
  for (const tag of navigator.languages || [navigator.language || '']) {
    const code = String(tag).slice(0, 2).toLowerCase();
    if (code === 'vi' || code === 'en' || code === 'zh') return code;
  }
  return 'vi';
}

const escapeRe = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');

function load(dict) {
  exact = new Map();
  patterns = [];
  cache = new Map();
  knownNumbers = new Set();
  const keys = [];
  for (const [zh, target] of Object.entries(dict)) {
    if (typeof target !== 'string') continue;   // "" is a real translation (e.g. a measure word)
    for (const n of zh.replace(/\{\d+\}/g, ' ').match(NUMBER) || []) knownNumbers.add(n);
    if (/\{\d+\}/.test(zh)) {
      const literal = zh.replace(/\{\d+\}/g, '');
      if (!CJK.test(literal)) continue;          // "{0}，{1}" would match anything
      const order = [];
      const source = zh.split(/(\{\d+\})/).map((part) => {
        const m = /^\{(\d+)\}$/.exec(part);
        if (!m) return escapeRe(part).replace(/\s+/g, '\\s*');
        order.push(+m[1]);
        return '([\\s\\S]*?)';
      }).join('');
      // longest whitespace-free literal chunk: a cheap includes() test before running the regex
      const lit = zh.split(/\{\d+\}|\s+/).reduce((a, b) => (b.length > a.length ? b : a), '');
      patterns.push({ re: new RegExp('^' + source + '$'), order, target, weight: literal.length, lit });
    } else {
      exact.set(zh, target);
      if (zh.length >= 2) keys.push(zh);
    }
  }
  patterns.sort((a, b) => b.weight - a.weight);
  keys.sort((a, b) => b.length - a.length);
  pieces = keys.length ? new RegExp(keys.map(escapeRe).join('|'), 'g') : null;
}

function tidy(s) {
  for (const [re, to] of PUNCT) s = s.replace(re, to);
  return s.replace(/ {2,}/g, ' ').replace(/ ([,.:;!?)\]”])/g, '$1').replace(/([(\[“]) /g, '$1')
    .replace(/(\p{L})\(/gu, '$1 (').trim();
}

const leftover = (s) => (s.match(/[㐀-鿿豈-﫿]/g) || []).length;
const SEP = /[，；。！？、：]/;
// a clause glued after "，" starts mid-sentence: "Đã đăng ký" -> "đã đăng ký" (acronyms like "SSH" stay)
const midClause = (sep, text) => (/^[，；、]$/.test(sep) && /^\s*\p{Lu}\p{Ll}/u.test(text)
  ? text.replace(/^(\s*)(\p{Lu})/u, (_, sp, c) => sp + c.toLowerCase()) : text);

// Text the app glued together from several catalog strings has no entry of its own. Each strategy
// below proposes a translation; the one leaving the least Chinese wins (ties: the earlier one).
function core(s, depth) {
  const hit = exact.get(s);
  if (hit !== undefined) return hit;
  if (depth >= 4) return pieces ? s.replace(pieces, (k) => ' ' + exact.get(k) + ' ') : s;
  const options = [];
  const consider = (text) => { options.push(text); return leftover(text) === 0; };

  // 0. a known string wrapped by the page in brackets or punctuation: "（" + "3 秒没更新" + "）"
  const wrap = /^([（(「“『【\[·•\-\s]*)([\s\S]*?)([）)」”』】\]。，：；！？.,:;\s]*)$/.exec(s);
  if (wrap && (wrap[1] || wrap[3]) && wrap[2]) {
    if (consider(tidy(wrap[1]) + ' ' + translateText(wrap[2], depth + 1) + ' ' + tidy(wrap[3]))) return options[0];
  }
  // 1. a known template: "登记了 {0} 把钥匙"
  let tried = 0;
  for (const p of patterns) {
    if (!s.includes(p.lit)) continue;
    const m = p.re.exec(s);
    if (!m) continue;
    const text = p.target.replace(/\{(\d+)\}/g, (_, i) => {
      const at = p.order.indexOf(+i);
      return at < 0 ? '' : translateText(m[at + 1], depth + 1);
    });
    if (consider(text) || ++tried >= 4) break;
  }
  // 2. a prefix or suffix glued to a known string: "Select：" + "卸力（急停）：按下就卸…"
  if (leftover(options[0] || s)) {
    for (let i = 0; i < s.length - 1; i++) {
      if (!SEP.test(s[i])) continue;
      const head = s.slice(0, i), rest = s.slice(i + 1);
      if (exact.has(rest)) { if (consider(translateText(head, depth + 1) + s[i] + midClause(s[i], exact.get(rest)))) break; }
      if (exact.has(head + s[i])) { if (consider(exact.get(head + s[i]) + ' ' + translateText(rest, depth + 1))) break; }
      else if (exact.has(head)) { if (consider(exact.get(head) + s[i] + midClause(s[i], translateText(rest, depth + 1)))) break; }
    }
  }
  // 3. several sentences: sentence by sentence (the period stays on, as in the catalog)
  const sentences = s.split(/(?<=[。！？；])/).filter((x) => x.trim());
  if (sentences.length > 1) consider(sentences.map((x) => translateText(x, depth + 1)).join(' '));
  // 4. clause by clause
  const parts = s.split(/([，；。！？、：])/);
  if (parts.length > 2) {
    consider(parts.map((p, i) => {
      if (/^[，；。！？、：]$/.test(p)) return p;
      return i > 1 ? midClause(parts[i - 1], translateText(p, depth + 1)) : translateText(p, depth + 1);
    }).join(''));
  }
  // 5. known words replaced in place
  if (pieces) consider(s.replace(pieces, (k) => ' ' + exact.get(k) + ' '));
  if (!options.length) return s;
  return options.reduce((best, o) => (leftover(o) < leftover(best) ? o : best));
}

/** Translate one string for the current language; strings without Chinese pass through. */
export function translateText(s, depth = 0) {
  if (lang === 'zh' || !s || !CJK.test(s)) return s;
  const lead = /^\s*/.exec(s)[0], trail = /\s*$/.exec(s)[0];
  const body = s.trim().replace(/\s+/g, ' ');   // catalog keys are whitespace-collapsed too
  // Live values ("第 3 行… 412 毫米") make every string new. Translate the shape once with each number
  // replaced by its own private-use mark, then put the numbers back (in whatever order the translation
  // uses them). Strings that are themselves catalog keys keep the exact path.
  let numbers = null, key = body;
  if (DIGIT.test(body) && !exact.has(body)) {
    numbers = [];
    key = body.replace(NUMBER, (n) => (knownNumbers.has(n) || numbers.length >= 64 ? n : String.fromCharCode(MARK + numbers.push(n) - 1)));
    if (!numbers.length) { numbers = null; key = body; }
  }
  let out = remember(key, depth);
  if (numbers) {
    out = out.replace(MARKS, (c) => numbers[c.charCodeAt(0) - MARK] ?? c);
    // rare: a template splits a number ("{1}.{2}"). Only then pay for the unmasked attempt too.
    if (leftover(out)) {
      const plain = remember(body, depth);
      if (leftover(plain) < leftover(out)) out = plain;
    }
  }
  return lead + out + trail;
}

const DIGIT = /\d/, NUMBER = /\d+(?:[.,:]\d+)*/g, MARK = 0xE000, MARKS = /[\uE000-\uE03F]/g;
function remember(key, depth) {
  let out = cache.get(key);
  if (out !== undefined) {               // least-recently-used: move to the end
    cache.delete(key);
    cache.set(key, out);
    return out;
  }
  out = tidy(core(key, depth));
  if (cache.size >= 8000) {              // drop the oldest eighth, keep what is on screen
    let drop = 1000;
    for (const k of cache.keys()) { cache.delete(k); if (--drop === 0) break; }
  }
  cache.set(key, out);
  return out;
}

export const t = translateText;
export const currentLang = () => lang;

const SKIP_SELECTOR = 'script,style,textarea,noscript,code,pre,kbd,samp,[data-no-i18n]';
function skipped(el) {
  return !!el.closest(SKIP_SELECTOR) || el.isContentEditable === true;
}

function doText(node) {
  if (!CJK.test(node.data) && !original.has(node)) return;
  const parent = node.parentNode;
  if (!parent || (parent.nodeType === 1 && skipped(parent))) return;
  let rec = original.get(node);
  if (!rec || (node.data !== rec.shown)) {
    rec = { text: node.data, shown: null };
    original.set(node, rec);
  }
  const next = spaced(node, translateText(rec.text), rec.text);
  rec.shown = next;
  if (node.data !== next) node.data = next;
}

// Chinese needs no space between neighbouring text nodes or inline elements ("确认安装" + name);
// Vietnamese and English do: "cài đặt" + "Chương trình" -> "cài đặt Chương trình".
function neighbourText(n, last) {
  if (!n) return '';
  if (n.nodeType === 3) return n.data;
  if (n.nodeType !== 1 || n.tagName === 'SCRIPT' || n.tagName === 'STYLE') return '';
  const it = document.createTreeWalker(n, NodeFilter.SHOW_TEXT);
  let edge = '';
  for (let t = it.nextNode(); t; t = it.nextNode()) {
    if (!t.data) continue;
    edge = t.data;
    if (!last) break;                    // first non-empty text is enough for the leading character
  }
  return edge;
}
function spaced(node, text, source) {
  if (lang === 'zh' || text === source || !text.trim()) return text;
  const after = neighbourText(node.nextSibling, false), before = neighbourText(node.previousSibling, true);
  if (after && !/\s$/.test(text) && !/[(\[“'"\/\-]$/.test(text) && /^[^\s,.;:!?)\]”'"/\-，。；：！？）」]/.test(after)) text += ' ';
  if (before && !/^\s/.test(text) && !/[\s(\[“'"\/\-（「]$/.test(before) && /^[\p{L}\p{N}(“]/u.test(text)) text = ' ' + text;
  return text;
}

function doAttrs(el) {
  if (skipped(el)) return;
  let rec = original.get(el);
  if (!rec) { rec = { attrs: {} }; original.set(el, rec); }
  const names = el.tagName === 'INPUT' && /^(button|submit|reset)$/i.test(el.type) ? ATTRS_INPUT : ATTRS;
  for (const name of names) {
    const value = el.getAttribute(name);
    if (value == null) continue;
    const prev = rec.attrs[name];
    if (!prev || value !== prev.shown) rec.attrs[name] = { text: value, shown: null };
    const r = rec.attrs[name];
    const next = translateText(r.text);
    r.shown = next;
    if (value !== next) el.setAttribute(name, next);
  }
}

function walk(root) {
  if (root.nodeType === 3) { doText(root); return; }
  if (root.nodeType !== 1 && root.nodeType !== 9 && root.nodeType !== 11) return;
  if (root.nodeType === 1) {
    if (SKIP_TAGS.has(root.tagName)) return;
    doAttrs(root);
  }
  const it = document.createTreeWalker(root, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT);
  for (let n = it.nextNode(); n; n = it.nextNode()) {
    if (n.nodeType === 3) doText(n); else doAttrs(n);
  }
}

function observe() {
  observer = new MutationObserver((records) => {
    for (const r of records) {
      if (r.type === 'characterData') doText(r.target);
      else if (r.type === 'attributes') doAttrs(r.target);
      else for (const n of r.addedNodes) walk(n);
    }
    observer.takeRecords();
  });
  observer.observe(document.documentElement, {
    subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: [...ATTRS, 'value'],
  });
}

async function fetchDict(code) {
  if (code === 'zh') return {};
  const r = await fetch(`${BASE}i18n/${code}.json${VERSION}`, { cache: VERSION ? 'force-cache' : 'no-cache' });
  if (!r.ok) throw new Error(`i18n/${code}.json: ${r.status}`);
  return r.json();
}

/** Switch language without reloading: originals are kept, so every node is translated afresh. */
export async function setLang(code) {
  let dict = {};
  try { dict = await fetchDict(code); }
  catch (e) { console.warn('[i18n]', e); code = 'zh'; }
  lang = code;
  localStorage.setItem(STORE, code);
  load(dict);
  document.documentElement.lang = code === 'zh' ? 'zh-CN' : code;
  walk(document.documentElement);
  renderSwitcher();
}

// The app sets document.title on every render: translate on assignment and skip identical writes,
// instead of letting the observer rewrite the <title> after each one.
const titleProp = typeof Document === 'undefined' ? null : Object.getOwnPropertyDescriptor(Document.prototype, 'title');
if (titleProp && titleProp.set) {
  Object.defineProperty(document, 'title', {
    configurable: true,
    get() { return titleProp.get.call(document); },
    set(value) {
      const next = translateText(String(value));
      if (titleProp.get.call(document) !== next) titleProp.set.call(document, next);
    },
  });
}

// Native dialogs carry Chinese the observer cannot see.
for (const name of ['alert', 'confirm', 'prompt']) {
  const native = window[name].bind(window);
  window[name] = (msg, ...rest) => native(translateText(String(msg ?? '')), ...rest);
}

// ---------- language switcher (shadow DOM, so app styles and the translator leave it alone) ----------
let host = null, shadow = null;
const markSettings = () => host?.toggleAttribute('data-settings', location.hash.startsWith('#/settings'));
window.addEventListener('hashchange', markSettings);
function renderSwitcher() {
  if (!host) {
    host = document.createElement('div');
    host.id = 'microduck-lang';
    host.setAttribute('data-no-i18n', '');
    shadow = host.attachShadow({ mode: 'open' });
    document.body.appendChild(host);
  }
  markSettings();
  const mobile = location.pathname.endsWith('/m.html') || location.pathname.endsWith('/m');
  const [, short] = LANGS.find(([code]) => code === lang) || LANGS[0];
  shadow.innerHTML = `<style>
    :host { position: fixed; z-index: 2147483000; ${mobile ? 'bottom: calc(env(safe-area-inset-bottom) + 72px); right: 8px;' : 'bottom: 20px; left: 128px;'} font: 13px -apple-system, "Segoe UI", Roboto, sans-serif; }
    ${mobile ? '' : `@media (max-width: 839px) { :host { left: auto; right: 12px; } }
    @media (max-width: 700px) { :host { bottom: 96px; } :host(:not([data-settings])) { display: none; } }`}
    button { border: 0; cursor: pointer; font: inherit; }
    .pill { height: 28px; padding: 0 9px; opacity: .85; border-radius: 999px; background: rgba(29,29,31,.82); color: #fff; box-shadow: 0 2px 8px rgba(0,0,0,.18); }
    .menu { position: absolute; bottom: 36px; right: 0; min-width: 140px; padding: 4px; border-radius: 12px; background: #fff; box-shadow: 0 6px 24px rgba(0,0,0,.2); display: none; }
    .menu.open { display: block; }
    .menu button { display: block; width: 100%; padding: 8px 10px; border-radius: 8px; background: transparent; color: #1d1d1f; text-align: left; }
    .menu button:hover, .menu button[aria-current="true"] { background: #f0f0f5; }
  </style>
  <button class="pill" aria-haspopup="true" title="Language / Ngôn ngữ">🌐 ${short}</button>
  <div class="menu" role="menu">${LANGS.map(([code, , name]) =>
    `<button role="menuitem" data-lang="${code}" aria-current="${code === lang}">${name}</button>`).join('')}</div>`;
  const menu = shadow.querySelector('.menu');
  shadow.querySelector('.pill').onclick = (e) => { e.stopPropagation(); menu.classList.toggle('open'); };
  menu.onclick = (e) => {
    const code = e.target.closest('[data-lang]')?.dataset.lang;
    menu.classList.remove('open');
    if (code && code !== lang) setLang(code);
  };
  document.addEventListener('click', () => menu.classList.remove('open'), { once: true });
}

// ---------- start: hide the page until the dictionary is in, at most 1.5 s ----------
const root = document.documentElement;
root.style.visibility = 'hidden';
const reveal = setTimeout(() => { root.style.visibility = ''; }, 1500);
observe();
const start = () => setLang(chooseLang()).finally(() => { clearTimeout(reveal); root.style.visibility = ''; });
if (document.body) start(); else document.addEventListener('DOMContentLoaded', start, { once: true });
