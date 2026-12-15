export const $ = (id) => document.getElementById(id);
export const esc = (t) => String(t).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
export const pct = (v) => `${(v * 100).toFixed(1)}%`;
export function el(tag, cls, html) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (html !== undefined) e.innerHTML = html;
  return e;
}
export function card(title, desc, parent = $('charts')) {
  const c = el('section', 'card', `<h3>${title}</h3>${desc ? `<p>${desc}</p>` : ''}`);
  parent.appendChild(c);
  return c;
}
