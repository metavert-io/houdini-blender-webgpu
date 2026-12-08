// usage: node tools/shot.mjs <url> <out.png> [waitMs] [evalJs]  — screenshot a WebGPU page in headless Chromium; prints console errors
import { chromium } from '../web/node_modules/playwright/index.mjs';
const [url, out, wait = '4000', js] = process.argv.slice(2);
const b = await chromium.launch({ headless: true, args: ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=metal', '--ignore-gpu-blocklist'] });
const p = await b.newPage({ viewport: { width: 1600, height: 900 } });
p.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') console.log('[' + m.type() + ']', m.text().slice(0, 400)); });
p.on('pageerror', e => console.log('[pageerror]', String(e).slice(0, 600)));
await p.goto(url); await p.waitForTimeout(+wait);
if (js) console.log('eval:', JSON.stringify(await p.evaluate(js)));
// print the page's plain state (numbers, strings, flags), not the renderer objects that hang off it
console.log('state:', JSON.stringify(await p.evaluate(`(() => { const s = window.__probe || window.__demo; if (!s) return null;
  return Object.fromEntries(Object.entries(s).filter(([, v]) => v === null || ['number', 'string', 'boolean'].includes(typeof v))); })()`)));
await p.screenshot({ path: out }); await b.close();
