// Throttle the network and screenshot the loading screen part-way through. usage: node tools/loadtest.mjs <url> <out.png>
import { chromium } from '../web/node_modules/playwright/index.mjs';
const [url, out] = process.argv.slice(2);
const b = await chromium.launch({ headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=metal'] });
const p = await b.newPage({ viewport: { width: 1600, height: 900 } });
const c = await p.context().newCDPSession(p);
await c.send('Network.emulateNetworkConditions', { offline: false, latency: 20, downloadThroughput: 4e6, uploadThroughput: 1e6 });
p.on('pageerror', e => console.log('[pageerror]', String(e).slice(0, 300)));
await p.goto(url, { waitUntil: 'commit' }); await p.waitForTimeout(6000);
console.log(await p.evaluate("document.querySelector('#hb-msg')?.textContent + ' | ' + document.querySelector('#hb-fill')?.style.width"));
await p.screenshot({ path: out });
await p.waitForFunction('window.__demo && window.__demo.ready && !document.querySelector("#hb-load")', null, { timeout: 60000 });
console.log('loader gone, fps', await p.evaluate('window.__demo.fps'));
await b.close();
