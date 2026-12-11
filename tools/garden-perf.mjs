// usage: node tools/garden-perf.mjs [w h dpr] — frames per second of the garden with the frame-rate cap off, per view and with features switched off
import { chromium } from '../web/node_modules/playwright/index.mjs';
const [w = '1600', h = '900', dpr = '1'] = process.argv.slice(2);
const b = await chromium.launch({ headless: true, args: ['--enable-unsafe-webgpu', '--enable-gpu', '--use-angle=metal', '--ignore-gpu-blocklist', '--disable-gpu-vsync', '--disable-frame-rate-limit'] });
const views = { veranda: '', shrubs: '&cam=-5.5,1.5,6.5,-8.5,0.4,2.5', maple: '&cam=3.2,1.5,8.2,5.0,2.6,4.2', above: '&cam=0.5,15,17,0,0,-1' };
const offs = (process.env.OFFS || 'none mirror shadow bloom msaa').split(' ');
for (const [name, q] of Object.entries(views)) {
  const row = [];
  for (const off of offs) {
    const p = await b.newPage({ viewport: { width: +w, height: +h }, deviceScaleFactor: +dpr });
    await p.goto(`http://127.0.0.1:4390/garden.html?shot&drift=0${q}&off=${off}`); await p.waitForTimeout(7000);
    row.push(off + ' ' + (await p.evaluate('window.__demo ? window.__demo.fps.toFixed(0) : "?"')));
    await p.close();
  }
  console.log(name.padEnd(8), row.join(' | '));
}
await b.close();
