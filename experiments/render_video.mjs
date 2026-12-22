// usage: node render_video.mjs <outdir> <workers>   (serve the project root on :8766 first)
import { chromium } from 'playwright'; import { mkdirSync, writeFileSync, existsSync } from 'fs';
const [dir, n] = [process.argv[2], +process.argv[3]], FPS = 30, T = 35, N = FPS * T; mkdirSync(dir, { recursive: true });
await Promise.all(Array.from({ length: n }, async (_, w) => { const b = await chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'] }); const p = await b.newPage({ viewport: { width: 1280, height: 720 } }); p.on('pageerror', e => console.log(e.message));
  await p.goto('http://127.0.0.1:8766/experiments/video.html'); await p.waitForFunction('window.ready', null, { timeout: 60000 });
  for (let f = w; f < N; f += n) { const o = `${dir}/${String(f).padStart(5, '0')}.jpg`; if (existsSync(o)) continue; await p.evaluate(t => at(t), f / FPS); writeFileSync(o, await p.screenshot({ type: 'jpeg', quality: 93 })); if (f % 100 < n) console.log(f); } await b.close(); }));
console.log('done');
