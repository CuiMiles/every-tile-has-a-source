import { Hero } from './hero.js';
import { loadSample, loadAtlas } from './data.js';
import { initLab } from './lab.js';
import { initTrace } from './trace.js';
import { initDuel } from './duel.js';
import { initFindings } from './findings.js';
import { L } from './tiles.js';
const $ = q => document.querySelector(q), calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

$('#lang').onclick = () => { const en = document.documentElement.lang === 'zh'; document.documentElement.lang = en ? 'en' : 'zh'; $('#lang').textContent = en ? '中文' : 'English'; document.dispatchEvent(new Event('langchange')); };
if (new URLSearchParams(location.search).get('lang') === 'en') $('#lang').click();

async function opening() {
  const id = 'fashion_resnet_42', hero = new Hero($('#gl'), await loadSample(id), await loadAtlas(id)), box = $('#hero');
  let t0 = null, visible = true, slow = 0, last = 0; const DUR = 11;
  const frame = () => { const wide = innerWidth > 900; hero.shift = wide ? [.4, 0] : [0, .5]; hero.fill = wide ? .74 : Math.min(.34, .85 * innerWidth / innerHeight); hero.resize(); };
  addEventListener('resize', frame); frame();
  addEventListener('pointermove', e => { hero.pointer = [e.clientX / innerWidth * 2 - 1, 1 - e.clientY / innerHeight * 2]; }, { passive: true });
  $('#replay').onclick = () => { t0 = null; scrollTo({ top: 0, behavior: 'smooth' }); };
  new IntersectionObserver(([e]) => { const was = visible; visible = e.isIntersecting; if (visible && !was) { last = 0; requestAnimationFrame(tick); } }).observe(box);
  const label = () => { const k = Math.min(20, Math.floor(hero.step)), s = hero.sample.steps[Math.min(19, k)]; $('#clock-t').textContent = k >= 20 ? L('20 步完成', 'Finished in 20 steps') : L(`第 ${k + 1} / 20 步，窗口 ${s.k}×${s.k}`, `Step ${k + 1} of 20, window ${s.k}×${s.k}`); };
  function tick(ms) {
    if (!visible) return; const now = ms / 1000; t0 ??= now + .9;
    const p = Math.max(0, Math.min(1, scrollY / (box.offsetHeight - innerHeight))), u = Math.max(0, Math.min(1, (now - t0) / DUR));
    hero.step = calm || p > .1 ? 20 : 20 * u; hero.explode = Math.max(0, Math.min(1, (p - .1) / .55)); label();
    $('#title').style.opacity = $('#clock').style.opacity = p > .07 ? 0 : 1; $('#title').inert = $('#clock').inert = p > .07;
    $('#say1').classList.toggle('on', p > .16 && p < .46); $('#say2').classList.toggle('on', p > .6);
    hero.draw(now);
    // drop resolution when frames are slow
    if (last && now - last > .045 && ++slow > 25 && (hero.maxDpr ?? 2) > .6) { hero.maxDpr = Math.max(.6, Math.min(devicePixelRatio, hero.maxDpr ?? 2) * .7); hero.resize(); slow = 0; }
    last = now; requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}
opening().catch(e => { console.warn(e); document.body.classList.add('nogl'); $('#hero').style.height = '100vh'; });

initLab($('#workshop'));
const lazy = (q, f) => new IntersectionObserver((es, o) => { if (es.some(e => e.isIntersecting)) { o.disconnect(); f(); } }, { rootMargin: '900px' }).observe($(q));
const stats = fetch('data/web/stats.json').then(r => r.json());
lazy('#trace', async () => initTrace($('#trace'), await fetch('data/samples/index.json').then(r => r.json())));
lazy('#duel', async () => initDuel($('#duel'), await stats));
lazy('#beyond', async () => initFindings(await stats));
