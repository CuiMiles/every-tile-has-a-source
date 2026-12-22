import { gaussian, reverse } from './els-core.js';
let job = 0;
onmessage = async ({ data }) => {
  const id = ++job, { train, S, scales, mode, seed, run } = data;
  for (const f of reverse(gaussian(S * S, seed), train, S, scales, mode)) {
    postMessage({ run, ...f });
    await new Promise(r => setTimeout(r));            // let a newer job replace this one
    if (id !== job) return;
  }
};
