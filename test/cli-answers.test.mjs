// 명령줄 답의 앞뒤가 맞는가: 빠듯한 판정과 최대 문맥 · 카드 + RAM으로 도는 모델의 목록과 영수증 · 읽지 못한 파일을 읽은 것처럼 말하지 않기.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { GPUS, LOCAL_MODELS, gpuDevice, simulateOffload } from '../engine.js';

const CLI = new URL('../bin/fitllm.mjs', import.meta.url).pathname;
const cli = (...args) => spawnSync(process.execPath, [CLI, ...args], { encoding: 'utf8' });
const json = (...args) => { const r = cli(...args, '--json'); return { ...JSON.parse(r.stdout), exit: r.status }; };
const GIB = 1024 ** 3;

test('a tight answer says how far the context can go, instead of a maximum below the context just answered', () => {
  // RTX 4090과 Qwen 3.6 35B-A3B Q4_K_M: 8K에서 빠듯하게 들어가는데 "여유 있는" 최대 문맥은 0이라, 최대 문맥 줄이 아예 없었다
  const tight = json('Qwen 3.6 35B-A3B', '--gpu', 'RTX 4090');
  assert.deepEqual([tight.verdict, tight.exit], ['tight', 0]);
  assert.ok(tight.maxContext < 8192 && tight.maxContextTight >= 8192, JSON.stringify(tight));
  assert.match(cli('Qwen 3.6 35B-A3B', '--gpu', 'RTX 4090').stdout, /max context at this quant: ~32K tokens at most/);
  assert.match(cli('Granite-4.2-30B', '--gpu', 'RTX 4090', '--quant', 'Q5_K_M').stdout, /max context at this quant: ~4K tokens with room to spare, ~9K at most/);
  // 둘이 같으면(모델의 한계) 숫자 하나만 말한다
  const roomy = cli('Llama-3.1-8B-Instruct', '--gpu', 'RTX 5090');
  assert.match(roomy.stdout, /max context at this quant: ~\d+K tokens\n/);
  const top = json('--top', '--gpu', 'RTX 4090');
  for (const f of top.fits) assert.ok(f.maxContextTight >= Math.max(f.maxContext, f.verdict === 'tight' ? 8192 : 0), f.model);
  assert.match(cli('--top', '--gpu', 'RTX 4090', '--quant', 'Q4_K_M').stdout, /Qwen 3\.6 35B-A3B .*△ .*max ctx ~32K tokens at most/);
});

test('--top with --system-ram lists what runs with experts in RAM, and says so', () => {
  const alone = json('--top', '--gpu', 'RTX 4060');
  const both = json('--top', '--gpu', 'RTX 4060', '--system-ram', '32');
  const onCard = both.fits.filter((f) => !f.runsWithSystemRam);
  assert.deepEqual(onCard, alone.fits); // 카드에 들어가는 모델의 답은 그대로다
  const names = both.fits.filter((f) => f.runsWithSystemRam);
  assert.ok(names.length >= 10, String(names.length));
  assert.equal(both.systemRamGB, 32);
  const qwen = names.find((f) => f.model === 'Qwen 3.6 35B-A3B');
  assert.equal(qwen.quant, 'Q4_K_M');
  const card = gpuDevice(GPUS.find((g) => g.name === 'RTX 4060'), 'windows-display');
  const plan = simulateOffload(LOCAL_MODELS.find((m) => m.name === qwen.model), card, 8192, { weightBpw: 4.8944, kvBits: 16 }, { systemRamGB: 32 });
  assert.deepEqual([qwen.verdict, qwen.offload.verdict, qwen.offload.cpuMoe, qwen.offload.ramNeededGB], ['no', 'yes', plan.cpuMoe, +plan.ramNeededGB.toFixed(2)]);
  const text = cli('--top', '--gpu', 'RTX 4060', '--system-ram', '32').stdout;
  assert.match(text, /What fits RTX 4060 \(8GB\) \+ 32 GB of RAM @ 8K tokens/);
  assert.match(text, /Qwen 3\.6 35B-A3B +35B +Q4_K_M +✓ [\d.]+\/8 GB \+ [\d.]+\/32 GB of RAM/);
  assert.match(text, /llama\.cpp --n-cpu-moe.*slower/i);
  // 카드 한 장짜리 답이 아니면(맥) 거부하는 것은 그대로다
  assert.equal(cli('--top', '--mac', '64', '--system-ram', '32').status, 2);
});

test('an answer that needs system RAM does not hand out a receipt that says it does not fit', () => {
  const args = ['Qwen 3.6 35B-A3B', '--gpu', 'RTX 4060'];
  const runs = cli(...args, '--system-ram', '32');
  assert.equal(runs.status, 0);
  assert.doesNotMatch(runs.stdout, /fitllm\.run\/r\//);
  assert.match(runs.stdout, /receipt: n\/a — .*card alone/);
  assert.match(cli(...args).stdout, /receipt: https:\/\/fitllm\.run\/r\//);
  assert.match(cli('Gemma 4 e4b', '--gpu', 'RTX 4060', '--system-ram', '32').stdout, /receipt: https:\/\/fitllm\.run\/r\//); // 카드만으로 들어간다
  assert.deepEqual([json(...args, '--system-ram', '32').runsWithSystemRam, json(...args, '--system-ram', '16').runsWithSystemRam], [true, false]);
  assert.ok(!('runsWithSystemRam' in json(...args)));
});

// 붙여넣은 MoE GGUF. 층별 크기는 파일 머리글(11~17 MB)에 있고 --system-ram을 줄 때만 읽는다 — 읽지 않은 답은 상한이다.
const pasted = (() => {
  const id = 'ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF';
  const listing = { sha: 'e'.repeat(40), id, tags: ['base_model:quantized:mistralai/NemoChonk-Nano-95B-A7B-Preview'], siblings: [{ rfilename: 'NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf', size: Math.round(49.7 * GIB) }] };
  const stub = `data:text/javascript,${encodeURIComponent(`globalThis.fetch = async (url) => new URL(url).pathname.startsWith('/api/models/') ? Response.json(${JSON.stringify(listing)}) : new Response('', { status: 503 });`)}`;
  return (...args) => spawnSync(process.execPath, ['--import', stub, CLI, id, ...args], { encoding: 'utf8' });
})();

test('a pasted file whose layer sizes were not read is not told that system RAM does not help', () => {
  const alone = pasted('--gpu', 'RTX 4070');
  assert.equal(alone.status, 1, alone.stderr);
  assert.doesNotMatch(alone.stdout, /system RAM does not help/);
  assert.match(alone.stdout, /→ .*--system-ram <GB>/);
  const unread = pasted('--gpu', 'RTX 4070', '--system-ram', '64');
  assert.equal(unread.status, 1, unread.stderr);
  assert.match(unread.stdout, /could not be read, so .*upper bound/);
  assert.doesNotMatch(unread.stdout, /system RAM does not help/);
  const big = pasted('--gpu', 'RTX 4090');
  assert.match(big.stdout, /→ it runs in a PC with 64 GB of system RAM/); // 상한으로도 도는 것은 그대로 말한다
  assert.match(big.stdout, /--system-ram 64/);
  assert.equal(JSON.parse(pasted('--gpu', 'RTX 4090', '--json').stdout).offload.upperBound, true);
  assert.ok(!('upperBound' in json('Qwen 3.6 35B-A3B', '--gpu', 'RTX 4060').offload));
});
