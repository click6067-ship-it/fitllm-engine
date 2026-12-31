// 맥에서 macOS 몫으로 얼마를 빼나. 정답지 = macOS가 그래픽에 내주는 한도(공개 로그)와 작은 맥에서 실제로 돈 기록(fixtures/mac-graphics-limit-2026-12-31.json).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { LOCAL_MODELS, MACBOOK_RAM_GROUPS, appleDevice, macGraphicsLimitGB, simulate, simulateStack } from '../engine.js';

const { macos15, macos26, runs } = JSON.parse(readFileSync(new URL('./fixtures/mac-graphics-limit-2026-12-31.json', import.meta.url), 'utf8'));
const GiB = 1024 ** 3;
const row = (name) => LOCAL_MODELS.find((m) => m.name === name);
const usable = (ram) => ram - appleDevice(ram).reserveGB;
const at = (name, ram, bits, ctx = 8192) => simulate(row(name), ram, ctx, { weightBpw: bits, kvBits: 16 });
const CLI = fileURLToPath(new URL('../bin/fitllm.mjs', import.meta.url));
const cli = (...args) => { const r = spawnSync(process.execPath, [CLI, ...args], { encoding: 'utf8' }); return { code: r.status, out: r.stdout + r.stderr }; };
const NOTE = 'macos-graphics-memory-limit';
const noted = (s) => (s.structuralAssumptions || []).some((a) => a.id === NOTE);

test('the limit macOS sets for graphics is what public logs show: two thirds up to 32 GB, three quarters above', () => {
  for (const { ramGB, limitMB } of macos15) assert.ok(Math.abs(macGraphicsLimitGB(ramGB) - limitMB * 1e6 / GiB) < 0.01, `${ramGB} GB`);
  for (const { ramGB, limitMB } of macos26) assert.ok(limitMB * 1e6 / GiB > macGraphicsLimitGB(ramGB) - 0.01, `${ramGB} GB: macOS 26 hands out no less`);
  for (const { sources } of [...macos15, ...macos26]) assert.equal(new Set(sources).size, sources.length);
});

test('no Mac gives more to macOS than macOS keeps from graphics, plus 1 GB for the program itself', () => {
  for (const ram of new Set(Object.values(MACBOOK_RAM_GROUPS).flat())) {
    assert.ok(appleDevice(ram).reserveGB <= ram - macGraphicsLimitGB(ram) + 1, `${ram} GB: ${appleDevice(ram).reserveGB}`);
  }
});

test('a small Mac is never promised more than macOS hands to graphics, and 1 GB less where macOS 26 adds nothing', () => {
  for (const { ramGB, limitMB } of macos26.filter((r) => r.ramGB <= 24)) {
    assert.ok(usable(ramGB) <= macGraphicsLimitGB(ramGB) + 1e-9, `${ramGB} GB`);
    assert.ok(usable(ramGB) + 1 <= limitMB * 1e6 / GiB + 0.01, `${ramGB} GB on macOS 26`);
  }
});

test('more memory never means less room, at any size a caller may ask about', () => {
  for (let ram = 4.5; ram <= 520; ram += 0.5) assert.ok(usable(ram) >= usable(ram - 0.5) - 1e-9, `${ram} GB`);
});

test('what people ran on small Macs is not answered "won\'t fit"', () => {
  for (const { ramGB, graphicsGiB, what } of runs) assert.ok(graphicsGiB <= usable(ramGB), `${ramGB} GB, ${what}: ${graphicsGiB} > ${usable(ramGB)}`);
});

test('8 GB and 16 GB Macs: small models fit, borderline ones are tight, the rest do not fit', () => {
  assert.equal(at('Llama-3.2-1B-Instruct', 8, 4).verdict, 'yes');
  assert.equal(at('Llama-3.2-3B-Instruct', 8, 4).verdict, 'yes');
  assert.equal(at('Gemma 4 e2b', 8, 4).verdict, 'tight');
  assert.equal(at('Llama-3.1-8B-Instruct', 8, 4).verdict, 'no');
  assert.equal(at('Llama-3.1-8B-Instruct', 16, 4).verdict, 'yes');
  assert.equal(at('Gemma 4 12b', 16, 4).verdict, 'tight');
  assert.equal(at('Llama-3.1-8B-Instruct', 16, 8).verdict, 'tight');
  assert.equal(at('gpt-oss-20b', 16, 4).verdict, 'no');
  assert.equal(at('gpt-oss-20b', 18, 4).verdict, 'tight');
});

test('Macs with 32 GB or more keep the share they had', () => {
  for (const [ram, reserve] of [[32, 8.5], [36, 8.5], [48, 8], [64, 8], [96, 8], [128, 8], [512, 8]]) assert.equal(appleDevice(ram).reserveGB, reserve, `${ram} GB`);
});

test('a run that needs more than macOS hands out by default says how to raise the limit', () => {
  let shown = 0;
  for (const ram of [8, 16, 18, 24, 32, 48, 64, 128, 512]) {
    const limit = macGraphicsLimitGB(ram);
    for (const m of LOCAL_MODELS.filter((x) => x.totalParams)) for (const bits of [4, 8, 16]) {
      const s = simulate(m, ram, 8192, { weightBpw: bits, kvBits: 16 });
      assert.equal(noted(s), s.verdict !== 'no' && s.used - s.reserve + 1 > limit, `${m.name} ${bits}-bit on ${ram} GB: ${(s.used - s.reserve).toFixed(1)} of ${limit}`);
      shown += noted(s);
    }
  }
  assert.ok(shown > 5, `${shown}`);
  // 18GB M3 Pro에서 gpt-oss-20b는 처음에 메모리 부족으로 멈췄다(위 runs) — 답이 그 해결책을 말한다
  assert.equal(noted(at('gpt-oss-20b', 18, 4)), true);
  assert.equal(noted(at('gpt-oss-20b', 24, 4)), false);
});

test('two models together are measured against the same limit', () => {
  const pair = (ram, ...names) => simulateStack(names.map((n) => ({ model: row(n), ctx: 8192, weightBpw: 8, kvBits: 16 })), ram);
  const s = pair(64, 'Qwen 3.8 27B', 'Llama-3.1-8B-Instruct', 'Llama-3.1-8B-Instruct');
  assert.ok(s.verdict !== 'no' && s.used - s.reserve + 1 > 48, `${(s.used - s.reserve).toFixed(1)}`);
  assert.equal(noted(s), true);
  assert.equal(noted(pair(64, 'Llama-3.1-8B-Instruct', 'Llama-3.2-3B-Instruct')), false);
});

test('the command line shows it: an answer for an 8 GB Mac, and the setting where macOS stands in the way', () => {
  const small = cli('Llama-3.2-3B-Instruct', '--mac', '8', '--quant', '4', '--ctx', '4096');
  assert.match(small.out, /^✓ FITS — Llama-3\.2-3B-Instruct on Mac 8GB/m);
  assert.match(small.out, /reserve 3\.7 = /);
  assert.equal(small.code, 0);
  assert.equal(cli('Llama-3.1-8B-Instruct', '--mac', '8', '--quant', '4').code, 1);
  assert.match(cli('gpt-oss-20b', '--mac', '18', '--quant', '4').out, /premise \[macos-graphics-memory-limit\]: .*sudo sysctl iogpu\.wired_limit_mb=N/);
});
