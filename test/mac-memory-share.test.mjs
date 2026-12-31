// 맥에서 macOS 몫으로 얼마를 빼나. 정답지 = macOS가 그래픽에 내주는 한도(공개 로그)와 작은 맥에서 실제로 돈 기록(fixtures/mac-graphics-limit-2026-12-31.json).
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { LOCAL_MODELS, MACBOOK_RAM_GROUPS, appleDevice, calcMaxContext, macGraphicsLimitGB, simulate, simulateStack } from '../engine.js';

const { macos15, macos26, runs, failedWithoutSize } = JSON.parse(readFileSync(new URL('./fixtures/mac-graphics-limit-2026-12-31.json', import.meta.url), 'utf8'));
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

test('"fits" stays inside what macOS hands to graphics by default, however large the Mac is', () => {
  for (let ram = 4; ram <= 1024; ram += 1) assert.ok(largestFit(ram) + 1 <= macGraphicsLimitGB(ram) + 1e-9, `${ram} GB: ${largestFit(ram)} vs ${macGraphicsLimitGB(ram)}`);
  for (let ram = 5; ram <= 1024; ram += 1) assert.ok(largestFit(ram) >= largestFit(ram - 1) - 1e-9, `${ram} GB: no less room than on a smaller one`);
  for (const ram of [8, 16, 24, 32, 64, 128]) assert.equal(appleDevice(ram).headroomRatio, 0.2, `${ram} GB keeps the 20%`);
  // 400 GiB: 20%는 남지만 옛 macOS의 기본 한도(384 GiB)를 넘는다 → 빠듯함 + 한도를 올리는 설정
  const large = at('GLM-5.2', 512, 4);
  assert.ok(large.used - large.reserve > 384 && large.free > 512 * 0.2);
  assert.equal(large.verdict, 'tight');
  assert.equal(noted(large), true);
  assert.equal(simulateStack([{ model: row('GLM-5.2'), ctx: 8192, weightBpw: 4, kvBits: 16 }], 512).verdict, 'tight');
  // 가장 긴 '넉넉' 문맥도 같은 선을 쓴다
  for (const [name, ram, bits] of [['GLM-5.2', 512, 4], ['Hy3', 256, 4], ['gpt-oss-120b', 192, 8]]) {
    const longest = calcMaxContext(row(name), ram, { weightBpw: bits, kvBits: 16 });
    if (longest > 0) assert.equal(at(name, ram, bits, longest).verdict, 'yes', `${name} ${ram}`);
    if (longest > 0 && longest < row(name).maxContext) assert.notEqual(at(name, ram, bits, longest + 256).verdict, 'yes', `${name} ${ram}`);
  }
});

test('a "won\'t fit" that macOS 26 would allow says so', () => {
  const NEWER = 'macos-26-graphics-limit';
  const says = (s) => (s.structuralAssumptions || []).some((a) => a.id === NEWER);
  // 16GB M1 Pro에서 실제로 돌았다(11.23 GiB) — 우리는 옛 macOS 기준이라 "안 들어감"
  const run = at('gpt-oss-20b', 16, 4, 2288);
  assert.equal(run.verdict, 'no');
  assert.equal(says(run), true);
  assert.equal(says(at('Llama-3.1-8B-Instruct', 8, 4)), false); // 8GB는 macOS 26에서도 그대로
  assert.equal(says(at('Gemma 4 31b', 16, 4)), false); // 새 한도로도 안 된다
  assert.equal(says(at('gpt-oss-20b', 18, 4)), false); // 이미 "빠듯함"
  for (const { ramGB, limitMB } of macos26) for (const m of LOCAL_MODELS) for (const bits of [4, 8]) {
    const s = simulate(m, ramGB, 8192, { weightBpw: bits, kvBits: 16 });
    const inside = s.verdict === 'no' && ramGB >= 16 && ramGB <= 24 && s.used - s.reserve <= limitMB * 1e6 / GiB - 0.01; // 우리가 옛 한도로 세는 크기에서만
    if (inside) assert.ok(says(s), `${m.name} ${ramGB}`);
    if (says(s)) assert.ok(s.verdict === 'no' && ramGB >= 16 && ramGB <= 24 && s.used - s.reserve <= limitMB * 1e6 / GiB + 0.01, `${m.name} ${ramGB}`);
  }
  assert.equal(says(simulateStack([{ model: row('gpt-oss-20b'), ctx: 2288, weightBpw: 4, kvBits: 16 }], 16)), true);
  // 문장 속 "여덟 번 가운데 여섯 번"은 저장한 기록 그대로다
  const between = runs.filter((r) => parseInt(r.macOS, 10) >= 26 && r.graphicsGiB > usable(r.ramGB) && r.graphicsGiB <= macos26.find((x) => x.ramGB === r.ramGB).limitMB * 1e6 / GiB);
  assert.deepEqual([between.length, between.filter((r) => r.ok).length], [8, 6]);
  assert.match(run.structuralAssumptions.find((a) => a.id === NEWER).statement, /of eight public runs in that range, six worked/);
  const out = cli('gpt-oss-20b', '--mac', '16', '--quant', '4', '--ctx', '2288');
  assert.equal(out.code, 1);
  assert.match(out.out, /premise \[macos-26-graphics-limit\]: .*macOS 26/);
});

test('more memory never means less room, at any size a caller may ask about', () => {
  for (let ram = 4.5; ram <= 520; ram += 0.5) assert.ok(usable(ram) >= usable(ram - 0.5) - 1e-9, `${ram} GB`);
});

// 한도 옆에서 돈 기록과 멈춘 기록 24건(8–24 GB, 제보 15곳). 크기를 적은 제보 가운데 우리에게 불리한 것도 모두 있다 — 판정 경계가 어디 놓여야 하는지의 근거
const largestFit = (ram) => ram * (1 - appleDevice(ram).headroomRatio) - appleDevice(ram).reserveGB; // 이보다 크면 "들어갑니다"라고 하지 않는다
const asked = ({ ramGB, ask }) => simulate(row(ask.model), ramGB, ask.ctx, { weightBpw: ask.weightBpw, kvBits: ask.kvBits }); // 카탈로그에 있는 모델이면 엔진에 같은 질문을 한다

test('no run that failed on a small Mac would have been called "fits", or come close', () => {
  const failed = runs.filter((r) => !r.ok);
  assert.ok(failed.length === 10 && new Set(failed.map((r) => r.ramGB)).size === 4, `${failed.length}`);
  for (const { ramGB, graphicsGiB, what } of failed) assert.ok(graphicsGiB > largestFit(ramGB) + 2, `${ramGB} GB, ${what}: ${graphicsGiB} vs ${largestFit(ramGB).toFixed(2)}`);
  const answered = failed.filter((r) => r.ask);
  assert.ok(answered.length >= 4);
  for (const r of answered) assert.notEqual(asked(r).verdict, 'yes', `${r.ramGB} GB, ${r.what}`);
  // 크기를 적지 않은 실패도 숨기지 않는다 — 그 가운데 하나는 우리가 "들어갑니다"라고 하는 모델이다(CORRECTIONS.md에 적는다)
  assert.equal(failedWithoutSize.length, 3);
  assert.equal(at('Qwen3-0.6B', 8, 4, 256).verdict, 'yes');
});

test('what people ran on small Macs is not answered "won\'t fit", unless it needed the extra room of macOS 26', () => {
  const worked = runs.filter((r) => r.ok);
  assert.equal(worked.length, 14);
  for (const { ramGB, macOS, graphicsGiB, what } of worked) {
    assert.ok(graphicsGiB <= usable(ramGB) || (parseInt(macOS, 10) >= 26 && graphicsGiB > macGraphicsLimitGB(ramGB)), `${ramGB} GB, ${what}: ${graphicsGiB} > ${usable(ramGB)}`);
  }
  for (const r of worked.filter((x) => x.ask && !(parseInt(x.macOS, 10) >= 26))) assert.notEqual(asked(r).verdict, 'no', `${r.ramGB} GB, ${r.what}`);
  // 돌아간 14건 가운데 "안 들어감"이라고 하는 것: 2.25.0까지의 몫(9 GB)이면 9건, 지금은 6건(모두 macOS 26이 더 내준 몫을 쓴 실행)
  assert.deepEqual([worked.filter((r) => r.graphicsGiB > r.ramGB - 9).length, worked.filter((r) => r.graphicsGiB > usable(r.ramGB)).length], [9, 6]);
});

test('every run names its public report', () => {
  for (const r of runs) assert.match(r.source, /^https:\/\/github\.com\/[^/]+\/[^/]+\/(issues|pull|blob)\//);
  assert.equal(new Set(runs.map((r) => r.source.split('#')[0])).size, 15);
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
  assert.match(cli('gpt-oss-20b', '--mac', '16', '--quant', '4').out, /→ An 18GB\+ Mac would fit\./);
  assert.match(cli('gpt-oss-20b', '--mac', '18', '--quant', '4').out, /premise \[macos-graphics-memory-limit\]: .*sudo sysctl iogpu\.wired_limit_mb=N/);
});
