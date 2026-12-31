// 이름만 물었을 때 어느 파일로 답하나. 같은 Q4_K_M이라도 배포자마다 크기가 다르다(Qwen3.8 27B: 15.4–18.1 GiB).
// 2.25.0까지는 가장 큰 공개 파일로 셌다 — RTX 4090에서 19.8 GiB로 돌던 Qwen3.8 27B 64K를 "빠듯", 그보다 긴 문맥을 "안 맞음"이라고 했다.
// 2.26.0부터는 가장 많이 받는 파일로 세고, 같은 이름의 더 큰 파일이면 들어가지 않을 때 "넉넉"을 "빠듯"으로 낮추고 그 파일을 알려 준다.
// 정답지 = Hugging Face(30일 내려받은 수 · 파일 목록, 리비전 고정)와 Ollama 목록에서 읽은 공개 파일 전부, 파일 머리글의 입력 단어표 · 낱말 표 크기.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import {
  GPUS, GPU_QUANTS, LOCAL_MODELS, appleDevice, calcMaxContext, calcParamMemory, gpuDevice, parseHfConfig, simulate, simulateOffload, simulateStack, suggestFixGpu,
} from '../engine.js';
import { publicGguf, ramSplits } from '../scripts/public-gguf.mjs';

const GiB = 1024 ** 3;
const read = (path) => JSON.parse(readFileSync(new URL(path, import.meta.url), 'utf8'));
const FIX = read('./fixtures/gguf-public-files-2026-12-31.json');
const byName = (name) => LOCAL_MODELS.find((m) => m.name === name);
const card = (name, env) => gpuDevice(GPUS.find((g) => g.name === name), env);
const bpw = (tier) => GPU_QUANTS.find((q) => q.tier === tier).bpw;
const q = (tier, kvBits = 16) => ({ weightBpw: bpw(tier), kvBits });
const SPARK = card('DGX Spark 128GB'); // 통합 메모리 한 대 — 가중치에 얹는 몫도 카드 밖에 두는 텐서도 없다: calcParamMemory = 파일 바이트
const bytes = (m, tier, device = SPARK) => calcParamMemory(m, bpw(tier), device).totalGB * GiB;
// 픽스처의 파일 = [저장소, 파일 바이트, 입력 단어표, 낱말 표(per_layer_token_embd), 30일 내려받은 수(Ollama 목록은 null)]. 두 표는 카드 밖에 있는 몫이고, 출력층이 따로 없는 파일의 입력 단어표는 0이다
const files = Object.entries(FIX.files).flatMap(([name, tiers]) => Object.entries(tiers).map(([tier, list]) => ({
  name, tier, list: list.map(([repo, size, table, lookup, downloads]) => ({ repo, size, onCard: size - table - lookup, downloads })),
})));
const usualOf = ({ name, list }) => (FIX.released[name] // 4비트로 출시된 모델은 출시 형식 그대로의 파일
  ? list.find((f) => f.repo === FIX.released[name])
  : list.filter((f) => f.downloads !== null).reduce((a, b) => (a && a.downloads >= b.downloads ? a : b), null));
const spreads = LOCAL_MODELS.flatMap((m) => Object.entries(m.ggufFiles || {}).map(([tier, listed]) => ({ m, tier, ...listed })));

test('정답지: 공개 GGUF가 있는 모든 행을 덮고, 저장소마다 리비전이 있다', () => {
  assert.deepEqual([...Object.keys(FIX.files), ...Object.keys(FIX.withoutFiles)].sort(), LOCAL_MODELS.map((m) => m.name).sort());
  for (const { name, tier, list } of files) {
    for (const f of list) {
      assert.match(FIX.revisions[f.repo] ?? '', f.repo.startsWith('ollama.com/') ? /^sha256:[0-9a-f]{64}$/ : /^[0-9a-f]{40}$/, `${name} ${tier} ${f.repo}`);
      assert.ok(Number.isSafeInteger(f.size) && f.onCard > 0 && f.onCard <= f.size, `${name} ${tier} ${f.repo}`);
    }
  }
});

test('engine.js의 두 표는 정답지에서 만든 그대로다(node scripts/public-gguf.mjs)', () => {
  const stored = (field) => Object.fromEntries(LOCAL_MODELS.filter((m) => m[field]).map((m) => [m.name, m[field]]));
  assert.deepEqual(stored('ggufFiles'), publicGguf(FIX));
  assert.deepEqual(stored('ggufRamSplit'), ramSplits(read('./fixtures/gguf-expert-layers-2026-12-31.json'), publicGguf(FIX)));
});

test('이름으로 물으면 가장 많이 받는 파일의 바이트로 센다 — 카드 한 장에서는 그 파일에서 카드에 올라가는 몫으로', () => {
  let checked = 0;
  for (const x of files) {
    const usual = usualOf(x);
    if (!usual) continue; // 그 단계의 파일이 Ollama 목록에만 있다
    assert.equal(Math.round(bytes(byName(x.name), x.tier)), usual.size, `${x.name} ${x.tier} ${usual.repo}`);
    assert.equal(Math.round(bytes(byName(x.name), x.tier, card('RTX 4090'))), usual.onCard, `${x.name} ${x.tier} ${usual.repo} on the card`);
    checked++;
  }
  assert.ok(checked > 180, `${checked}`);
});

test('3% 넘게 큰 파일은 하나도 빠뜨리지 않고 적는다 — 파일 전체로도, 카드에 올라가는 몫으로도', () => {
  const onCard = ([, size, table = 0, lookup = 0]) => size - table - lookup;
  for (const { name, tier, list } of files) {
    const { counted, largest = counted } = byName(name).ggufFiles[tier];
    for (const f of list) {
      assert.ok(f.size <= Math.max(counted[1], largest[1]) * 1.03, `${name} ${tier} ${f.repo}`);
      assert.ok(f.onCard <= Math.max(onCard(counted), onCard(largest)) * 1.03, `${name} ${tier} ${f.repo} on the card`);
    }
  }
});

test('같은 이름의 더 큰 공개 파일이면 들어가지 않을 때 "넉넉"이라고 하지 않는다', () => {
  let lowered = 0;
  for (const { name, tier, list } of files) {
    const m = byName(name);
    for (const gpu of ['RTX 3060 12GB', 'RTX 4060 Ti 16GB', 'RTX 4090', 'RTX 5090', 'RTX PRO 6000 Blackwell', 'DGX Spark 128GB']) {
      const device = card(gpu);
      for (const ctx of [8192, 32768, 131072]) {
        const s = simulate(m, device, ctx, q(tier));
        if (s.verdict !== 'yes') continue;
        for (const f of list) {
          const need = s.used - s.param + (gpu.startsWith('DGX') ? f.size : f.onCard) / GiB;
          assert.ok(need <= s.memoryGB, `${name} ${tier} ${gpu} ${ctx}: "fits", but ${f.repo} needs ${need.toFixed(2)} of ${s.memoryGB}`);
        }
      }
      const s = simulate(m, device, 8192, q(tier));
      if (s.verdict === 'tight' && s.free >= s.memoryGB * device.headroomRatio) lowered++;
    }
  }
  assert.ok(lowered > 0, 'the rule never applied');
});

test('손계산: Qwen3.8 27B Q4_K_M — 세는 파일 unsloth, 가장 큰 파일 ggml-org', () => {
  const m = byName('Qwen 3.8 27B');
  const [usual, largest] = ['unsloth/Qwen3.8-27B-GGUF', 'ggml-org/Qwen3.8-27B-GGUF'].map((repo) => FIX.files[m.name].Q4_K_M.find((f) => f[0] === repo));
  assert.equal(bytes(m, 'Q4_K_M'), usual[1]);
  const s = simulate(m, card('RTX 4090'), 32768, q('Q4_K_M'));
  assert.deepEqual(s.publicFiles.counted, { repo: usual[0], sizeGB: usual[1] / GiB });
  assert.equal(s.publicFiles.largest.repo, largest[0]);
  assert.equal(s.publicFiles.largest.sizeGB, largest[1] / GiB);
  // 카드에서 더 드는 몫 = 큰 파일에서 입력 단어표를 뺀 것 − 우리가 센 가중치
  assert.ok(Math.abs(s.publicFiles.largest.usedGB - (s.used - s.param + (largest[1] - largest[2]) / GiB)) < 1e-9);
  assert.equal(s.publicFiles.largest.fits, s.publicFiles.largest.usedGB <= 24);
});

test('여유 문맥도 같은 규칙이다 — 그 길이에서는 큰 파일도 들어가고, 한 토큰 더 길면 "넉넉"이 아니다', () => {
  let seen = 0;
  for (const { m, tier, largest } of spreads) {
    if (!largest) continue;
    for (const gpu of ['RTX 4060 Ti 16GB', 'RTX 4090', 'RTX 5090']) {
      const device = card(gpu);
      const longest = calcMaxContext(m, device, q(tier));
      if (!longest || longest >= m.maxContext) continue;
      const [at, over] = [longest, longest + 1].map((ctx) => simulate(m, device, ctx, q(tier)));
      assert.equal(at.verdict, 'yes', `${m.name} ${tier} ${gpu} ${longest}`);
      assert.ok(at.publicFiles.largest.fits);
      assert.notEqual(over.verdict, 'yes', `${m.name} ${tier} ${gpu} ${longest + 1}`);
      seen++;
    }
  }
  assert.ok(seen > 10, `${seen}`);
});

test('들어가지 않을 때 같은 단계의 더 작은 공개 파일이 들어가면 그것부터 권한다', () => {
  let seen = 0;
  for (const { m, tier, smallest } of spreads) {
    if (!smallest) continue;
    for (const gpu of ['RTX 3060 12GB', 'RTX 4060 Ti 16GB', 'RTX 4090', 'RTX 5090']) {
      for (const ctx of [8192, 32768, 65536]) {
        const s = simulate(m, card(gpu), ctx, q(tier));
        if (s.verdict !== 'no' || !s.publicFiles.smallest.fits) continue;
        const fix = suggestFixGpu(m, card(gpu), ctx, q(tier), (ko, en) => en);
        assert.equal(fix.kind, 'file', `${m.name} ${tier} ${gpu} ${ctx}`);
        assert.equal(fix.repo, smallest[0]);
        assert.ok(fix.text.includes(smallest[0]) && fix.text.includes(tier), fix.text);
        seen++;
      }
    }
  }
  assert.ok(seen > 0, 'no such case');
});

test('붙여넣은 저장소는 파일이 정해져 있다 — 다른 배포자의 파일로 판정을 바꾸지 않는다', () => {
  const m = byName('Qwen 3.8 27B');
  const pasted = { ...m, builds: { kind: 'gguf', files: { Q4_K_M: { bytes: bytes(m, 'Q4_K_M'), names: [] } } } };
  const s = simulate(pasted, card('RTX 4090'), 65536, q('Q4_K_M'));
  assert.equal(s.publicFiles, undefined);
  assert.equal(s.headroom, 24 * 0.05);
});

test('두 모델을 함께 올릴 때도 더 큰 파일이면 넘치는지 본다', () => {
  const m = byName('Qwen 3.8 27B');
  const device = card('RTX 5090');
  const pair = simulateStack([{ model: m, ctx: 32768, ...q('Q4_K_M') }, { model: byName('Llama-3.2-1B-Instruct'), ctx: 8192, ...q('Q4_K_M') }], device);
  const alone = simulate(m, device, 32768, q('Q4_K_M'));
  assert.ok(pair.headroom >= alone.publicFiles.largest.usedGB - alone.used - 1e-9);
});

test('카드 + RAM 답은 세는 파일의 배치이고, 이름이 같은 가장 큰 파일의 배치를 따로 붙인다', () => {
  let seen = 0;
  for (const { m, tier, largest } of spreads) {
    if (!largest || !m.experts) continue;
    const only = (kind) => ({ ...m, ggufFiles: { [tier]: { counted: m.ggufFiles[tier][kind] } }, ggufRamSplit: { [tier]: { counted: m.ggufRamSplit[tier][kind] } } });
    const ask = (model) => simulateOffload(model, card('RTX 3060 12GB'), 32768, q(tier), { systemRamGB: 64 });
    const answer = ask(m);
    if (!answer) continue;
    const { largest: other, ...own } = answer;
    const [counted, big] = [ask(only('counted')), ask(only('largest'))];
    assert.deepEqual({ ...own, model: 0 }, { ...counted, model: 0 }, `${m.name} ${tier}`);
    if (big.ramNeededGB <= counted.ramNeededGB && big.reason !== 'card') { assert.equal(other, undefined, `${m.name} ${tier}`); continue; } // RAM이 더 들지 않으면 할 말이 없다
    assert.equal(other.repo, largest[0]);
    assert.equal(other.sizeGB, largest[1] / GiB);
    assert.deepEqual([other.verdict, other.layers, other.cpuMoe, other.cardUsedGB, other.ramNeededGB], [big.verdict, big.layers, big.cpuMoe, big.cardUsedGB, big.ramNeededGB], `${m.name} ${tier}`);
    seen++;
  }
  assert.ok(seen >= 8, `${seen}`);
});

test('GGUF 단계에만 쓴다 — 맥의 4 · 8 · 16비트(MLX)와 표에 없는 비트는 종래대로 평균으로 센다', () => {
  const m = byName('Qwen 3.8 27B');
  for (const bits of [4, 8, 16]) assert.equal(simulate(m, appleDevice(64), 8192, bits).publicFiles, undefined);
  assert.equal(calcParamMemory(m, 5, SPARK).totalGB, (m.totalParams * 1e9 * 5) / 8 / GiB);
});

test('같은 텐서 목록인 파인튜닝은 크기를 물려받되, 어느 저장소의 파일이라고는 하지 않는다', () => {
  const config = read('./fixtures/Qwen__Qwen3.6-27B.config.json');
  const n = 27781427952;
  const parsed = parseHfConfig('someone/Qwen3.8-27B-finetune', config, n * 2, { revision: 'f'.repeat(40), safetensorsParameters: { BF16: n }, safetensorsTotal: n });
  const rows = ['Qwen 3.6 27B', 'Qwen 3.8 27B'].map(byName);
  for (const { tier } of GPU_QUANTS) assert.ok(bytes(parsed, tier) >= Math.max(...rows.map((m) => bytes(m, tier))) * 0.99, tier);
  const s = simulate(parsed, card('RTX 4090'), 32768, q('Q4_K_M'));
  assert.equal(s.publicFiles.counted.repo, null);
  assert.equal(s.publicFiles.largest.sizeGB, Math.max(...rows.map((m) => m.ggufFiles.Q4_K_M.largest[1])) / GiB);
});

test('명령줄: 어느 파일로 셌는지와 이름이 같은 다른 파일의 크기를 말한다', () => {
  const run = (...args) => spawnSync(process.execPath, [new URL('../bin/fitllm.mjs', import.meta.url).pathname, ...args], { encoding: 'utf8' });
  const text = run('Qwen 3.8 27B', '--gpu', 'RTX 4090', '--ctx', '32768').stdout;
  assert.match(text, /unsloth\/Qwen3\.8-27B-GGUF/);
  assert.match(text, /ggml-org\/Qwen3\.8-27B-GGUF/);
  const json = JSON.parse(run('Qwen 3.8 27B', '--gpu', 'RTX 4090', '--ctx', '32768', '--json').stdout);
  assert.equal(json.publicFiles.counted.repo, 'unsloth/Qwen3.8-27B-GGUF');
  assert.equal(typeof json.publicFiles.largest.fits, 'boolean');
});
