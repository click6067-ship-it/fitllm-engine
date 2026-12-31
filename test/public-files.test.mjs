// 이름만 물었을 때 어느 파일로 답하나. 같은 Q4_K_M이라도 배포자마다 크기가 다르다(Qwen3.8 27B: 15.4–18.1 GiB).
// 2.25.0까지는 가장 큰 공개 파일로 셌다 — RTX 4090에서 19.8 GiB로 돌던 Qwen3.8 27B 64K를 "빠듯", 그보다 긴 문맥을 "안 맞음"이라고 했다.
// 2.26.0부터는 가장 많이 받는 파일로 세고, 같은 이름의 더 큰 파일이면 들어가지 않을 때 "넉넉"을 "빠듯"으로 낮추고 그 파일을 알려 준다.
// 정답지 = Hugging Face(30일 내려받은 수 · 파일 목록, 리비전 고정)와 Ollama 목록에서 읽은 공개 파일 전부, 파일 머리글의 입력 단어표 · 낱말 표 크기.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import {
  GPUS, GPU_QUANTS, LOCAL_MODELS, appleDevice, calcMaxContext, calcParamMemory, gpuDevice, modelFromHfRepo, ollamaFile, parseHfConfig, releasedWeights, simulate, simulateOffload, simulateStack, suggestFix, suggestFixGpu,
} from '../engine.js';
import { ollamaFiles, publicGguf, ramSplits } from '../scripts/public-gguf.mjs';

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

test('engine.js의 세 표는 정답지에서 만든 그대로다(node scripts/public-gguf.mjs)', () => {
  const stored = (field) => Object.fromEntries(LOCAL_MODELS.filter((m) => m[field]).map((m) => [m.name, m[field]]));
  const layers = read('./fixtures/gguf-expert-layers-2026-12-31.json');
  assert.deepEqual(stored('ggufFiles'), publicGguf(FIX));
  assert.deepEqual(stored('ggufRamSplit'), ramSplits(layers, publicGguf(FIX)));
  assert.deepEqual(stored('ollama'), ollamaFiles(FIX, layers));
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

test('1% 넘게 작은 파일도 하나는 적는다 — 여유가 몇백 MB일 때 단계를 낮추는 대신 그 파일을 권한다', () => {
  // 3%일 때는 RTX 4090과 Qwen 3.6 27B Q5_K_M 64K에서 23.86/24로 들어가는 mradermacher 파일을 두고 Q4로 낮추라고 했다
  const ratio = (f, counted) => Math.min(f.size / counted.size, f.onCard / counted.onCard);
  for (const x of files) {
    const counted = usualOf(x);
    if (!counted) continue;
    const best = x.list.reduce((a, b) => (ratio(b, counted) < ratio(a, counted) ? b : a));
    const { smallest } = byName(x.name).ggufFiles[x.tier];
    assert.equal(smallest?.[0], ratio(best, counted) < 0.99 ? best.repo : undefined, `${x.name} ${x.tier}`);
  }
  const fix = suggestFixGpu(byName('Qwen 3.6 27B'), card('RTX 4090'), 65536, q('Q5_K_M'), (ko, en) => en);
  assert.deepEqual([fix.kind, fix.repo, fix.tier], ['file', 'mradermacher/Qwen3.6-27B-i1-GGUF', 'Q5_K_M']);
});

test('맥에서 GGUF로 물어도 같은 단계의 더 작은 파일부터 권한다 — 맥은 파일을 통째로 올린다', () => {
  const fix = suggestFix(byName('Qwen4-35B-A3B'), 64, 8192, q('Q8_0'), (ko, en) => en);
  assert.deepEqual([fix.kind, fix.repo, fix.tier], ['file', 'ggml-org/Qwen4-35B-A3B-GGUF', 'Q8_0']);
  let seen = 0;
  for (const { m, tier, smallest } of spreads.filter((x) => x.smallest)) {
    for (const ram of [16, 24, 32, 48, 64, 128]) {
      const s = simulate(m, ram, 8192, q(tier));
      if (s.verdict !== 'no' || !s.publicFiles.smallest.fits) continue;
      assert.deepEqual([suggestFix(m, ram, 8192, q(tier)).kind, suggestFix(m, ram, 8192, q(tier)).repo], ['file', smallest[0]], `${m.name} ${tier} ${ram}`);
      seen++;
    }
  }
  assert.ok(seen > 0);
});

test('Ollama로 물으면 Ollama의 파일이다 — 크기를 읽은 24개는 형식도 바이트도 그대로 답한다', () => {
  assert.equal(Object.keys(FIX.ollama).length, 24);
  for (const m of LOCAL_MODELS) assert.equal(ollamaFile(m) !== null, m.name in FIX.ollama, m.name);
  for (const [name, [tag, format, size, table, lookup, encoder, draft]] of Object.entries(FIX.ollama)) {
    const { model, tier, label } = ollamaFile(byName(name));
    // Ollama는 Laguna S 2.1을 Q8_0이라고 적지만 96.0 GB는 118B의 8비트(125 GB)일 수 없다 — 머리글도 poolside의 Q4_K_M과 같다(앞 39층 4비트 · 끝 8층 16비트)
    assert.equal(label, name === 'Laguna S 2.1' ? 'Q4_K_M' : format, name);
    const s = simulate(model, card('RTX 4090'), 8192, q(tier));
    assert.deepEqual([s.publicFiles.counted, s.publicFiles.largest], [{ repo: `ollama.com/library/${tag}`, sizeGB: size / GiB }, undefined], name);
    // 이미지 인코더와 초안 모델도 함께 올라간다
    assert.deepEqual((model.alsoLoaded ?? []).map((f) => [f.what, f.bytes]), [['image encoder', encoder], ['draft model', draft]].filter(([, n]) => n), name);
    assert.deepEqual([card('RTX 4090'), SPARK].map((device) => Math.round(bytes(model, tier, device))), [size - table - lookup + encoder + draft, size + encoder + draft], name);
    assert.equal(ollamaFile(byName(name), format).label, name === 'Laguna S 2.1' ? null : format, name); // 그 형식을 말해도 같은 파일
    if (byName(name).nativeFp4Params) continue;
    const other = ollamaFile(byName(name), tier === 'Q8_0' ? 'Q4_K_M' : 'Q8_0'); // 다른 단계의 크기는 읽지 않았다 — 인코더와 초안은 어느 단계에나 있다
    assert.deepEqual([other.tier, other.label, other.model.alsoLoaded], [null, null, model.alsoLoaded], name);
  }
  assert.equal(ollamaFile(byName('gpt-oss-20b'), 'Q8_0').label, 'MXFP4'); // 4비트로 출시된 모델은 어느 단계로 불러도 그 파일이다
  // 더 작은 공개 파일이면 들어갈 때는 그것을 권한다
  const glm = ollamaFile(byName('GLM-4.7-Flash'), null);
  const fix = suggestFixGpu(glm.model, card('RTX 4090'), 90112, q('Q4_K_M'), (ko, en) => en);
  assert.deepEqual([fix.kind, fix.repo], ['file', 'unsloth/GLM-4.7-Flash-GGUF']);
});

test('붙여넣은 파일의 머리글을 못 읽었을 때: 어느 공개 파일이든 카드에 올라가는 몫을 실제보다 작게 세지 않는다', () => {
  // ggml-org의 Qwen4-35B-A3B Q8_0은 낱말 표를 4비트로 둔다(10.7 GiB). 다른 배포자의 8비트 표(20.3 GiB)를 빼서 37.2 GB를 27.7이라고 했다
  let tables = 0;
  for (const [name, tiers] of Object.entries(FIX.files)) {
    for (const [tier, list] of Object.entries(tiers)) {
      for (const [repo, size, table, lookup] of list) {
        const pasted = { ...byName(name), builds: { kind: 'gguf', files: { [tier]: { bytes: size } } } };
        assert.ok(Math.round(bytes(pasted, tier, card('RTX 4090'))) >= size - table - lookup, `${name} ${tier} ${repo}`);
        if (lookup) tables++;
      }
    }
  }
  assert.ok(tables > 60, `${tables}`);
});

test('목록에 있는 파일을 붙여넣으면 머리글을 못 읽어도 이름으로 물은 답과 같다 — 표도, 층마다의 크기도', () => {
  let seen = 0;
  for (const { m, tier, ...listed } of spreads) {
    for (const [kind, file] of Object.entries(listed)) {
      if (kind === 'ollama' || !file) continue;
      const model = modelFromHfRepo({ id: file[0], builds: { kind: 'gguf', baseId: m.aliases[0], files: { [tier]: { bytes: file[1], names: [] } } } });
      const alone = { ...m, ggufFiles: { [tier]: { counted: file } }, ggufRamSplit: { [tier]: { counted: m.ggufRamSplit?.[tier]?.[kind] } } };
      for (const gpu of ['RTX 3080 10GB', 'RTX 4090']) {
        assert.equal(simulate(model, card(gpu), 32768, q(tier)).used, simulate(alone, card(gpu), 32768, q(tier)).used, `${m.name} ${tier} ${file[0]}`);
        if (!m.experts || !m.ggufRamSplit?.[tier]?.[kind]) continue;
        const [a, b] = [model, alone].map((x) => simulateOffload(x, card(gpu), 32768, q(tier), { systemRamGB: 128 }));
        assert.deepEqual([a?.verdict, a?.layers, a?.cardUsedGB, a?.ramNeededGB, a?.upperBound], [b?.verdict, b?.layers, b?.cardUsedGB, b?.ramNeededGB, undefined], `${m.name} ${tier} ${file[0]} ${gpu}`);
        seen++;
      }
    }
  }
  assert.ok(seen > 100, `${seen}`);
});

test('공식 저장소의 config로 읽어도 카드 + RAM 답은 목록의 행과 같다', () => {
  const m = byName('GLM-4.7-Flash');
  const { parameters } = m.ggufFileSource;
  const { revision, ...experts } = read('./fixtures/moe-configs-2026-12-31.json').configs[m.aliases[0]];
  const total = Object.values(parameters).reduce((a, b) => a + b, 0);
  const [{ bytes: size }] = Object.values(releasedWeights(m).builds.files);
  const parsed = parseHfConfig(m.aliases[0], { ...m.ggufFileSource.config, kv_lora_rank: m.mlaKvLoraRank, qk_rope_head_dim: m.mlaRopeDim, ...experts }, size, { revision, safetensorsParameters: parameters, safetensorsTotal: total });
  for (const systemRamGB of [16, 24, 32]) {
    const [a, b] = [parsed, m].map((x) => simulateOffload(x, card('RTX 4060'), 8192, q('Q4_K_M'), { systemRamGB }));
    assert.deepEqual([a.verdict, a.layers, a.ramNeededGB, a.upperBound], [b.verdict, b.layers, b.ramNeededGB, undefined], `${systemRamGB} GB`);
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
