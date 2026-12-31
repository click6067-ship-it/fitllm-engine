import { test } from 'node:test';
import { strict as assert } from 'node:assert';
import { execFileSync, spawnSync } from 'node:child_process';
const BIN = new URL('../bin/fitllm.mjs', import.meta.url).pathname;
const run = (args) => {
  try { return { out: execFileSync(process.execPath, [BIN, ...args], { encoding: 'utf8' }), code: 0 }; }
  catch (e) { return { out: (e.stdout || '') + (e.stderr || ''), code: e.status }; }
};

test('fits case exits 0 with verdict json', () => {
  const { out, code } = run(['gpt-oss-20b', '--gpu', 'RTX 4090', '--json']);
  assert.equal(code, 0);
  const j = JSON.parse(out);
  assert.equal(j.verdict, 'yes');
  assert.ok(j.breakdown.paramGB > 0);
});

test('--why --json exposes an auditable basis that matches the legacy result', () => {
  // 4090 24GB는 공개 GGUF 하한(bartowski Q4_K_M 18.25 GiB) 뒤로 8K에서 24.31/24 — 안 들어가므로 32GB 카드로 본다
  const legacy = JSON.parse(run(['Gemma 4 31b', '--gpu', 'RTX 5090', '--json']).out);
  const { out, code } = run(['Gemma 4 31b', '--gpu', 'RTX 5090', '--json', '--why']);
  assert.equal(code, 0);
  const explained = JSON.parse(out);
  assert.deepEqual(Object.keys(explained).sort(), [...Object.keys(legacy), 'basis'].sort());
  assert.deepEqual(Object.fromEntries(Object.entries(explained).filter(([key]) => key !== 'basis')), legacy);
  assert.equal(explained.basis.attention.kind, 'sliding-window');
  assert.equal(explained.basis.configuration.contextTokens, legacy.ctx);
  assert.equal(explained.basis.memoryGiB.total.toFixed(2), legacy.usedGB.toFixed(2));
  assert.equal(explained.basis.hardware.evidence.status, 'VERIFIED');
});

test('without --why preserves the legacy JSON shape exactly', () => {
  const result = JSON.parse(run(['Llama-3.1-8B-Instruct', '--gpu', 'RTX 4090', '--json']).out);
  assert.deepEqual(Object.keys(result), [
    'model', 'hardware', 'env', 'quant', 'kvBits', 'ctx', 'verdict', 'usedGB', 'memoryGB', 'freeGB',
    'breakdown', 'maxContext', 'maxContextTight', 'engine', 'publicFiles',
  ]);
  assert.equal('basis' in result, false);
});

test('--why text adds the compact calculation basis', () => {
  const { out, code } = run(['GLM-4.7-Flash', '--gpu', 'RTX 4090', '--why']);
  assert.equal(code, 0);
  assert.match(out, /basis: model GLM-4\.7-Flash/);
  assert.match(out, /attention: mla/);
  assert.match(out, /hardware evidence: VERIFIED/);
  assert.match(out, /not a speed prediction/i);
});

test("won't-fit case exits 1 and suggests a fix", () => {
  const { out, code } = run(['gpt-oss-120b', '--gpu', 'RTX 4090']);
  assert.equal(code, 1);
  assert.match(out, /WON'T FIT/);
  assert.match(out, /→ /);
});

test('mac path works', () => {
  const { code } = run(['Qwen 3.6 35B-A3B', '--mac', '64', '--json']);
  assert.equal(code, 0);
});

test('--list contains new catalog', () => {
  const { out, code } = run(['--list']);
  assert.equal(code, 0);
  assert.match(out, /GLM-5\.2/);
  assert.match(out, /RX 7900 XTX/);
});

test('unknown model exits 2', () => {
  const { code } = run(['definitely-not-a-model', '--mac', '64']);
  assert.equal(code, 2);
});

test('multi-GPU combo "5090 + 3090" pools VRAM (56GB)', () => {
  const { out, code } = run(['Qwen 3.6 35B-A3B', '--gpu', 'RTX 5090 + RTX 3090', '--json']);
  assert.equal(code, 0);
  const j = JSON.parse(out);
  assert.equal(j.memoryGB, 56);                       // 32 + 24 풀링
  assert.match(j.hardware, /RTX 5090 \+ RTX 3090.*pooled/);
});

test('--count 2 equals the 2× preset verdict', () => {
  const a = JSON.parse(run(['Qwen 3.6 35B-A3B', '--gpu', 'RTX 3090', '--count', '2', '--json']).out);
  const b = JSON.parse(run(['Qwen 3.6 35B-A3B', '--gpu', '2× RTX 3090', '--json']).out);
  assert.equal(a.memoryGB, b.memoryGB);               // 48 = 48
  assert.equal(a.verdict, b.verdict);
});

test('combo with unknown part exits 2 naming the part', () => {
  const { out, code } = run(['gpt-oss-20b', '--gpu', 'RTX 4090 + notacard']);
  assert.equal(code, 2);
  assert.match(out, /notacard/);
});

// ── --top: "이 하드웨어에서 뭘 돌릴 수 있나" ──
test('--top: scans catalog, sorted by params desc, all fit, honest ranking label', () => {
  const { out, code } = run(['--top', '--gpu', 'RTX 4090', '--json']);
  assert.equal(code, 0);
  const j = JSON.parse(out);
  assert.ok(j.fits.length >= 5);
  for (let i = 1; i < j.fits.length; i++) assert.ok(j.fits[i - 1].params_b >= j.fits[i].params_b, 'sorted by params desc');
  assert.ok(j.fits.every((f) => f.verdict !== 'no'));
  assert.match(j.rankedBy, /not a quality ranking/);
});
test('--top N limits results', () => {
  const { out, code } = run(['--top', '3', '--mac', '64', '--json']);
  assert.equal(code, 0);
  assert.equal(JSON.parse(out).fits.length, 3);
});
test('--top respects --quant filter', () => {
  const { out, code } = run(['--top', '--gpu', 'RTX 4090', '--quant', 'FP16', '--json']);
  assert.equal(code, 0);
  const j = JSON.parse(out);
  assert.ok(j.fits.length >= 1);
  assert.ok(j.fits.every((f) => f.quant === 'FP16'));
});
test('--top exits 1 when nothing in catalog fits', () => {
  const { code } = run(['--top', '--gpu', 'GTX 1650', '--quant', 'FP16', '--ctx', '131072']);
  assert.equal(code, 1);
});

test('default text and JSON expose only active structural assumptions', () => {
  const affectedText = run(['GLM-4.7-Flash', '--gpu', 'RTX 4090']);
  assert.equal(affectedText.code, 0);
  assert.match(affectedText.out, /premise \[mla-compressed-latent-cache\]/);
  const affectedJson = JSON.parse(run(['GLM-4.7-Flash', '--gpu', 'RTX 4090', '--json']).out);
  assert.equal(affectedJson.structuralAssumptions[0].id, 'mla-compressed-latent-cache');

  const plain = JSON.parse(run(['Llama-3.1-8B-Instruct', '--gpu', 'RTX 4090', '--json']).out);
  assert.deepEqual(Object.keys(plain), [
    'model', 'hardware', 'env', 'quant', 'kvBits', 'ctx', 'verdict', 'usedGB', 'memoryGB',
    'freeGB', 'breakdown', 'maxContext', 'maxContextTight', 'engine', 'publicFiles',
  ]);
  assert.equal('structuralAssumptions' in plain, false);
});

test('--top attaches premises to affected rows only', () => {
  const result = JSON.parse(run(['--top', '--gpu', 'RTX 4090', '--json']).out);
  const mla = result.fits.find((row) => row.model === 'GLM-4.7-Flash');
  const plain = result.fits.find((row) => row.model === 'Llama-3.2-3B-Instruct');
  assert.equal(mla.structuralAssumptions[0].id, 'mla-compressed-latent-cache');
  assert.equal('structuralAssumptions' in plain, false);
});

test('붙여 쓴 카탈로그 이름은 네트워크 없이 해석되고 띄어 쓴 이름과 같은 판정을 낸다', () => {
  const glued = run(['Qwen3.8-27B', '--gpu', 'RTX 4090', '--json']);
  const spaced = run(['Qwen 3.8 27B', '--gpu', 'RTX 4090', '--json']);
  assert.notEqual(glued.code, 2, glued.out);
  assert.equal(glued.code, spaced.code);
  assert.deepEqual(JSON.parse(glued.out), JSON.parse(spaced.out));
});

// 2026-10-18: "Hugging Face model rejected" 로 끝나는 두 경로(엔진의 아키텍처 거부, gated config)가
// exit 2 라는 계약을 고정한다. exit 0 이면 다운로드 전 가드가 거부를 "들어간다"로 읽는다.
// 네트워크 없이 돌도록 fetch 를 스텁으로 바꾼다(test/fixtures/hf-fetch-stub.mjs).
test('Hugging Face rejection (architecture or gated) exits 2 with no verdict', () => {
  const stub = new URL('./fixtures/hf-fetch-stub.mjs', import.meta.url).href;
  for (const [scenario, message] of [
    ['architecture', /Hugging Face model rejected: 반복 레이어\(num_loops\)/],
    ['gated', /Hugging Face model rejected: config\.json is gated, private, or not found/],
  ]) {
    for (const extra of [[], ['--json']]) {
      const result = spawnSync(process.execPath, [
        '--import', stub, BIN, 'example-org/Example-Model', '--gpu', 'DGX Spark', '--count', '4', ...extra,
      ], { encoding: 'utf8', env: { ...process.env, FITLLM_TEST_HF_SCENARIO: scenario } });
      assert.equal(result.status, 2, `${scenario} ${extra.join(' ')}: ${result.stderr}`);
      assert.match(result.stderr, message);
      assert.equal(result.stdout, '', 'a rejected model must not print a verdict');
    }
  }
});

// 2.25.0 검토: 헤드 폭이 32의 배수가 아닌 모델은 llama.cpp가 8·4비트 캐시로 시작하기를 거부한다. 16비트로 센 답에 "KV Q8 · exit 0"을 주면
// 종료 코드만 보는 스크립트가 시작하지 않는 설정을 돌린다 — 잘못된 입력(exit 2)으로 끝내고 되는 설정을 알려준다.
test('--kv 8 on a model whose cache llama.cpp cannot quantize exits 2 and names the setting that works', () => {
  const stub = new URL('./fixtures/hf-fetch-stub.mjs', import.meta.url).href;
  const runAt = (quant, ...args) => spawnSync(process.execPath, ['--import', stub, BIN, 'openlm-research/open_llama_3b_v2', '--quant', quant, '--ctx', '2048', ...args],
    { encoding: 'utf8', env: { ...process.env, FITLLM_TEST_HF_SCENARIO: 'odd-heads' } });
  const run = (...args) => runAt('FP16', ...args);
  for (const kv of ['8', '4']) for (const extra of [[], ['--json'], ['--why']]) {
    const r = run('--gpu', 'RTX 3060 12GB', '--kv', kv, ...extra);
    assert.equal(r.status, 2, r.stdout + r.stderr);
    assert.equal(r.stdout, '', 'no verdict for a setup that does not start');
    assert.match(r.stderr, new RegExp(`--kv ${kv} does not work for openlm-research/open_llama_3b_v2: .*not a multiple of 32.*refuses to start`));
    assert.match(r.stderr, /with --kv 16 it (fits|is tight|won't fit): [\d.]+ of 12 GB/);
  }
  const f16 = run('--gpu', 'RTX 3060 12GB', '--kv', '16');
  assert.equal(f16.status, 0, f16.stderr);
  assert.match(f16.stdout, /FITS/);
  // 맥: MLX의 캐시 양자화는 64개씩 묶어서(kv_group_size 기본값) 폭 100인 헤드에서 멈추고, GGUF 파일은 맥에서도 llama.cpp라 32의 배수가 아니면 멈춘다
  //   https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/ops.cpp#L5428 "The last dimension of the matrix needs to be divisible by the quantization group size"
  const mlx = runAt('8', '--mac', '32', '--kv', '8');
  assert.deepEqual([mlx.status, mlx.stdout], [2, '']);
  assert.match(mlx.stderr, /head width that is not a multiple of 64/);
  assert.equal(runAt('8', '--mac', '32').status, 0);
  assert.equal(runAt('Q8_0', '--mac', '32', '--kv', '8').status, 2);
});

// README 계약: 잘못된 입력은 exit 2. '--kv q8'은 말없이 16비트로, '--count 0'은 1장으로 바뀌어 묻지 않은 설정의 답에 exit 0이 나갔다.
test('--kv and --count stop with exit 2 on a value they do not know', () => {
  const cli = (...args) => spawnSync(process.execPath, [BIN, 'Llama-3.1-8B-Instruct', '--gpu', 'RTX 4090', ...args], { encoding: 'utf8' });
  for (const [name, bad, message] of [
    ...['q8', 'true', '5', '0', '-8', '16.5', '8bit'].map((v) => ['--kv', v, `--kv must be 16, 8 or 4 (got "${v}")`]),
    ...['0', '-1', 'x', '2.5', '9', '2x'].map((v) => ['--count', v, `--count must be an integer from 1 to 8 (got "${v}")`]),
  ]) {
    for (const extra of [[], ['--json']]) {
      const r = cli(name, bad, ...extra);
      assert.equal(r.status, 2, `${name} ${bad}: ${r.stdout}`);
      assert.equal(r.stdout, '', `${name} ${bad}: no verdict for a setup nobody asked for`);
      assert.ok(r.stderr.includes(message), r.stderr);
    }
  }
  const top = spawnSync(process.execPath, [BIN, '--top', '3', '--gpu', 'RTX 4090', '--kv', 'q8'], { encoding: 'utf8' });
  assert.equal(top.status, 2, top.stdout);
  for (const ok of [['--kv', '16'], ['--kv', '8'], ['--kv', '4'], ['--count', '1'], ['--count', '8']]) assert.equal(cli(...ok).status, 0, ok.join(' '));
});
