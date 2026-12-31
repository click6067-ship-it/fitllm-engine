// 2.15.0 release artifacts — 버전 표면, 패키지 계약 불변, 30 conformance vectors 바이트 보존, census 파생 수치·해시.
// 원칙: 수치는 이전 릴리스에서 복사하지 않고 엔진·산출물에서 유도해 문서 리터럴과 대조한다(드리프트 방지).
import test from 'node:test';
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { existsSync, readFileSync } from 'node:fs';
import { ENGINE_VERSION, GPUS, GPU_QUANTS, LOCAL_MODELS, MACBOOK_RAM_GROUPS, gpuDevice, simulate } from '../engine.js';

const RELEASE_VERSION = '2.26.0';
const url = (rel) => new URL(`../${rel}`, import.meta.url);
const read = (rel) => readFileSync(url(rel), 'utf8');
const readJson = (rel) => JSON.parse(read(rel));
const sha256 = (rel) => createHash('sha256').update(readFileSync(url(rel))).digest('hex');

// vectors 바이트 — 1.16.0(2026-12-31): 이름으로 물으면 사람들이 가장 많이 받는 파일을 세고(그전에는 가장 큰 공개 파일), 토큰 표는 카드에서 빼고, 카드 + RAM은 그 파일의 층별 실제 크기로 센다.
// 카드 + RAM 5개와 판정 2개의 기대값이 바뀌고(Qwen 3.8 27B 64K tight → yes, Gemma 4 31B Q6_K 256K 4비트 캐시 no → tight) note를 새 손계산으로 고쳤다. 더 큰 공개 파일 때문에 tight가 되는 경계 1개 추가(86 → 87).
// 같은 1.16.0: 작은 맥의 몫 4개 추가(87 → 91), 512GB 맥의 GLM-5.2 4비트 yes → tight(macOS의 기본 그래픽 한도 384 GiB를 넘는다).
// 1.15.0(2026-12-31): 새 모델 여섯의 캐시·버퍼·상태와 카드 + RAM 배치 10개 추가(76 → 86). 기존 가운데 7개가 바뀐다 — GLM-5.2 토큰당 캐시(색인 키),
// Gemma 4 e2b·e4b와 V4-Flash의 버퍼(llama.cpp가 스스로 계산한 값에 맞춘 선), 카드 + RAM 3개(공개 파일 머리글에서 읽은 실제 크기).
// 1.14.0(2026-12-31): 맥이 가중치 밖에 잡는 메모리 12개 추가(64 → 76), 기존 64개는 그대로. 러너에 mac_bytes 종류가 생겼다.
// 1.13.0(2026-12-31): 전문가 층 일부를 컴퓨터 메모리에 두는 배치 3개 추가(61 → 64), 기존 61개는 그대로. 러너에 card_and_ram 종류가 생겼다.
// 1.12.0(2026-12-30): 그래픽카드 한 장 앵커 4개 추가(49 → 53). 기존 49개 중 v-llama31-3060-8gb-q4-8k만 no → tight로 바뀌고 note가 생겼다(7.89 / 8, 이전 셈 8.50). RTX 4090에서 실제로 돈
// 두 구성(Qwen3.8-27B 64K · Gemma 4 31B 64K 8비트 캐시)은 tight·yes, 메모리 부족이 난 구성은 no, 4비트 캐시의 블록 스케일(4.5 bit)은 5090 256K가 고정한다.
// 1.11.0(2026-10-23): 출시 FP4 전문가(gpt-oss MXFP4 · DeepSeek-V4 FP4)는 4.25 bit 위로 세지 않는다.
// 기대값 2개가 바뀌고(gpt-oss-120b 한 대 Q6_K 32K tight → yes, V4-Flash 4대 Q8_0 224K tight → yes) note 5개를 새 손계산으로 고친다.
// 3개 추가(46 → 49): gpt-oss-120b 한 대 Q8_0 8K yes(평균 bit로 세는 구현은 no) · Laguna S 한 대 Q6_K 128K tight(GB10을 디스크리트로
// 보는 구현은 yes, 한 대에 12% 몫을 남긴 구현은 no — q6k-32k 벡터가 하던 확인을 넘겨받는다) · V4-Flash 2대 Q8_0 144K tight(KV를 한 번만
// 세면 yes — KV 복제 경계). 같은 1.11.0에 공개 GGUF 하한(ggufFileBytes)이 들어가 Laguna S Q6_K 256K는 tight → no(공개 파일 94.70 GiB).
// 2.21.4: GB10 한 대 판정 3개의 note를 새 손계산으로 고치고, Laguna S 256K의 기대값이 'no' → 'tight'(가중치 12% 몫 제거). 1.9.0 → 1.10.0.
// (2.21.0: DeepSeek-V4·Muse 앵커 8개, 2.20.0: GB10 클러스터 판정 2개, 2.19.0: GB10 3개, 2.16.0: 신규 3모델 kv 3개).
// 러너(run.mjs)는 종류가 늘 때만 바뀐다 — 벡터가 늘어도 기존 종류의 검증 코드는 그대로다.
const VECTORS_JSON_SHA256 = '35b74552ac427b4b81474d0263f5c0adfe0225fdc70ac23409fe70fdf556af01';
const VECTORS_RUNNER_SHA256 = '48817061aad84af5ee786d5da79c2de8549036e9466b29a6621c827639bd7cd2';

test('release version surfaces agree on 2.26.0 and the package contract is unchanged', () => {
  const pkg = readJson('package.json');
  const lock = readJson('package-lock.json');
  assert.equal(pkg.version, RELEASE_VERSION);
  assert.equal(lock.version, RELEASE_VERSION);
  assert.equal(lock.packages[''].version, RELEASE_VERSION);
  assert.equal(ENGINE_VERSION, RELEASE_VERSION);
  assert.ok(read('engine.js').includes(`export const ENGINE_VERSION = '${RELEASE_VERSION}';`));
  // 계약 불변: 이름·Node floor·exports·bin·files·라이선스 (alias `fitllm`은 publish-alias.mjs가 이름만 바꾼다)
  assert.equal(pkg.name, 'fitllm-engine');
  assert.equal(pkg.type, 'module');
  assert.equal(pkg.main, 'engine.js');
  assert.deepEqual(pkg.exports, { '.': './engine.js' });
  assert.deepEqual(pkg.bin, { fitllm: 'bin/fitllm.mjs' });
  assert.deepEqual(pkg.files, ['engine.js', 'bin', 'vectors']);
  assert.deepEqual(pkg.engines, { node: '>=18' });
  assert.equal(pkg.license, 'MIT');
  assert.deepEqual(lock.packages[''].engines, { node: '>=18' });
  assert.deepEqual(lock.packages[''].bin, { fitllm: 'bin/fitllm.mjs' });
  assert.equal(Object.keys(lock.packages).length, 1); // zero deps
  for (const entry of [...pkg.files, 'README.md', 'LICENSE']) assert.ok(existsSync(url(entry)), `${entry} missing from tree`);
  // README/AGENTS: Action 예시는 새 태그를 가리키고 낡은 버전 문자열은 남지 않는다
  const readme = read('README.md');
  assert.ok(readme.includes(`uses: click6067-ship-it/fitllm-engine@v${RELEASE_VERSION}`));
  assert.equal(readme.includes('2.14.1'), false);
  assert.equal(read('AGENTS.md').includes('2.14.1'), false);
});

test('the 91 conformance vectors keep 18/6/6/12/31/5/13 kinds; 1.16.0 counts the most downloaded file; no new export paths', () => {
  assert.equal(sha256('vectors/fit-vectors-v1.json'), VECTORS_JSON_SHA256);
  assert.equal(sha256('vectors/run.mjs'), VECTORS_RUNNER_SHA256);
  const { version, vectors } = readJson('vectors/fit-vectors-v1.json');
  assert.equal(version, '1.16.0');
  assert.equal(vectors.length, 91);
  const kinds = {};
  for (const v of vectors) kinds[v.kind] = (kinds[v.kind] || 0) + 1;
  assert.deepEqual(kinds, { kv_total_bytes: 18, kv_per_token_bytes: 6, linear_state_bytes: 6, one_card_bytes: 12, verdict: 31, card_and_ram: 5, mac_bytes: 13 });
  // 2026-12-30 append 된 4개 — 카드 한 장은 llama.cpp가 잡는 버퍼를 센다. 손계산은 note에.
  assert.equal(vectors.find((v) => v.id === 'v-llama31-3060-8gb-q4-8k').expect, 'tight'); // 1.11.0까지 no
  for (const [id, expect] of Object.entries({ 'v-qwen38-27b-4090-q4-64k': 'yes', 'v-qwen38-27b-4090-q4-100k': 'tight', 'v-gemma31b-4090-q4-64k-kv8': 'yes', 'v-gemma31b-4090-q4-64k-f16': 'no', 'v-gemma31b-5090-q6k-256k-kv4': 'tight' })) {
    assert.ok(vectors.some((v) => v.id === id && v.device.env === 'linux-headless' && v.expect === expect), `missing vector: ${id} (${expect})`);
  }
  // 2026-12-31 — 작은 맥: macOS가 그래픽에 내주지 않는 몫만 뺀다(8GB 3.67 · 16GB 5.33). 1.15.0까지는 9GB라 순서대로 no · no · tight · no였다
  for (const [id, expect] of Object.entries({ 'v-llama32-3b-mac8-4bit-4k': 'yes', 'v-llama31-8b-mac8-4bit-8k': 'no', 'v-llama31-8b-mac16-4bit-8k': 'yes', 'v-llama31-8b-mac16-8bit-8k': 'tight' })) {
    assert.equal(vectors.find((v) => v.id === id)?.expect, expect, id);
  }
  // 2026-10-18 append 된 8개 — 압축 캐시 원소 수(V4.1 1,600 · V4 3,440 · V4-Pro 4,924/토큰), TP 복제, Engram FP8 하한을 고정한다. 손계산은 note에.
  for (const id of ['dsv41-flash-1017-kv-per-token-f16', 'dsv41-flash-1017-kv-1m-f16', 'dsv4-flash-kv-1m-q8', 'dsv4-pro-kv-per-token-f16',
    'muse-spark-open-kv-1m-f16', 'v-dsv41-1017-4xdgxspark128-q4km-8k', 'v-dsv4flash-4xdgxspark128-q8-224k', 'v-dsv41-1017-m3ultra512-4bit-8k']) {
    assert.ok(vectors.some((v) => v.id === id), `missing vector: ${id}`);
  }
  for (const id of ['v-gptoss120b-2xdgxspark128-q8-8k', 'v-nexpro-4xdgxspark128-q8-128k']) assert.ok(vectors.some((v) => v.id === id), `missing vector: ${id}`);
  // 1.11.0: KV 복제 경계는 V4-Flash 2대 144K(tight)로 옮겼다 — 4대 224K는 출시 FP4 크기로 yes
  assert.ok(vectors.some((v) => v.id === 'v-dsv4flash-2xdgxspark128-q8-144k' && v.device.gpu === '2× DGX Spark 128GB' && v.expect === 'tight'));
  assert.ok(vectors.some((v) => v.id === 'v-dsv4flash-4xdgxspark128-q8-224k' && v.expect === 'yes'));
  // 2026-10-16 append 된 3개 — GB10 reserve(128 − 121.69 + 5.0 + 2.0)와 공유 풀 headroom을 고정한다. 손계산은 note에.
  // 2.21.4: 한 대는 가중치 12% 몫이 없다 → yes · tight · tight (Laguna S 256K는 2.21.3까지 no)
  // 1.11.0: gpt-oss-120b Q6_K 32K는 출시 MXFP4 크기로 yes가 된다. Laguna S Q6_K는 공개 GGUF 하한(94.70 GiB)으로 256K가 no가 되고,
  //   한 대 GB10의 12% 몫·디스크리트 셈 확인은 128K(tight)가 넘겨받는다
  const gb10Expect = {
    'v-gptoss120b-dgxspark128-q4-8k': 'yes', 'v-gptoss120b-dgxspark128-q6k-32k': 'yes', 'v-lagunas-dgxspark128-q6k-256k': 'no',
    'v-gptoss120b-dgxspark128-q8-8k': 'yes', 'v-lagunas-dgxspark128-q6k-128k': 'tight',
  };
  for (const [id, expect] of Object.entries(gb10Expect)) {
    assert.ok(vectors.some((v) => v.id === id && v.device.gpu === 'DGX Spark 128GB' && v.expect === expect), `missing vector: ${id} (${expect})`);
  }
  // 2026-09-14 append 된 3개 — 손계산 근거는 각 벡터의 note에 있다.
  for (const id of ['minicpm5-2b-kv-128k-f16', 'nex-n25-mini-kv-128k-f16', 'nex-n25-pro-kv-128k-f16']) {
    assert.ok(vectors.some((v) => v.id === id), `missing vector: ${id}`);
  }
  assert.equal(vectors.some((v) => v.model === 'GLM-5.3'), false); // GLM-5.3은 벡터를 추가하지 않는다(GLM-5.2와 수학 동일)
  const pkg = readJson('package.json');
  assert.equal('./vectors' in pkg.exports, false);
  assert.equal('./vectors/*' in pkg.exports, false);
});

test('census counts, date, schema, URLs, licence boundary and checksums are derived and mutually consistent', () => {
  const census = readJson('census/census-v1.json');
  const manifest = readJson('census/manifest.json');
  const measured = readJson('fixtures/measured.json');
  const censusReadme = read('census/README.md');
  const macConfigs = Object.values(MACBOOK_RAM_GROUPS).reduce((n, rams) => n + rams.length, 0);
  // 메모리가 같은 카드는 한 줄을 같이 쓴다 — 어느 줄인지는 devices 표가 알려 준다(2.26.0)
  const ownRows = new Set(census.data.filter((r) => r.platform === 'gpu').map((r) => r.device));
  const devices = ownRows.size + macConfigs;
  const rowsPerModel = ownRows.size * GPU_QUANTS.length + macConfigs * 3;
  const rows = LOCAL_MODELS.length * rowsPerModel;
  assert.deepEqual(new Set(census.data.map((r) => r.model)), new Set(LOCAL_MODELS.map((m) => m.name)));
  assert.ok(GPUS.slice(0, 47).every((g) => ownRows.has(g.name)), 'every card that had rows before 2.26.0 keeps them');
  assert.equal(census.version, 1);
  assert.equal(census.schema_version, 4); // 4 = 같은 메모리 카드가 한 줄을 같이 쓰고 devices 표가 붙음(2.26.0)
  assert.match(census.generated, /^\d{4}-\d{2}-\d{2}$/);
  assert.ok(LOCAL_MODELS.every((m) => m.added <= census.generated), 'the census includes the latest catalog additions');
  assert.equal(census.verdicts, rows);
  assert.equal(census.data.length, rows);
  assert.ok(census.definitions?.measurement_kind, 'definitions ship the measurement_kind semantics');
  assert.equal(manifest.version, 1);
  assert.equal(manifest.schema_version, 4);
  assert.equal(manifest.generated, census.generated);
  assert.equal(manifest.rows, rows);
  assert.equal(manifest.devices, devices);
  assert.equal(manifest.devices_covered, GPUS.length + macConfigs);
  assert.equal(manifest.measured_rows, measured.length);
  assert.equal(manifest.license, 'CC0-1.0');
  assert.equal(manifest.license_url, 'https://creativecommons.org/publicdomain/zero/1.0/');
  assert.deepEqual(manifest.canonical, {
    site: 'https://fitllm.run/data/',
    json: 'https://fitllm.run/data/census-v1.json',
    csv: 'https://fitllm.run/data/census-v1.csv',
    source: 'https://github.com/click6067-ship-it/fitllm-engine/tree/master/census',
  });
  assert.deepEqual(manifest.engine, {
    name: 'fitllm-engine', license: 'MIT',
    npm: 'https://www.npmjs.com/package/fitllm-engine', repo: 'https://github.com/click6067-ship-it/fitllm-engine',
  });
  assert.deepEqual(manifest.sha256, { 'census-v1.json': sha256('census/census-v1.json'), 'census-v1.csv': sha256('census/census-v1.csv'), 'devices.csv': sha256('census/devices.csv') });
  // CSV 행수 = JSON 행수 (헤더 1행)
  assert.equal(read('census/census-v1.csv').trimEnd().split('\n').length, rows + 1);
  // 사람용 README는 같은 날짜·유도 수치를 싣는다
  assert.ok(censusReadme.startsWith(`# Local LLM Fit Census v1 — ${census.generated}\n`));
  assert.ok(censusReadme.includes(`**${rows.toLocaleString('en-US')} verdicts**: ${LOCAL_MODELS.length} models × ${devices} devices (${ownRows.size} GPUs + ${macConfigs} Mac configs)`));
  assert.ok(censusReadme.includes('| GLM-5.3 | 753B |'));
  // 타입 있는 실측 컬럼은 모든 행에 존재한다(값은 null 허용)
  for (const key of ['measured_peak_gb', 'measurement_kind', 'measured_ctx', 'measurement_match', 'measured_unit', 'measured_evidence_level', 'measured_source']) {
    assert.ok(census.data.every((r) => key in r), `every row carries ${key}`);
  }
  // GLM-5.3 행은 GLM-5.2 행과 model 이름, 그리고 카드에서는 공개 파일의 크기에서 나온 열만 다르다(계산 동일)
  const fileColumns = { used_gb: 0, predicted_total_to_run_gb: 0, predicted_param_gb: 0, predicted_resident_weights_gb: 0, runtime_dynamic_gb: 0, free_gb: 0 };
  const strip = (r) => JSON.stringify({ ...r, model: undefined, ...(r.platform === 'gpu' ? fileColumns : {}) });
  const glm52 = census.data.filter((r) => r.model === 'GLM-5.2');
  const glm53 = census.data.filter((r) => r.model === 'GLM-5.3');
  assert.equal(glm52.length, rowsPerModel);
  assert.equal(glm53.length, rowsPerModel);
  assert.deepEqual(glm53.map(strip), glm52.map(strip));
  // 낡은 2.14.1 수치는 어느 문서에도 남지 않는다
  for (const rel of ['README.md', 'AGENTS.md', 'census/README.md']) assert.equal(read(rel).includes('9,126'), false, `${rel} still says 9,126`);
});

test('README and AGENTS model/verdict counts are derived from the catalog and census, not copied from a prior release', () => {
  const manifest = readJson('census/manifest.json');
  const readme = read('README.md');
  const agents = read('AGENTS.md');
  const verdicts = `${manifest.rows.toLocaleString('en-US')} verdicts`;
  assert.ok(readme.includes(`**${verdicts}** (${LOCAL_MODELS.length} models incl. draft tier × ${manifest.devices} GPUs/Macs × quant tiers)`), 'README census sentence');
  for (const m of readme.matchAll(/(\d+) graphics cards/g)) assert.equal(Number(m[1]), GPUS.length, 'README card count');
  assert.ok(readme.includes(`Open data: the full **Fit Census** (${verdicts}, **CC0**)`), 'README open-data sentence');
  assert.ok(agents.includes(`${verdicts}, model × device × quant`), 'AGENTS census line');
  assert.ok(agents.includes('91 byte-exact anchors'));
});

test('README and CONTRIBUTING claims stay bounded: GLM-5.3 is listed as supported, never as universally runnable or more accurate', () => {
  const readme = read('README.md');
  const contrib = read('CONTRIBUTING.md');
  assert.ok(readme.includes('GLM-5.3'), 'README names GLM-5.3 support');
  assert.ok(readme.includes('GLM-5.2, GLM-5.3, GLM-5.4, GLM-4.7-Flash'), 'MLA family list includes GLM-5.3 next to GLM-5.2');
  for (const text of [readme, contrib]) {
    assert.doesNotMatch(text, /anyone can run GLM|run GLM-5\.3 on any|GLM-5\.3[^\n]*(?:tok\/s|tokens\/s|faster)/i);
    assert.doesNotMatch(text, /accuracy (?:improved|up) by|\d+\s?% (?:more |higher )?accura|most accurate|#1 accuracy/i);
    assert.doesNotMatch(text, /lazy-or-host-resident/i);
  }
  assert.doesNotMatch(readme, /(?:in|within) one second|1-second|instant verdict/i);
});

test('census devices table: every card in the catalog points at rows with the same answer', () => {
  const census = readJson('census/census-v1.json');
  const rowsOf = new Map();
  for (const r of census.data) if (r.platform === 'gpu') rowsOf.set(r.device, [...(rowsOf.get(r.device) || []), r]);
  assert.deepEqual(census.devices.filter((d) => d.platform === 'gpu').map((d) => d.name), GPUS.map((g) => g.name));
  const models = ['Gemma 4 e2b', 'Qwen 3.8 27B', 'Llama-3.1-8B-Instruct'].map((n) => LOCAL_MODELS.find((m) => m.name === n));
  for (const d of census.devices.filter((x) => x.platform === 'gpu')) {
    assert.ok(rowsOf.has(d.rows), `${d.name} → ${d.rows}`);
    const g = GPUS.find((x) => x.name === d.name);
    assert.equal(d.memory_gb, g.vramGB, d.name);
    for (const m of models) for (const q of GPU_QUANTS) { // 직접 계산한 값이 가리킨 줄과 같다
      const s = simulate(m, gpuDevice(g), 8192, { weightBpw: q.bpw, kvBits: 16 });
      const row = rowsOf.get(d.rows).find((r) => r.model === m.name && r.quant === q.tier);
      assert.deepEqual([row.verdict, row.predicted_total_to_run_gb, row.free_gb], [s.verdict, +s.used.toFixed(2), +s.free.toFixed(2)], `${d.name} ${m.name} ${q.tier}`);
    }
  }
  const csv = read('census/devices.csv').trimEnd().split('\n');
  assert.equal(csv[0], 'name,platform,memory_gb,rows');
  assert.equal(csv.length, census.devices.length + 1);
  // 카드 이름만 아는 사람도 README에서 자기 줄을 찾는다
  assert.ok(read('census/README.md').includes('RTX 4060 Laptop'));
});
