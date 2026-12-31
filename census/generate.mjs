#!/usr/bin/env node
// Local LLM Fit Census — 전 조합 진실표 생성기. 누구나 재생성: `npm run census`
// 산출: census-v1.json(기계용) + census-v1.csv + README.md(스타터 매트릭스·모델별 최소장비)
// measured 열은 ../fixtures/measured.json(커뮤니티 실측 PR)에서 교차 참조 — 예측 vs 실측을 공개 원장으로.
import { writeFileSync, readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { LOCAL_MODELS, GPUS, MACBOOK_RAM_GROUPS, GPU_QUANTS, appleDevice, gpuDevice, simulate, calcMaxContext, calcRuntimeOverhead, DATA_UPDATED } from '../engine.js';

// CENSUS_OUT: 결정성 검증(census/check.mjs)이 임시 디렉터리로 재생성할 때 사용. 기본 = 이 디렉터리(커밋 산출물).
const OUT = process.env.CENSUS_OUT ? process.env.CENSUS_OUT.replace(/\/?$/, '/') : new URL('./', import.meta.url).pathname;
const measured = JSON.parse(readFileSync(new URL('../fixtures/measured.json', import.meta.url), 'utf8'));
// 같은 모델·장비·양자화 실측이 여럿이면 이 행과 같은 문맥에서 잰 것을 붙인다(없으면 원장의 마지막 것). 몇 건 가운데 하나인지(count)와
// 이 행의 조건(문맥 · F16 캐시 · 그래픽카드면 디스플레이가 켜진 Windows)과 무엇이 다른지(match)를 함께 싣는다.
const KV_LABEL = { 16: 'F16', 8: 'Q8', 4: 'Q4' };
const measuredFor = (model, device, quant, ctx, environment) => {
  const same = measured.filter((m) => m.model === model && m.device === device && m.quant === quant);
  const shown = same.find((m) => m.ctx === ctx) || same.at(-1);
  if (!shown) return null;
  const differs = [shown.ctx !== ctx && 'ctx', shown.kvBits !== 16 && 'kv', shown.environment && shown.environment !== environment && 'env'].filter(Boolean);
  return { ...shown, count: same.length, match: differs.length ? `different_${differs.join('+')}` : 'same_setup' };
};

// 카드 판정에 들어가는 것은 용량·장수·통합 메모리뿐이라 메모리가 같은 카드는 답이 같다. 2.26.0에 더한 카드부터는 같은 줄을
// 되풀이하지 않고 devices 표로 어느 줄을 읽을지 알려 준다(그 전부터 있던 카드의 줄은 그대로 둔다).
const CARDS_WITH_OWN_ROWS = 47;
const input = (g) => JSON.stringify({ ...gpuDevice(g), gpu: { unifiedMemory: g.unifiedMemory }, bandwidthGBs: undefined });
const rowsOf = new Map(GPUS.map((g, i) => [g, i < CARDS_WITH_OWN_ROWS ? g : GPUS.find((x) => input(x) === input(g))]));
const cards = GPUS.filter((g) => rowsOf.get(g) === g);

const devices = [
  ...cards.map((g) => ({ platform: 'gpu', name: g.name, memoryGB: g.vramGB, arg: gpuDevice(g) })),
  ...Object.entries(MACBOOK_RAM_GROUPS).flatMap(([chip, rams]) => rams.map((ram) => ({ platform: 'mac', name: `${chip} ${ram}GB`, memoryGB: ram, arg: appleDevice(ram, { chip }) }))),
];
const deviceTable = [
  ...GPUS.map((g) => ({ name: g.name, platform: 'gpu', memory_gb: g.vramGB, rows: rowsOf.get(g).name })),
  ...devices.filter((d) => d.platform === 'mac').map((d) => ({ name: d.name, platform: 'mac', memory_gb: d.memoryGB, rows: d.name })),
];
const quantsFor = (p) => (p === 'gpu' ? GPU_QUANTS.map((q) => ({ id: q.tier, bpw: q.bpw })) : [4, 8, 16].map((b) => ({ id: `${b}bit`, bpw: b })));

const rows = [];
for (const m of LOCAL_MODELS) {
  for (const d of devices) {
    for (const q of quantsFor(d.platform)) {
      const ctx = Math.min(8192, m.maxContext);
      const s = simulate(m, d.arg, ctx, { weightBpw: q.bpw, kvBits: 16 });
      const maxCtx = calcMaxContext(m, d.arg, { weightBpw: q.bpw, kvBits: 16 });
      const meas = measuredFor(m.name, d.name, q.id, ctx, s.device.env);
      const ov = calcRuntimeOverhead(m, ctx, { weightBpw: q.bpw, kvBits: 16 }, s.device);
      rows.push({
        model: m.name, params_b: m.totalParams, device: d.name, platform: d.platform, memory_gb: d.memoryGB,
        quant: q.id, ctx, kv: 'F16', verdict: s.verdict,
        // 예측 분해 — 에이전트가 실측과 "같은 종류끼리" 비교할 수 있게 컬럼명이 의미를 싣는다(one truth, two projections).
        used_gb: +s.used.toFixed(2),                                        // v1 하위호환 별칭 = predicted_total_to_run_gb
        predicted_total_to_run_gb: +s.used.toFixed(2),                      // 판정 기준: weights+KV+runtime+reserve
        predicted_param_gb: +s.param.toFixed(2),                            // 순수 가중치(양자화 bpw 기준)
        predicted_resident_weights_gb: +(s.param + ov.paramOverheadGB).toFixed(2), // 상주 가중치 예측(맥 4·8비트 +0.5비트, 여러 장·GB10 묶음 +12%, 카드 한 장·GB10 한 대 +0%) — idle_resident 실측과 비교하는 컬럼
        kv_cache_gb: +s.kv.toFixed(2), linear_state_gb: +s.linearState.toFixed(3), runtime_dynamic_gb: +s.rtDyn.toFixed(2), reserve_gb: +s.reserve.toFixed(2),
        free_gb: +s.free.toFixed(2), max_context: maxCtx,
        // 실측 — 타입 없이 예측 옆에 붙이지 않는다(resident 바닥값을 total과 직접 비교하면 오독).
        measured_peak_gb: meas ? meas.measuredPeakGB : null,                // v1 하위호환 — 의미는 measurement_kind가 정의
        measurement_kind: meas ? (meas.measurementKind || 'unknown') : null,
        measured_ctx: meas ? meas.ctx : null,
        measurement_match: meas ? meas.match : null,                        // 이 행과 무엇이 다른 조건에서 쟀나
        measured_unit: meas ? (meas.unit || null) : null,
        measured_evidence_level: meas ? (meas.evidenceLevel || 'community_unverified') : null, // 제보=주장 원칙 — 검증 등급을 소비자에게 그대로 노출
        measured_source: meas ? meas.source : null,
        measured_kv: meas ? KV_LABEL[meas.kvBits] || null : null,           // 스키마 3에서 더한 열 — 위치로 읽는 소비자를 위해 맨 뒤에 둔다
        measured_env: meas ? meas.environment || null : null,
        measured_count: meas ? meas.count : null,
        max_context_tight: s.maxContextTight,                               // 빠듯해도(여유 몫 없이) 들어가는 최대 문맥
        measured_device: meas ? meas.device : null,                         // 이 줄을 같이 쓰는 다른 카드(devices.csv)에서 잰 값이 아니다
      });
    }
  }
}

// CENSUS_DATE 명시 시 그 날짜로 고정(결정적 재생성·byte-identical 검증용). 미지정 = 오늘(신규 릴리스 생성).
if (process.env.CENSUS_DATE && !/^\d{4}-\d{2}-\d{2}$/.test(process.env.CENSUS_DATE)) {
  console.error(`CENSUS_DATE must be YYYY-MM-DD (got "${process.env.CENSUS_DATE}")`);
  process.exit(2);
}
const generated = process.env.CENSUS_DATE || new Date().toISOString().slice(0, 10);
const header = {
  version: 1, schema_version: 4, generated, engine_data: DATA_UPDATED, verdicts: rows.length,
  assumptions: 'ctx=min(8192,model max), KV cache F16, engine reserve/headroom per platform (graphics cards: Windows with a display); rows for one graphics card count the buffers llama.cpp allocates (one chat slot, flash attention on, default batch) and GGUF weights at file size; Mac rows count what MLX allocates on that chip, including the score table for reading a prompt on M1 to M4 (M5 and newer: macOS 26.2 and MLX 0.32.5 or later); one-unit GB10 rows count GGUF weights at file size, calibrated on llama.cpp/Ollama logs with flash attention on (the default) — flash attention off and single-unit vLLM need more and are not budgeted',
  definitions: {
    predicted_total_to_run_gb: 'Total memory required to RUN: weights + KV cache + linear-attention state + runtime overhead + OS/GPU reserve. This is what the verdict uses. (used_gb is its v1 alias.)',
    linear_state_gb: 'Fixed recurrent state of hybrid linear-attention (Gated DeltaNet) and Mamba2 layers. Unlike KV cache this does NOT grow with context — it is a constant per sequence. Exactly 0 for standard full/sliding attention models.',
    predicted_resident_weights_gb: 'Predicted resident model weights. One graphics card and one GB10 unit count GGUF weights at file size (+0%); Macs add the half bit per parameter that MLX stores for scales at 4 and 8 bits; several cards and GB10 clusters add 12% for non-quantized parts — compare against idle_resident measurements.',
    measurement_kind: 'What the measured number is: idle_resident (resident weights floor, e.g. oMLX actual_size) / load_peak / generation_peak / system_total_peak / allocation_floor (the runtime\'s own logged allocations or a per-process nvidia-smi snapshot — a floor without OS share, CUDA context or host memory the source does not show). Only system_total_peak is directly comparable to predicted_total_to_run_gb; idle_resident readings SHOULD be lower than the total — that is not a prediction error.',
    measurement_match: 'What differs between this row and the reading. same_setup = same context length, F16 cache and environment; otherwise it names each difference: different_ctx, different_kv, different_env, or several joined with + (different_ctx+kv). Graphics-card rows are predicted for Windows with a display (2.0 GiB reserved); a card on Linux without a display reserves 0.6 GiB.',
    measured_kv: 'KV cache precision of the reading: F16, Q8 or Q4. Every row is predicted at F16.',
    measured_env: 'What else used the graphics card during the reading: windows-display, linux-display or linux-headless. Empty for Macs and GB10 systems and where the report does not say.',
    max_context: 'Longest context, in tokens, that still leaves the headroom a "yes" verdict asks for. 0 or below ctx when the row itself is "tight".',
    max_context_tight: 'Longest context, in tokens, that fits at all, with a "tight" verdict or better.',
    measured_device: 'The device the reading was taken on. Cards that read this row through devices.csv share its prediction, not its reading.',
    measured_count: 'Readings in the ledger for this model, device and quant. Only one is shown: the one at this row’s context length, or the last one listed.',
    units: 'Predicted *_gb columns are GiB-based (1024³), matching nvidia-smi/Activity Monitor style labels; measured_unit records the measurement’s own unit if reported.',
  },
  regenerate: 'npm run census', measured_from: 'fixtures/measured.json',
};
writeFileSync(OUT + 'census-v1.json', JSON.stringify({ ...header, devices: deviceTable, data: rows }, null, 1));

const cols = Object.keys(rows[0]);
const cell = (v) => (v == null ? '' : typeof v === 'number' ? String(v) : /[",]/.test(v) ? JSON.stringify(v) : v);
writeFileSync(OUT + 'census-v1.csv', [cols.join(','), ...rows.map((r) => cols.map((c) => cell(r[c])).join(','))].join('\n') + '\n');
writeFileSync(OUT + 'devices.csv', ['name,platform,memory_gb,rows', ...deviceTable.map((d) => [d.name, d.platform, d.memory_gb, d.rows].map(cell).join(','))].join('\n') + '\n');

// ── manifest: UI 파싱 없이 데이터셋을 인용·검증할 수 있는 기계용 명세 (라이선스·행수·체크섬·정본 URL) ──
const sha256 = (f) => createHash('sha256').update(readFileSync(OUT + f)).digest('hex');
writeFileSync(OUT + 'manifest.json', JSON.stringify({
  name: 'FitLLM Fit Census',
  version: header.version, schema_version: header.schema_version, generated: header.generated,
  license: 'CC0-1.0', license_url: 'https://creativecommons.org/publicdomain/zero/1.0/',
  rows: rows.length, devices: devices.length, devices_covered: deviceTable.length, measured_rows: measured.length,
  canonical: {
    site: 'https://fitllm.run/data/',
    json: 'https://fitllm.run/data/census-v1.json',
    csv: 'https://fitllm.run/data/census-v1.csv',
    source: 'https://github.com/click6067-ship-it/fitllm-engine/tree/master/census',
  },
  sha256: { 'census-v1.json': sha256('census-v1.json'), 'census-v1.csv': sha256('census-v1.csv'), 'devices.csv': sha256('devices.csv') },
  engine: { name: 'fitllm-engine', license: 'MIT', npm: 'https://www.npmjs.com/package/fitllm-engine', repo: 'https://github.com/click6067-ship-it/fitllm-engine' },
}, null, 1));

// ── README: 사람용 요약 ──
const billions = (n) => `${+n.toFixed(n < 10 ? 2 : 1)}B`;
const ICON = { yes: '✅', tight: '⚠️', no: '❌' };
const q4of = (p) => (p === 'gpu' ? 'Q4_K_M' : '4bit');
const find = (model, device, quant) => rows.find((r) => r.model === model && r.device === device && r.quant === quant);
const REP_DEVICES = ['M1 8GB', 'M2 16GB', 'M4 32GB', 'M5 Max 64GB', 'M4 Max 128GB', 'M3 Ultra 512GB', 'RTX 3060 12GB', 'RTX 4060 Ti 16GB', 'RTX 4090', 'RTX 5090', 'RX 7900 XTX', 'RTX PRO 6000 Blackwell', 'A100 80GB', 'H200 141GB'];

const starter = REP_DEVICES.map((name) => {
  const d = devices.find((x) => x.name === name);
  if (!d) return null;
  const q4 = q4of(d.platform);
  const fits = rows.filter((r) => r.device === name && r.quant === q4 && r.verdict === 'yes').sort((a, b) => b.params_b - a.params_b);
  const top = fits[0];
  return `| ${name} | ${d.memoryGB}GB | ${top ? `**${top.model}** (${billions(top.params_b)}) — free ${top.free_gb}GB, up to ~${Math.round(top.max_context / 1000)}K ctx` : '❌ none comfortably at ~4-bit'} |`;
}).filter(Boolean).join('\n');

const minDevice = LOCAL_MODELS.map((m) => {
  const min = (p) => devices.filter((d) => d.platform === p).sort((a, b) => a.memoryGB - b.memoryGB)
    .find((d) => { const r = find(m.name, d.name, q4of(p)); return r && r.verdict !== 'no'; });
  const g = min('gpu'), mac = min('mac');
  return `| ${m.name} | ${billions(m.totalParams)} | ${g ? g.name : '—'} | ${mac ? mac.name : '—'} |`;
}).join('\n');

// PLE 전제 공개 — Gemma 4 e2b/e4b GPU 행은 pinned llama.cpp/GGUF 입력층 host 배치에 근거해 PLE 텐서를 제외한다.
// 수치는 엔진에서 유도한다(카탈로그 pleParams·simulate().pleOffloadGB) — 문서 리터럴 하드코딩 금지(드리프트 방지).
const pleModels = LOCAL_MODELS.filter((m) => m.pleOffloadVerified === true && m.pleKind !== 'ngram');
const ngramModels = LOCAL_MODELS.filter((m) => m.pleOffloadVerified === true && m.pleKind === 'ngram');
const pleExcludedGB = (m, bpw) => simulate(m, gpuDevice(GPUS.find((g) => g.name === 'RTX 4090')), 8192, { weightBpw: bpw, kvBits: 16 }).pleOffloadGB.toFixed(2);
const pleShort = (m) => m.name.replace('Gemma 4 ', '');
// 통합 메모리 GPU 행(GB10)은 host 버퍼도 같은 풀이라 PLE를 차감하지 않는다 — '모든 GPU 행'이라고 쓰면 거짓이 된다.
const unifiedGpuNames = GPUS.filter((g) => g.unifiedMemory).map((g) => g.name);
// GB10 클러스터 행(2×·4×) — 합산은 분산 런타임이 한 모델을 나눌 때만 성립한다. 행 값이 어떤 가정 위에 있는지 공개한다.
const clusterGpuNames = GPUS.filter((g) => g.unifiedMemory && g.count > 1).map((g) => g.name);
const clusterDisclosure = clusterGpuNames.length === 0 ? '' : `\n- **Structural premise disclosed — \`gb10-cluster-tensor-parallel\`**: the rows for ${clusterGpuNames.map((n) => `\`${n}\``).join(' and ')} assume one model split across the units by vLLM with Ray or TensorRT-LLM (tensor parallel equal to the unit count; NVIDIA supports two units by a direct QSFP cable and four through a RoCE switch). \`reserve_gb\` is the per-unit DGX OS and runtime reserve times the units, activation buffers are counted per unit, and \`kv_cache_gb\` includes the replication when a model has fewer KV heads than units or uses an MLA latent cache or DeepSeek's compressed cache. Ollama and LM Studio use one unit, so these rows do not apply to them.`;
// DeepSeek-V4 계열 전제 공개 — 압축·희소 어텐션 KV는 공식 추론 코드의 버퍼 배치를 따르고, Engram 표 등 모든 가중치는 상주로 센다.
const dsModels = LOCAL_MODELS.filter((m) => m.compressedKv);
const dsDisclosure = dsModels.length === 0 ? '' : `\n- **Structural premise disclosed — \`deepseek-compressed-sparse-kv\`**: \`kv_cache_gb\` for ${dsModels.map((m) => `\`${m.name}\``).join(', ')} counts the buffers DeepSeek's reference inference code allocates — a sliding-window cache on every layer, a compressed cache plus indexer keys only on the layers that compress their own KV (one entry per compress_ratio tokens), the compressors' fp32 state, V4.1's Engram token history and a 512 MiB indexer prefill workspace per unit (vLLM's default bound) — at F16. \`params_b\` is the whole checkpoint (Engram tables, vision tower and MTP/DSpark draft weights included, all resident), so it is larger than the backbone figure on the model cards, and V4.1's 196.6B Engram tables are never counted below their FP8 storage (8.25 bits with scales), so its Q4 rows do not reconcile with \`params_b\` × 4 bits.`;
// GB10 한 대 전제 공개 — 가중치 12% 몫 없음은 flash attention을 켠 llama.cpp·Ollama 로그가 근거(엔진 gb10-unified-memory-reserve 문구와 같은 범위).
const gb10OneUnit = unifiedGpuNames.filter((n) => !GPUS.find((g) => g.name === n)?.count);
const gb10Disclosure = gb10OneUnit.length === 0 ? '' : `\n- **Structural premise disclosed — \`gb10-unified-memory-reserve\`**: the ${gb10OneUnit.map((n) => `\`${n}\``).join(', ')} rows count GGUF weights at file size (no 12% weight overhead; \`predicted_resident_weights_gb\` = \`predicted_param_gb\`), plus 15% of the KV cache and the context-scaled activation allowance, and \`reserve_gb\` is the 13.3 GiB DGX OS and runtime reserve. That is calibrated on public llama.cpp and Ollama allocation logs on GB10 with flash attention on, the default in both ([fixtures](../fixtures/measured.json)); with flash attention off llama.cpp holds the full attention scores, and single-unit vLLM adds CUDA-graph memory and a pre-allocated KV pool — neither is budgeted, nor are llama-server's host prompt cache and context checkpoints.`;
const unifiedRowsPhrase = unifiedGpuNames.length ? `the GB10 unified-memory rows (${unifiedGpuNames.join(', ')}) and ` : '';
const pleDisclosure = pleModels.length === 0 ? '' : `- **Structural premise disclosed — \`ple-llamacpp-non-gpu-residency\`**: every discrete-GPU row for ${pleModels.map((m) => `\`${m.name}\``).join(' and ')} excludes the per-layer-embedding (PLE) tensor — ${pleModels.map((m) => `${m.pleParams}B of ${pleShort(m)}'s ${m.totalParams}B`).join(' and ')} parameters — from \`predicted_param_gb\`, \`predicted_resident_weights_gb\`, \`predicted_total_to_run_gb\`, \`free_gb\`, \`max_context\` and the verdict, because the pinned llama.cpp/GGUF path assigns that input-layer tensor to CPU/host buffers rather than the discrete GPU's memory pool. So \`params_b\` × bytes-per-weight will not reconcile against those columns for those rows (at Q4_K_M the excluded weights are ${pleModels.map((m) => `~${pleExcludedGB(m, 4.8944)} GB for ${pleShort(m)}`).join(' and ')}; at FP16 ${pleModels.map((m) => `~${pleExcludedGB(m, 16)} GB`).join(' and ')}). The excluded bytes still need host/system memory that this census neither budgets nor verifies; a runtime that loads PLE onto the accelerator invalidates those rows; ${unifiedRowsPhrase}the Mac rows (Apple unified memory) count the full weights. No row treats SSD/NVMe streaming, expert paging or swap as capacity. Premise text and pinned sources: [Structural premises](https://github.com/click6067-ship-it/fitllm-engine#structural-premises).
`;
// Qwen4 n-gram 표 — PLE와 같은 입력층 host 배치. 제외한 크기는 공개 파일의 텐서 바이트(simulate().pleOffloadGB).
const ngramDisclosure = ngramModels.length === 0 ? '' : `- **Structural premise disclosed — \`ngram-table-llamacpp-non-gpu-residency\`**: every discrete-GPU row leaves out the n-gram embedding table of ${ngramModels.map((m) => `\`${m.name}\` (${+m.pleParams.toFixed(3)}B of ${+m.totalParams.toFixed(3)}B parameters; ~${pleExcludedGB(m, 4.8944)} GB at Q4_K_M, ~${pleExcludedGB(m, 16.0005)} GB at FP16)`).join(', ')} for the same placement reason, so that much host memory or fast storage is needed as well and is not budgeted; ${unifiedRowsPhrase}the Mac rows count the table.\n`;
// 희소 어텐션의 색인 키 — llama.cpp가 토큰마다 잡는 만큼 kv_cache_gb에 들어 있다. 전제를 다는 모델은 엔진에게 묻는다.
const indexKeyModels = LOCAL_MODELS.filter((m) => simulate(m, gpuDevice(cards[0]), 8192, { weightBpw: 4.8944, kvBits: 16 }).structuralAssumptions?.some((a) => a.id === 'sparse-attention-index-keys'));
const indexKeyDisclosure = indexKeyModels.length === 0 ? '' : `- **Structural premise disclosed — \`sparse-attention-index-keys\`**: \`kv_cache_gb\` includes the index keys llama.cpp keeps for every token on the sparse-attention layers that choose what to look at: ${indexKeyModels.map((m) => `\`${m.name}\` (${m.indexerLayers ?? m.fullAttnLayers} layers)`).join(', ')}.\n`;

const sharedTable = cards.map((c) => [c, GPUS.filter((g) => g !== c && rowsOf.get(g) === c)]).filter(([, same]) => same.length)
  .sort((a, b) => a[0].vramGB - b[0].vramGB).map(([c, same]) => `| ${c.vramGB}GB | ${c.name} | ${same.map((g) => g.name).join(', ')} |`).join('\n');

const joinedRows = rows.filter((r) => r.measured_count != null);
const ledgerSentence = `The ledger holds ${measured.length} readings; ${joinedRows.reduce((sum, r) => sum + r.measured_count, 0)} match a model, device and quant in this census and appear on ${joinedRows.length} rows, one reading per row (\`measured_count\` says how many there are). The rest cover models or devices outside the catalog, or do not say exactly what they were measured on.`;

const md = `# Local LLM Fit Census v1 — ${generated}

**${rows.length.toLocaleString('en-US')} verdicts**: ${LOCAL_MODELS.length} models × ${devices.length} devices (${cards.length} GPUs + ${devices.length - cards.length} Mac configs) × per-platform quant tiers.
Each row is generated by [fitllm-engine](https://github.com/click6067-ship-it/fitllm-engine) from architecture inputs pinned to official \`config.json\` files. Runtime and OS reserves remain documented estimates. **Reproduce it yourself: \`npm run census\`.**

Assumptions: context = min(8K, model max) · KV cache F16 · platform reserve/headroom per engine. Interactive per-combo pages: [fitllm.run/can-i-run](https://fitllm.run/can-i-run).

## Starter matrix — biggest model that fits comfortably (~4-bit, 8K ctx)

| Device | Memory | Biggest comfortable fit |
|---|---|---|
${starter}

## Smallest device that runs each model (~4-bit, 8K ctx)

| Model | Params | Smallest GPU | Smallest Mac |
|---|---|---|---|
${minDevice}

## Cards that share rows

The answer depends on how much memory a card has, so cards with the same memory share rows. ${GPUS.length} graphics cards are covered; the ${GPUS.length - cards.length} below have no rows of their own. [\`devices.csv\`](devices.csv) has the same list for programs.

| Memory | Read the rows of | Same answer for |
|---|---|---|
${sharedTable}

## Full data

- [\`census-v1.csv\`](census-v1.csv) / [\`census-v1.json\`](census-v1.json) — every model × device × quant verdict with the full predicted breakdown (\`predicted_total_to_run_gb\` = weights + KV + runtime + reserve — what the verdict uses; \`predicted_resident_weights_gb\` = quantized weights **plus what is stored next to them**: half a bit per parameter for MLX at 4 and 8 bits on a Mac, ~12% on several cards and GB10 clusters, nothing on one graphics card or one GB10 unit, where GGUF weights count at file size — the number resident-weights measurements should be compared against; \`predicted_param_gb\` = quantized weights alone) and max context. Machine-readable; import it, chart it, cite it.
- **Measurements are typed** (from [\`fixtures/measured.json\`](../fixtures/README.md), community PRs): \`measurement_kind\` says what was measured. \`idle_resident\` readings (e.g. oMLX \`actual_size\`) are a resident-weights **floor** — compare them to \`predicted_resident_weights_gb\`, not to the total; only \`system_total_peak\` is comparable to \`predicted_total_to_run_gb\`. An idle_resident value below the predicted total is expected, not an over-prediction. \`measurement_match\` names what differs between the row and the reading: the RTX 4090 readings were taken on Linux with no display attached (\`different_env\`), while these rows reserve 2.0 GiB for Windows with a display, 1.4 GiB more. ${ledgerSentence}
${pleDisclosure}${ngramDisclosure}${indexKeyDisclosure}${[gb10Disclosure, clusterDisclosure, dsDisclosure].join('').trimStart()}

All figures are estimates; real usage varies with runtime, driver and OS state. Verdicts: ✅ fits comfortably · ⚠️ tight · ❌ won't fit.
`;
writeFileSync(OUT + 'README.md', md);

if (!process.env.CENSUS_OUT) {
  const verdicts = `${rows.length.toLocaleString('en-US')} verdicts`;
  const references = [
    ['../README.md', /[\d,]+ verdicts(?=\*\* \(\d+ models incl\. draft tier|, \*\*CC0\*\*)/g, verdicts],
    ['../README.md', /\d+ models incl\. draft tier/g, `${LOCAL_MODELS.length} models incl. draft tier`],
    ['../README.md', /\d+(?= GPUs\/Macs × quant tiers)/g, String(devices.length)],
    ['../README.md', /\d+(?= graphics cards)/g, String(GPUS.length)],
    ['../AGENTS.md', /[\d,]+ verdicts(?=, model × device × quant)/g, verdicts],
  ];
  for (const [file, pattern, replacement] of references) {
    const path = new URL(file, import.meta.url);
    const before = readFileSync(path, 'utf8');
    if (!before.match(pattern)) throw new Error(`Missing census count in ${file}`);
    const after = before.replace(pattern, replacement);
    if (after !== before) writeFileSync(path, after);
  }
}
console.log(`census: ${rows.length} verdicts · ${devices.length} devices · measured=${measured.length} → census-v1.{json,csv} + devices.csv + manifest.json + README.md`);
