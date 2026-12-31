#!/usr/bin/env node
// fitllm — "will it run?" in one line. Zero deps. MIT. https://fitllm.run
import { readOptions } from './options.mjs';
import { canonicalReceiptSlug, receiptRepresentable } from './receipt-slug.mjs';
import { detectHardware, deviceFromDetection } from './detect-hardware.mjs';
import { fetchFileFacts, fetchHfModel } from './hf-model.mjs';
import { buildMeasurementReport } from './measurement-report.mjs';
import { buildExplanation } from './explain.mjs';
import { readMacFlag } from './mac-flag.mjs';
import { readFileSync } from 'node:fs';
import { totalmem } from 'node:os';
import {
  LOCAL_MODELS, GPUS, GPU_QUANTS, MACBOOK_RAM_GROUPS,
  appleDevice, combineGpus, simulate, simulateOffload, suggestFix, suggestFixGpu, formatTokens, fmtGB,
  resolveLocalModel, resolveGpuByName, readModelInput, standardTier, modelFromHfRepo, pickHfBuild, hfBuildFor, ollamaFile, releasedWeights, assertCounted, withEncoder, ENV_PRESETS,
} from '../engine.js';

// 종료 코드 1은 "안 돌아감"이라는 답이다. 프로그램이 스스로 죽을 때 Node가 내는 코드도 1이라, 답이 아니라는 뜻의 2로 바꾼다.
process.on('uncaughtException', (error) => {
  console.error(`fitllm stopped because of its own bug, this is not an answer: ${error?.stack || error}\nplease report it: https://github.com/click6067-ship-it/fitllm-engine/issues`);
  process.exit(2);
});

const HELP = `fitllm — will this LLM fit your hardware? (open engine: github.com/click6067-ship-it/fitllm-engine)

usage:
  npx fitllm <model> --gpu "RTX 4090"        GPU fit (Q4_K_M, 8K ctx defaults)
  npx fitllm <model> --gpu "5090 + 3090"     multi-GPU rig — VRAM pools across cards
  npx fitllm <model> --gpu 3090 --count 2    N identical cards (2× RTX 3090)
  npx fitllm <model> --mac 64                Apple Silicon fit (8-bit MLX default)
  npx fitllm <model> --mac "M5 Pro 48"       with the chip: M5 and newer need less memory for long prompts
  npx fitllm <model> --detect                read this machine's real hardware (best-effort)
  npx fitllm <org/model> --detect             load a supported public Hugging Face config (fail closed)
  npx fitllm hf.co/unsloth/Qwen3.8-27B-GGUF:Q4_K_M --gpu 4090   any GGUF, MLX or FP8 repository: real file sizes
  npx fitllm "ollama run gpt-oss:20b" --mac 32                  paste the run command as it is
  npx fitllm --top [N] --gpu 4090            what CAN I run? — best quant per model that fits
  npx fitllm measure <model> --detect --measured 15.3 --kind system_total_peak --unit GiB --runtime "llama.cpp b6400"
  npx fitllm --list                          list built-in models & hardware
options:
  --quant Q4_K_M|Q5_K_M|Q6_K|Q8_0|FP16 | 4|8|16    weight quant (GGUF tiers, on Macs too | MLX bits on a Mac | any file in the linked repository)
  --ctx N          context tokens (default 8192)
  --kv 16|8|4      KV-cache quant (default 16 = F16)
  --count N        copies of --gpu (1-8, default 1)
  --env E          what the system keeps on the card: windows-display (2.0 GB, default), linux-display (1.2) or linux-headless (0.6)
  --system-ram GB  the PC's own memory: answer for card + RAM together (mixture-of-experts models, llama.cpp)
  --json           machine-readable output
  --why            include the calculation basis and limitations
  --version        print the version
exit codes: 0 fits (with --system-ram: card + RAM) · 1 won't fit · 2 error (guard-friendly: run before you download)`;

const stop = (message) => { console.error(message); process.exit(2); };
if (process.argv.length === 2) { console.log(HELP); process.exit(2); }
let options;
try { options = readOptions(process.argv.slice(2)); } catch (error) { stop(/^--help/.test(error.message) ? `${error.message}\n\n${HELP}` : error.message); }
const { flag, has, words } = options;
if (has('--help')) { console.log(HELP); process.exit(0); }
if (has('--version')) { console.log(JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')).version); process.exit(0); }

if (has('--list')) {
  console.log('MODELS:');
  for (const m of LOCAL_MODELS) console.log(`  ${m.name}  (${m.totalParams}B${m.activeParams && m.activeParams < m.totalParams ? `, ${m.activeParams}B active` : ''})`);
  console.log('GPUS:');
  for (const g of GPUS) {
    console.log(`  ${g.name}  (${g.vramGB}GB${g.unifiedMemory ? ' unified memory' : ''})`);
    if (g.aliases?.length) console.log(`      same machine: ${g.aliases.join(', ')}`); // 같은 칩·같은 메모리 — 같은 판정
  }
  console.log('MACS:');
  for (const [chip, rams] of Object.entries(MACBOOK_RAM_GROUPS)) console.log(`  ${chip}: ${rams.join('/')}GB`);
  process.exit(0);
}

// --ctx 지정 시 16 이상의 정수만 — 음수/0/비수치는 KV를 0으로 만들어 거짓 FITS와 파싱 불가 영수증을 낸다.
// (v2 API는 하한 16으로 클램프; CLI는 스크립트 가드 용도라 조용한 보정 대신 명시 오류 exit 2)
const ctxFlagRaw = flag('--ctx');
if (ctxFlagRaw != null && (!/^\d+$/.test(String(ctxFlagRaw)) || parseInt(ctxFlagRaw, 10) < 16)) {
  console.error(`--ctx must be an integer >= 16 (got "${ctxFlagRaw}")`);
  process.exit(2);
}
const ctxRequested = ctxFlagRaw != null ? parseInt(ctxFlagRaw, 10) : 8192;

const TOP = has('--top'); // --top 모드는 모델 인자 불필요 (전 카탈로그 스캔)
const command = options.literal ? null : words[0];
const MEASURE = command === 'measure';
const modelInput = words.slice(MEASURE ? 1 : 0).join(' '); // 따옴표를 빼먹은 이름(Qwen 3.8 27B)과 명령(ollama run gpt-oss:20b)도 한 덩어리로 읽는다
if (TOP && words.length) stop(`--top goes through every model on the list, so leave "${words.join(' ')}" out`);
// 운영체제가 카드에 잡아 두는 몫 — 말하지 않으면 가장 많이 잡는 Windows 화면으로 센다
const env = flag('--env') ?? 'windows-display';
const countRaw = flag('--count');
if (countRaw !== undefined && !/^[1-8]$/.test(countRaw)) stop(`--count must be an integer from 1 to 8 (got "${countRaw}")`); // 0·x를 1장으로, 9를 8장으로 바꿔 답하지 않는다
if (!Object.hasOwn(ENV_PRESETS, env)) stop(`--env must be windows-display, linux-display or linux-headless (got "${env}")`);
// 모델을 묻지 않고 이 컴퓨터에 있는 것을 읽는 명령. 쓰지 않는 말과 옵션은 버리지 않고 알린다 — 버리면 다른 질문에 0으로 끝난다
const FROM_OLLAMA = MEASURE && has('--from-ollama');
const READS_MACHINE = command === 'scan' || FROM_OLLAMA;
if (READS_MACHINE && words.length > 1) stop(`it reads the models on this machine, so leave "${words.slice(1).join(' ')}" out`);
const MEASURED = ['--measured', '--kind', '--unit', '--runtime'];
const unused = (READS_MACHINE ? ['--quant', '--kv', '--system-ram', '--why', ...MEASURED, ...(FROM_OLLAMA ? [] : ['--from-ollama'])]
  : MEASURE ? ['--system-ram', '--why'] : ['--from-ollama', ...MEASURED, ...(TOP ? ['--why'] : [])]).find(has);
if (unused) stop(`${unused} is not used here — leave it out`);

// `fitllm measure --from-ollama` — 런타임이 이미 보고한 상주량을 회수한다.
// 기존 measure 경로(--measured 를 손으로 넣는 쪽)와 인자 해석이 다르므로 여기서 끝낸다.
if (FROM_OLLAMA) {
  const { buildRuntimeMeasurements, renderRuntimeMeasurements, deviceFromFlags } = await import('./measure-from-runtime.mjs');
  try {
    // 자동감지가 안 되는 기기에서도 실측을 기여할 수 있게 기존 measure 와 같은 표기를 받는다.
    const override = deviceFromFlags({ gpu: flag('--gpu'), mac: flag('--mac'), count: flag('--count'), env: flag('--env') });
    const result = await buildRuntimeMeasurements({
      ctx: ctxFlagRaw != null ? ctxRequested : undefined,
      ...(override ? { device: override } : {}),
    });
    console.log(has('--json') ? JSON.stringify(result, null, 2) : renderRuntimeMeasurements(result));
    process.exit(0); // 회수는 판정이 아니다.
  } catch (error) {
    console.error(`measure --from-ollama failed: ${error.message}`);
    process.exit(2);
  }
}

// `fitllm scan` — 설치된 런타임의 모델을 읽어 판정한다. 기존 인자 해석 경로를 타지 않고
// 여기서 끝낸다(scan 은 모델 인자를 받지 않으므로 아래 해석 로직과 섞이면 안 된다).
if (command === 'scan') {
  const [{ buildScan, renderScan }, { deviceFromFlags }] = await Promise.all([import('./scan.mjs'), import('./measure-from-runtime.mjs')]);
  try {
    const device = deviceFromFlags({ gpu: flag('--gpu'), mac: flag('--mac'), count: flag('--count'), env: flag('--env') });
    const scan = await buildScan({ ctx: ctxRequested, ...(device ? { device } : {}) });
    console.log(has('--json') ? JSON.stringify(scan, null, 2) : renderScan(scan));
    process.exit(0); // 조회는 판정이 아니다 — fit 여부로 exit 코드를 흔들지 않는다.
  } catch (error) {
    console.error(`scan failed: ${error.message}`);
    process.exit(2);
  }
}
// ── device: --gpu | --mac | --detect ──
let device, isGpu, hwLabel, detection;
let receiptCards = 1;      // 물리 카드 총수 — v2 영수증 한계(≤8) 판정용
let receiptCatalogGpu = true; // --detect 미등록 GPU는 v2 카탈로그에 없어 영수증 표현 불가
const gpuName = flag('--gpu');
const macRam = flag('--mac');
if (gpuName) {
  // "5090 + 3090" 조합(이종 허용) + --count N 복제 → VRAM 풀링 (combineGpus)
  const parts = gpuName.split(/[+,&]/).map((s) => s.trim()).filter(Boolean);
  const found = [];
  for (const p of parts) {
    const gr = resolveGpuByName(p);
    if (gr.status === 'ambiguous') {
      console.error(`ambiguous GPU: "${p}" — ${gr.total} matches: ${gr.candidates.map((c) => c.name).join(', ')}${gr.total > gr.candidates.length ? ', …' : ''}`);
      process.exit(2);
    }
    if (gr.status !== 'resolved') {
      // 후보는 제안일 뿐 해석이 아니다 — 'ASUS Ascent GX10'처럼 용량 없는 별칭은 고르지 않고 정확한 이름을 묻는다.
      const hint = gr.candidates?.length ? ` — did you mean: ${gr.candidates.map((c) => c.name).join(', ')}?` : '';
      console.error(`unknown GPU: "${p}"${hint} — try: npx fitllm --list`);
      process.exit(2);
    }
    found.push(gr.match);
  }
  const count = Number(countRaw ?? 1);
  const list = [];
  for (let i = 0; i < count; i++) list.push(...found);
  try {
    device = combineGpus(list, env); isGpu = true;
  } catch (error) {
    console.error(error.message); // 통합 메모리 시스템 풀링 등 모델링하지 않는 조합 — 숫자를 지어내지 않는다
    process.exit(2);
  }
  receiptCards = list.reduce((s, g) => s + (g.count || 1), 0);
  hwLabel = `${device.gpu.name} (${device.memoryGB}GB${device.unifiedMemory ? ' unified memory' : list.length > 1 ? ' pooled' : ''})`;
} else if (macRam) {
  try { device = readMacFlag(macRam); } catch (error) { console.error(error.message); process.exit(2); }
  isGpu = false; hwLabel = `${device.chip ? `${device.chip} ` : ''}Mac ${device.memoryGB}GB unified memory`;
} else if (has('--detect')) {
  try {
    detection = detectHardware({ catalog: GPUS });
    if (detection.environment && has('--env')) detection.environment = env;
    const found = deviceFromDetection(detection);
    device = found.device;
    isGpu = detection.kind !== 'apple';
    hwLabel = found.label.replace(/\)$/, ', detected)');
    if (isGpu) {
      receiptCatalogGpu = detection.gpus.every((gpu) => gpu.series !== 'detected');
      receiptCards = detection.gpus.length;
    }
  } catch (error) {
    console.error(error.message);
    process.exit(2);
  }
} else { console.error('need --gpu "<name>", --mac <GB>, or --detect'); process.exit(2); }

if (has('--env') && (!isGpu || device.unifiedMemory)) stop(`--env is for graphics cards with their own memory: ${isGpu ? `${device.gpu.name} shares one memory with its own system` : 'on a Mac the system part is always counted'}`);

// ── --system-ram: 전문가 층 일부를 컴퓨터 메모리에 두는 실행까지 답한다 ──
const ramRaw = flag('--system-ram');
const systemRamGB = ramRaw !== undefined && /^\d+(\.\d+)?$/.test(ramRaw) ? Number(ramRaw) : null;
if (ramRaw !== undefined && !(systemRamGB > 0)) stop(`--system-ram is the PC's memory in GB, e.g. --system-ram 32 (got "${ramRaw}")`);
if (systemRamGB && !isGpu) { console.error('--system-ram is for graphics cards: a Mac has one memory, so give it with --mac'); process.exit(2); }
if (systemRamGB && device.unifiedMemory) { console.error(`--system-ram is for graphics cards with their own memory: ${device.gpu.name} has one memory for everything`); process.exit(2); }
if (systemRamGB && device.gpuCount > 1) { console.error('--system-ram is calculated for one graphics card so far — leave it out to get the answer for the cards alone'); process.exit(2); }

let model = null;
let receiptCatalogModel = true;
let modelSource;
let asked = null; // 모델 칸에 넣은 것(readModelInput) — 링크·파일 이름에 단계가 있으면 --quant의 기본값이 된다
let remote = null; // 붙여넣은 저장소에서 읽은 것
if (!TOP) {
  // 해석은 엔진 정본만 쓴다 — CLI와 웹(fitllm.run)이 같은 질의에 다른 모델을 답하면 안 된다.
  // 모호하면 임의로 고르지 않고 후보를 보여주고 exit 2 (fail-closed).
  // 붙여넣은 Hugging Face 주소는 org/model로 줄여 카탈로그부터 찾는다(org/model을 직접 준 것과 같은 답).
  // 모델 카드의 실행 명령(ollama run … · llama-server -hf …)도 그대로 받는다.
  // 내려받은 파일 이름(X-Q4_K_M.gguf)과 Ollama 꼬리표(x:8b-q4_K_M)에서는 단계를 떼어 --quant의 기본값으로 쓴다.
  asked = readModelInput(modelInput);
  const check = () => { try { assertCounted(asked, device, model); } catch (error) { stop(error.message); } };
  check(); // 명령과 장비만으로 아는 것
  const mr = resolveLocalModel(asked.name);
  if (mr.status === 'ambiguous') {
    console.error(`ambiguous model: "${modelInput}" — ${mr.total} matches: ${mr.candidates.map((c) => c.name).join(', ')}${mr.total > mr.candidates.length ? ', …' : ''}`);
    console.error('pass one exactly — refusing to guess which model you meant.');
    process.exit(2);
  }
  model = mr.status === 'resolved' ? mr.match : null;
  if (!model && asked.ref) {
    try {
      remote = await fetchHfModel(modelInput, { want: flag('--quant') });
      model = modelFromHfRepo(remote);
      asked.tier = remote.tier;
      receiptCatalogModel = false;
      modelSource = { type: 'huggingface', id: remote.id, revision: remote.revision, ...(model.builds ? { baseModel: model.builds.baseId } : {}) };
    } catch (error) {
      console.error(`Hugging Face model rejected: ${error.message}`);
      process.exit(2);
    }
  }
  if (asked.prefillStep && !isGpu) device = { ...device, prefillStep: asked.prefillStep };
  if (!model) {
    // 'GLM-4.7'을 GLM-4.7-Flash로 바꿔 답하지 않는다 — 가까운 이름은 제안으로만 보여 준다.
    const hint = mr.candidates.length ? ` — did you mean: ${mr.candidates.slice(0, 3).map((c) => c.name).join(', ')}?` : '';
    console.error(`unknown model: "${modelInput}"${hint} — try: npx fitllm --list or pass a public org/model Hugging Face ID`);
    process.exit(2);
  }
  check(); // 모델을 알아야 아는 것 — 층 수, 그 저장소에 GGUF가 있는지
}

// ── quant / ctx / kv ──
const kvRaw = flag('--kv');
if (kvRaw != null && !['16', '8', '4'].includes(kvRaw)) { // 'q8'을 16비트로 바꿔 답하지 않는다
  console.error(`--kv must be 16, 8 or 4 (got "${kvRaw}")`);
  process.exit(2);
}
if (asked?.kvBits && kvRaw != null && Number(kvRaw) !== asked.kvBits) stop(`"${modelInput}" asks for ${asked.kvBits === 8 ? 'an' : 'a'} ${asked.kvBits}-bit cache, but you also passed --kv ${kvRaw} — keep one of them`);
const kvBits = kvRaw != null ? Number(kvRaw) : asked?.kvBits ?? 16;
const rawQ = flag('--quant');
// --quant 해석 — 카드는 GGUF 단계, 맥은 MLX 비트(4·8·16) 또는 GGUF 단계. 모르는 값은 다른 정밀도로 바꿔 답하지 않고 2로 끝낸다.
function askedQuant(value) {
  const [, bits] = /^(4|8|16)(?:-?bits?)?$/i.exec(String(value).trim()) || [];
  if (bits && !isGpu) return { label: `${bits}-bit`, bpw: Number(bits) };
  const tier = GPU_QUANTS.find((x) => x.tier === standardTier(String(value)));
  if (tier) return { label: tier.tier, bpw: tier.bpw };
  const tiers = GPU_QUANTS.map((x) => x.tier).join(', ');
  console.error(isGpu ? `unknown GGUF tier "${value}" — one of: ${tiers}` : `unknown precision "${value}" — on a Mac: 4, 8 or 16 (MLX), or a GGUF tier: ${tiers}`);
  process.exit(2);
}

const EN = (ko, en) => en; // CLI output is English
// 최대 문맥 — 여유를 남기는 값과, 빠듯해도 들어가는 값. 빠듯한 판정이면 앞의 값은 방금 답한 문맥보다 작다. 둘 다 1K가 안 되면 null.
function contextReach({ verdict, maxContext, maxContextTight }, { brief = false } = {}) {
  const [roomy, most] = [maxContext, maxContextTight].map((n) => formatTokens(n, EN));
  if (maxContextTight < 1024) return null;
  if (roomy === most) return `~${most}`;
  if (maxContext < 1024 || (brief && verdict === 'tight')) return `~${most} at most`;
  return brief ? `~${roomy}` : `~${roomy} with room to spare, ~${most.replace(' tokens', '')} at most`;
}
// 이름만으로 답할 때 센 파일과 같은 이름의 다른 파일(Ollama로 물었으면 Ollama가 내려받는 파일)
let ollama = null; // ollamaFile의 결과
const publicFilesJson = ({ tier, ...files }) => ({
  tier,
  ...Object.fromEntries(Object.entries(files).map(([key, f]) => [key, { repo: f.repo, sizeGB: +f.sizeGB.toFixed(2), ...(f.usedGB === undefined ? {} : { usedGB: +f.usedGB.toFixed(2), fits: f.fits }) }])),
});
function publicFileLines(s) {
  const { tier, counted, largest, smallest } = s.publicFiles;
  const released = s.model.nativeFp4Params && tier !== 'FP16'; // 4비트로 출시된 모델 — 단계 이름이 아니라 출시 형식 그대로의 파일이다
  const kind = released ? 'file' : `${tier} file`;
  const size = `(${fmtGB(counted.sizeGB)} GB)`;
  const lines = ollama?.tier ? [`counted: the file Ollama downloads, ${counted.repo} ${size}`]
    : [`counted: the ${kind} people download most${counted.repo ? `, ${counted.repo}` : ' of a model with the same tensors'} ${size}${released ? '; it keeps the released 4-bit weights' : ''}${asked?.ollama ? "; we do not know the size of Ollama's own" : ''}`];
  if (largest && largest.usedGB > s.used && s.verdict !== 'no') { // 센 파일도 안 들어가면 더 큰 파일은 할 말이 아니다
    const why = s.verdict === 'tight' && s.free >= s.memoryGB * s.device.headroomRatio ? ' — that is why this says TIGHT' : '';
    lines.push(`other ${kind}s differ: ${largest.repo ?? 'the biggest public one'} is ${fmtGB(largest.sizeGB)} GB and needs ${fmtGB(largest.usedGB)} GB here${largest.fits ? '' : `, too much${why}`}`);
  }
  if (s.verdict === 'tight' && smallest?.repo && smallest.usedGB < s.used && s.memoryGB - smallest.usedGB >= s.memoryGB * s.device.headroomRatio) {
    lines.push(`a smaller ${kind} leaves room: ${smallest.repo} is ${fmtGB(smallest.sizeGB)} GB and needs ${fmtGB(smallest.usedGB)} GB here`);
  }
  return lines;
}
const offloadJson = (o) => ({
  verdict: o.verdict, ...(o.reason ? { reason: o.reason } : {}), cpuMoe: o.cpuMoe, layersInRam: o.layers, expertLayers: o.expertLayers,
  cardUsedGB: +o.cardUsedGB.toFixed(2), ramWeightsGB: +o.ramWeightsGB.toFixed(2), ramReserveGB: o.ramReserveGB, ramNeededGB: +o.ramNeededGB.toFixed(2), systemRamGB: o.systemRamGB,
  ...(o.tableOnDiskGB ? { tableOnDiskGB: +o.tableOnDiskGB.toFixed(2) } : {}), // llama.cpp가 파일에서 바로 읽는 표 — RAM에 넣지 않은 몫
  ...(o.upperBound ? { upperBound: true } : {}), // 이 파일의 층별 크기를 읽지 않은 답
  ...(o.largest ? { largest: { // 같은 이름의 가장 큰 공개 파일이면
    repo: o.largest.repo, sizeGB: +o.largest.sizeGB.toFixed(2), verdict: o.largest.verdict, ...(o.largest.reason ? { reason: o.largest.reason } : {}),
    cpuMoe: o.largest.cpuMoe, layersInRam: o.largest.layers, cardUsedGB: +o.largest.cardUsedGB.toFixed(2), ramNeededGB: +o.largest.ramNeededGB.toFixed(2),
  } } : {}),
});
const largerFile = (o) => `the larger file ${o.largest.repo} (${fmtGB(o.largest.sizeGB)} GB)`;

const envJson = isGpu && !device.unifiedMemory ? { env: device.env } : {}; // 운영체제 몫을 고를 수 있는 장비에서만
// ── --top: "이 하드웨어에서 뭘 돌릴 수 있나" — 모델별 최고 quant 티어로 fit 스캔 ──
if (TOP) {
  const nRaw = flag('--top');
  const n = /^\d+$/.test(nRaw || '') ? Math.max(1, parseInt(nRaw, 10)) : Infinity; // --top 뒤가 플래그면 전체
  const ctxReq = ctxRequested; // 검증 완료된 공용 값 — TOP 경로도 동일 가드 적용
  // 티어는 최고 정밀도부터 시도 (fit되는 가장 좋은 quant를 그 모델의 대표로). --quant 지정 시 그 티어만.
  let tiers;
  if (rawQ) tiers = [askedQuant(rawQ)];
  else if (isGpu) tiers = [...GPU_QUANTS].sort((a, b) => b.bpw - a.bpw).map((t) => ({ label: t.tier, bpw: t.bpw }));
  else tiers = [16, 8, 4].map((bits) => ({ label: `${bits}-bit`, bpw: bits }));
  const fits = [];
  const leftOut = []; // 물은 문맥을 읽지 못하는 모델 — 더 짧은 문맥의 답을 섞지 않는다
  for (const m of LOCAL_MODELS) {
    if (!m.totalParams) continue;
    if (ctxFlagRaw != null && m.maxContext < ctxReq) { leftOut.push({ model: m.name, maxContext: m.maxContext }); continue; }
    const c = Math.min(ctxReq, m.maxContext);
    const quantOf = (t) => ({ weightBpw: t.bpw, kvBits });
    // 최고 단계부터 보고 처음 맞는 것을 그 모델의 대표로 삼는다. 카드만으로 들어가는 단계가 있으면 그것이 먼저다 — RAM을 쓰면 더 느리다
    const own = tiers.find((t) => simulate(m, device, c, quantOf(t)).verdict !== 'no');
    const shared = !own && systemRamGB ? tiers.find((t) => simulateOffload(m, device, c, quantOf(t), { systemRamGB })?.verdict === 'yes') : null;
    const t = own || shared;
    if (t) fits.push({ m, t, s: simulate(m, device, c, quantOf(t)), offload: shared ? simulateOffload(m, device, c, quantOf(t), { systemRamGB }) : null });
  }
  fits.sort((a, b) => b.m.totalParams - a.m.totalParams); // 파라미터 수 내림차순 — 크기 순일 뿐 품질 순위 아님
  const top = Number.isFinite(n) ? fits.slice(0, n) : fits;
  if (has('--json')) {
    console.log(JSON.stringify({
      hardware: hwLabel, ...envJson, ...(systemRamGB ? { systemRamGB } : {}), ctx: ctxReq, kvBits, rankedBy: 'total parameter count (size only — not a quality ranking)',
      fits: top.map(({ m, t, s, offload }) => ({
        model: m.name, params_b: m.totalParams, quant: t.label, verdict: s.verdict,
        usedGB: +s.used.toFixed(2), freeGB: +s.free.toFixed(2), maxContext: s.maxContext, maxContextTight: s.maxContextTight,
        ...(offload ? { runsWithSystemRam: true, offload: offloadJson(offload) } : {}), // verdict는 카드만의 답이다
        ...(s.kvBits === kvBits ? {} : { kvBits: s.kvBits }), // 그 모델의 캐시를 줄이지 못하면 16비트로 센다
        ...(s.publicFiles ? { publicFiles: publicFilesJson(s.publicFiles) } : {}),
        ...(s.structuralAssumptions ? { structuralAssumptions: s.structuralAssumptions } : {}),
      })),
      ...(leftOut.length ? { leftOut } : {}),
      engine: 'fitllm-engine', detection, modelSource,
    }, null, 2));
  } else {
    const where = `${hwLabel}${systemRamGB ? ` + ${systemRamGB} GB of RAM` : ''}`;
    if (!top.length) {
      console.log(`✗ nothing in the built-in catalog fits ${where} at ${formatTokens(ctxReq, EN)} — try --kv 8 or a smaller --ctx`);
    } else {
      console.log(`What fits ${where} @ ${formatTokens(ctxReq, EN)}${kvBits !== 16 ? `, KV Q${kvBits}` : ''} — best quant per model, largest first (size ≠ quality):`);
      const W = Math.max(...top.map(({ m }) => m.name.length));
      const notes = new Map(); // 전제는 여러 모델이 같이 쓴다 — 줄마다 번호만 달고 문장은 목록 아래에 한 번 적는다
      const markOf = ({ id, statement }) => { if (!notes.has(id)) notes.set(id, { n: notes.size + 1, statement }); return `[${notes.get(id).n}]`; };
      top.forEach(({ m, t, s, offload }, i) => {
        const mark = s.verdict === 'tight' ? '△' : '✓';
        const memory = offload ? `${fmtGB(offload.cardUsedGB)}/${s.memoryGB} GB + ${fmtGB(offload.ramNeededGB)}/${systemRamGB} GB of RAM` : `${fmtGB(s.used)}/${s.memoryGB} GB`;
        const reach = !offload && contextReach(s, { brief: true });
        const marks = (s.structuralAssumptions || []).map(markOf).join('');
        console.log(`  ${String(i + 1).padStart(2)}. ${m.name.padEnd(W)}  ${String(+m.totalParams.toFixed(1)).padStart(6)}B  ${t.label.padEnd(6)}  ${mark} ${memory}${reach ? `  max ctx ${reach}` : ''}${marks ? `  ${marks}` : ''}`);
      });
      for (const [id, { n: number, statement }] of notes) console.log(`  [${number}] ${id}: ${statement}`);
      if (leftOut.length) console.log(`  left out, because they read fewer than ${formatTokens(ctxReq, EN)}: ${leftOut.map((m) => `${m.model} (${formatTokens(m.maxContext, EN).replace(' tokens', '')})`).join(', ')}`);
      if (top.some(({ offload }) => offload)) console.log('  "GB of RAM" rows keep part of the experts in system RAM (llama.cpp --n-cpu-moe; 10 GB counted for the system and other programs): slower than a model that fits on the card');
      console.log('  architecture inputs pinned to official configs; runtime/OS reserves are estimates — audit: github.com/click6067-ship-it/fitllm-engine');
    }
  }
  process.exit(top.length ? 0 : 1);
}
let weightBpw, quantLabel;
if (rawQ && asked?.tier && standardTier(rawQ) !== standardTier(asked.tier) && !(model.builds && pickHfBuild(model.builds.files, rawQ) === pickHfBuild(model.builds.files, asked.tier))) {
  stop(`"${modelInput}" asks for ${asked.tier}, but you also passed --quant ${rawQ} — keep one of them`);
}
const loadsReleased = Boolean(asked?.released && !rawQ && !model.builds); // vLLM · mlx-lm에 원본 저장소를 준 명령, 원본 가중치 파일의 링크
const released = loadsReleased && releasedWeights(model, { totalSize: remote?.totalSize, mac: !isGpu }); // 없으면 16비트로 센다(맥)
let notCounted = []; // 그 파일을 여는 프로그램이 함께 올릴 수 있는데 세지 않은 것
if (model.builds) { // 양자화 저장소 — 그 저장소에 있는 파일로만 답한다
  const want = rawQ || asked.tier;
  try {
    const tier = pickHfBuild(model.builds.files, want);
    if (tier) await fetchFileFacts(model, tier, device, { revision: modelSource.revision, split: Boolean(systemRamGB) });
    const build = hfBuildFor(model, want, device);
    weightBpw = build.weightBpw; quantLabel = build.tier;
    if (asked.encoder) model = withEncoder(model, build.encoder);
    else if (build.encoder) notCounted = [{ what: 'image encoder', bytes: build.encoder.bytes }];
    modelSource.file = { tier: build.tier, bytes: build.bytes };
  } catch (error) {
    console.error(error.message);
    process.exit(2);
  }
} else if (released) { // 출시 파일 그대로, 전부 장비에
  model = released;
  ({ tier: quantLabel, weightBpw } = hfBuildFor(model, null, device));
} else {
  const want = rawQ || asked?.tier;
  if (asked?.ollama) ollama = ollamaFile(model, want ? standardTier(want) : null);
  if (ollama) model = ollama.model;
  const quant = askedQuant(ollama?.tier || want || (loadsReleased ? '16' : isGpu || asked?.ollama ? 'Q4_K_M' : '8')); // Ollama는 맥에서도 GGUF를 연다
  weightBpw = quant.bpw; quantLabel = ollama?.label ?? quant.label;
  if (!ollama && model.ollama?.encoder && !loadsReleased && !/-bit$/.test(quantLabel)) notCounted = [{ what: 'image encoder', bytes: model.ollama.encoder }]; // 이름으로 물은 GGUF
}
const sized = (list) => list.map(({ what, bytes }) => ({ what, sizeGB: +(bytes / 1024 ** 3).toFixed(2) }));
const alongside = model.alsoLoaded ?? [];
const macGguf = !isGpu && (model.builds ? model.builds.kind === 'gguf' : !/-bit$/.test(quantLabel)); // 맥에서 llama.cpp로 여는 파일
const slots = asked?.slots && (isGpu || macGguf) ? asked.slots : null;
if (slots) model = { ...model, chatSlots: slots };
const ctxOfCommand = asked?.wholeCtx ? model.maxContext : asked?.ctx ?? null; // 붙여넣은 명령의 -c. vLLM은 말하지 않으면 모델의 문맥 전체다
if (ctxOfCommand && asked.wholeCtx !== '--max-model-len' && ctxFlagRaw != null && ctxOfCommand !== ctxRequested) stop(`"${modelInput}" asks for ${ctxOfCommand} tokens, but you also passed --ctx ${ctxRequested} — keep one of them`);
const ctxAsked = ctxFlagRaw != null ? ctxRequested : ctxOfCommand;
if (ctxAsked > model.maxContext) { // 모델이 읽지 못하는 길이 — 더 짧은 문맥의 답에 exit 0을 주지 않는다
  console.error(`--ctx ${ctxAsked} is more than ${modelSource?.id || model.name} can read (${model.maxContext} tokens at most)`);
  process.exit(2);
}
const ctx = Math.min(ctxAsked ?? ctxRequested, model.maxContext);

// ── verdict ──
const s = simulate(model, device, ctx, { weightBpw, kvBits });
if (s.kvBits !== kvBits) { // 프로그램이 만들지 않는 캐시 — 16비트로 센 답에 exit 0을 주지 않는다
  const why = isGpu || macGguf
    ? 'its attention head width is not a multiple of 32, so llama.cpp refuses to start with an 8-bit or 4-bit cache.'
    : 'mlx-lm cannot quantize the cache of a model with a sliding window, a compressed cache, or a head width that is not a multiple of 64.';
  const word = { yes: 'fits', tight: 'is tight', no: "won't fit" }[s.verdict];
  console.error(`--kv ${kvBits} does not work for ${modelSource?.id || model.name}: ${why}`);
  console.error(`with --kv 16 it ${word}: ${fmtGB(s.used)} of ${s.memoryGB} GB`);
  process.exit(2);
}
const offload = isGpu ? simulateOffload(model, s.device, ctx, { weightBpw, kvBits }, { systemRamGB }) : null; // 카드만으로 들어가면 null
const runsWithRam = Boolean(systemRamGB && offload?.verdict === 'yes');
const inThisPc = s.verdict !== 'no' ? true : offload ? offload.verdict === 'yes' : null; // null = 계산하지 않는 배치(전문가가 없는 모델을 층째 RAM에)
const basis = has('--why') ? buildExplanation({
  model,
  device: s.device,
  simulation: s,
  quantLabel,
  kvBits,
  ctx,
  modelSource,
  detection,
}) : null;
if (MEASURE) {
  try {
    if (!isGpu && !detection) throw new Error('Mac measurement reports require --detect so the chip identity is recorded');
    const measurementKind = flag('--kind');
    const predictedByKind = {
      generation_peak: { value: s.used - s.reserve, metric: 'process_total_without_os_reserve' },
      system_total_peak: { value: s.used, metric: 'predicted_total_to_run_gb' },
    };
    const comparison = predictedByKind[measurementKind] || { value: null, metric: null };
    const report = buildMeasurementReport({
      model: model.name,
      hardware: isGpu ? device.gpu.name : `${detection.chip} ${detection.ramGB}GB`,
      quant: quantLabel,
      ctx,
      kvBits,
      measured: flag('--measured'),
      kind: measurementKind,
      unit: flag('--unit'),
      runtime: flag('--runtime'),
      predicted: comparison.value,
      predictedMetric: comparison.metric,
    });
    if (has('--json')) console.log(JSON.stringify(report, null, 2));
    else {
      console.log(JSON.stringify(report.candidate, null, 2));
      console.log(`review and submit manually: ${report.issueUrl}`);
      console.log('nothing was uploaded');
    }
    process.exit(0);
  } catch (error) {
    console.error(`measurement candidate rejected: ${error.message}`);
    process.exit(2);
  }
}
if (has('--json')) {
  console.log(JSON.stringify({
    model: model.name, hardware: hwLabel, ...envJson, quant: quantLabel, kvBits, ctx, ...(slots ? { chatSlots: slots.count } : {}),
    verdict: s.verdict, usedGB: +s.used.toFixed(2), memoryGB: s.memoryGB, freeGB: +s.free.toFixed(2),
    breakdown: { paramGB: +s.param.toFixed(2), kvGB: +s.kv.toFixed(2), linearStateGB: +s.linearState.toFixed(2), overheadGB: +s.rtDyn.toFixed(2), reserveGB: +s.reserve.toFixed(2) }, // reserve 병기 분해는 rtDyn(s.rt는 Apple 고정 2GB 중복). linearState=선형어텐션 고정상태(표준 어텐션은 0)
    ...(isGpu || macGguf ? {} : { promptTableGB: +s.promptTableGB.toFixed(2) }), // overheadGB 가운데 MLX가 긴 프롬프트를 읽을 때 잡는 점수 표
    maxContext: s.maxContext, maxContextTight: s.maxContextTight, engine: 'fitllm-engine', detection, modelSource,
    ...(systemRamGB ? { runsWithSystemRam: inThisPc } : {}), // verdict는 카드만의 답 — 종료 코드는 둘을 함께 본다
    ...(offload ? { offload: offloadJson(offload) } : {}),
    ...(s.publicFiles ? { publicFiles: publicFilesJson(s.publicFiles) } : {}), // 이름만으로 답할 때 센 GGUF 파일
    ...(alongside.length ? { alsoLoaded: sized(alongside) } : {}), ...(notCounted.length ? { notCounted: sized(notCounted) } : {}), // paramGB에 들어 있는 것 · 들어 있지 않은 것
    ...(s.structuralAssumptions ? { structuralAssumptions: s.structuralAssumptions } : {}),
    ...(basis ? { basis } : {}),
  }, null, 2));
} else {
  const WORD = { yes: 'FITS', tight: 'TIGHT', no: "WON'T FIT" };
  const mark = s.verdict === 'no' ? '✗' : s.verdict === 'tight' ? '△' : '✓';
  const split = offload && `the experts of ${offload.layers} of ${offload.expertLayers} layers`;
  const unread = offload?.upperBound && model.builds; // 붙여넣은 파일의 층별 크기는 --system-ram을 줄 때만 읽는다(머리글 11~17 MB)
  if (runsWithRam) {
    console.log(`✓ RUNS WITH SYSTEM RAM — ${model.name} on ${hwLabel} + ${systemRamGB} GB of RAM @ ${quantLabel}, ${formatTokens(ctx, EN)}${kvBits !== 16 ? `, KV Q${kvBits}` : ''}`);
    console.log(`  card ${fmtGB(offload.cardUsedGB)} / ${s.memoryGB} GB · RAM ${fmtGB(offload.ramWeightsGB)} of weights + ${offload.ramReserveGB} for the system and other programs = ${fmtGB(offload.ramNeededGB)} / ${systemRamGB} GB`);
    console.log(`  ${split} stay in RAM (llama.cpp picks this by itself; to set it: --n-cpu-moe ${offload.cpuMoe}). Slower than a model that fits on the card.`);
    if (offload.tableOnDiskGB) console.log(`  ${fmtGB(offload.tableOnDiskGB)} GB of the file (a lookup table) is read from disk while it runs, so keep it on a fast SSD.`);
    if (unread) console.log('  the header of this file could not be read, so the card and RAM numbers are an upper bound.');
    if (offload.largest?.verdict === 'no') console.log(`  ${largerFile(offload)} does not run this way: it needs ${offload.largest.reason === 'card' ? `${fmtGB(offload.largest.cardUsedGB)} GB on the card` : `${fmtGB(offload.largest.ramNeededGB)} GB of RAM`}`);
    console.log('  on the card alone:');
  }
  console.log(`${mark} ${WORD[s.verdict]} — ${model.name} on ${hwLabel} @ ${quantLabel}, ${formatTokens(ctx, EN)}${kvBits !== 16 ? `, KV Q${kvBits}` : ''}`);
  const lsPart = s.linearState > 0 ? ` + linear-state ${fmtGB(s.linearState)}` : ''; // 하이브리드 선형 어텐션만 표시(표준 어텐션은 0이라 생략)
  console.log(`  weights ${fmtGB(s.param)} + KV ${fmtGB(s.kv)}${lsPart} + overhead ${fmtGB(s.rtDyn)}${s.promptTableGB > 0.25 ? ` (${fmtGB(s.promptTableGB)} of it to read the prompt)` : ''} + reserve ${fmtGB(s.reserve)}${envJson.env && has('--env') ? ` (${env})` : ''} = ${fmtGB(s.used)} / ${s.memoryGB} GB  (${s.verdict === 'no' ? 'short by ' + fmtGB(-s.free) : 'free ' + fmtGB(s.free)} GB)`);
  // 칩을 대면 새 MLX로 센다 — 옛 버전은 M5에서도 표를 통째로 만든다
  const olderMlx = s.device.type === 'apple' && s.device.chip ? simulate(model, s.memoryGB, ctx, { weightBpw, kvBits }).used : 0;
  if (olderMlx > s.used + 1) console.log(`  (for macOS 26.2 and MLX 0.32.5 or later; older versions need ${fmtGB(olderMlx)} GB)`);
  if (loadsReleased) console.log(`  counted: the released weights ${released ? `(${fmtGB(s.param)} GB)` : 'at 16-bit'}, because that is what this ${/\s/.test(modelInput.trim()) ? 'command' : 'file'} loads${isGpu ? ', all of them on the card' : ''}; for a GGUF file add --quant Q4_K_M`);
  if (modelSource?.file) console.log(`  weights are the real size of the ${modelSource.file.tier} ${model.builds.kind === 'gguf' ? 'file' : 'build'} in ${modelSource.id}; structure from ${modelSource.baseModel}`);
  if (s.publicFiles) for (const line of publicFileLines(s)) console.log(`  ${line}`);
  const withSize = (list) => list.map(({ what, bytes }) => `its ${what} (${fmtGB(bytes / 1024 ** 3)} GB)`).join(' and ');
  if (alongside.length) console.log(`  counted with it: ${withSize(alongside)}, which ${asked.ollama || /^ollama /.test(modelInput) ? 'Ollama loads too' : 'this command loads too (--no-mmproj leaves it out)'}`);
  if (notCounted.length && inThisPc) console.log(`  not counted: ${withSize(notCounted)}. llama.cpp -hf and Ollama load it too; without pictures you can leave it out (llama-server --no-mmproj)`);
  const slotsGB = slots ? s.used - simulate({ ...model, chatSlots: undefined }, device, ctx, { weightBpw, kvBits }).used : 0;
  if (slotsGB > 0.25) console.log(`  counted for ${slots.count} chat slots, ${/(?:^|\s)(?:-np|--parallel)(?:\s|=)/.test(modelInput) ? 'as the command says' : `which ${/^lms\b/.test(modelInput) ? 'LM Studio' : 'llama-server'} opens by default`}: ${fmtGB(slotsGB)} GB more than one${/^lms\b/.test(modelInput) ? '' : ' (-np 1)'}`);
  const atCtx = formatTokens(ctx, EN);
  if (asked?.wholeCtx === '--max-model-len') console.log(ctx === model.maxContext ? `  ${atCtx}: vLLM takes the whole context of the model unless the command has --max-model-len` : `  ${atCtx}: add --max-model-len ${ctx} to the command, or vLLM takes the whole context of the model (${formatTokens(model.maxContext, EN)})`);
  for (const { id, statement } of s.structuralAssumptions || []) {
    console.log(`  premise [${id}]: ${statement}`);
  }
  if (detection?.kind === 'gpu' && detection.adapters.length > 1) {
    const adapters = detection.adapters.map((adapter) => `${adapter.name}${adapter.vramGB ? ` ${adapter.vramGB}GB` : ''}`).join(' + ');
    console.log(`  detected adapters: ${adapters}`);
    console.log('  pooling assumption: layers are split across cards; each single layer must fit on one card');
  }
  if (contextReach(s)) console.log(`  max context at this quant: ${contextReach(s)}`);
  if (s.verdict === 'no') {
    const fix = isGpu ? suggestFixGpu(model, s.device, ctx, { weightBpw, kvBits }, EN) : suggestFix(model, device, ctx, { weightBpw, kvBits }, EN);
    if (offload && !runsWithRam) {
      const sizes = [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048];
      const need = sizes.find((gb) => gb >= offload.ramNeededGB);
      const here = detection ? totalmem() / 1024 ** 3 : null;
      if (unread && systemRamGB) console.log('  → the header of this file could not be read, so the numbers for card + RAM are an upper bound');
      if (offload.reason === 'card' && unread && !systemRamGB) console.log("  → it may run with part of it in the PC's own memory: add --system-ram <GB> to count that (reads the first 11–17 MB of the file)");
      else if (offload.reason === 'card' && offload.upperBound) console.log(`  → system RAM may not be enough: with every expert layer in RAM the card needs up to ${fmtGB(offload.cardUsedGB)} GB`);
      else if (offload.reason === 'card') console.log(`  → system RAM does not help: with every expert layer in RAM the card still needs ${fmtGB(offload.cardUsedGB)} GB`);
      else if (offload.reason === 'ram') console.log(`  → with ${systemRamGB} GB of system RAM it does not run either: ${split} would have to stay there, which needs ${fmtGB(offload.ramNeededGB)} GB`);
      else if (need) {
        console.log(`  → it runs in a PC with ${need} GB of system RAM${offload.tableOnDiskGB ? ' and a fast SSD' : ''}: ${split} stay there (llama.cpp --n-cpu-moe ${offload.cpuMoe}), slower than on the card${here ? `. This PC has ${fmtGB(here)} GB, ${here >= offload.ramNeededGB ? 'enough' : `it needs ${fmtGB(offload.ramNeededGB)}`}` : `. Check yours: --system-ram ${need}`}`);
        const larger = offload.largest && (offload.largest.reason === 'card' ? null : sizes.find((gb) => gb >= offload.largest.ramNeededGB));
        if (offload.largest?.reason === 'card') console.log(`    ${largerFile(offload)} does not: with every expert layer in RAM it still needs ${fmtGB(offload.largest.cardUsedGB)} GB on the card`);
        else if (larger > need) console.log(`    ${largerFile(offload)} needs a PC with ${larger} GB`);
      }
    }
    if (systemRamGB && inThisPc === null) {
      console.log(loadsReleased ? '  → system RAM: only llama.cpp splits a model between the card and RAM this way; for that answer add --quant Q4_K_M'
        : '  → system RAM: not calculated for this model — only mixture-of-experts models are (experts in RAM); whole layers in RAM would be much slower');
    }
    console.log(`  → ${fix.text}`);
    if (s.promptTableGB > 0 && !s.device.chip) {
      const m5 = simulate(model, appleDevice(s.memoryGB, { chip: 'M5' }), ctx, { weightBpw, kvBits });
      const newer = Object.keys(MACBOOK_RAM_GROUPS).find((chip) => /^M[5-9]/.test(chip) && MACBOOK_RAM_GROUPS[chip].includes(s.memoryGB)) || 'M5';
      if (m5.verdict !== 'no') console.log(`  → an M5 or newer Mac with this much memory ${m5.verdict === 'yes' ? 'fits it' : 'just fits it'} (${fmtGB(m5.used)} GB): name yours, e.g. --mac "${newer} ${s.memoryGB}"`);
    }
    // 판정 범위 — 이 장비 메모리에 전부 올리는 계산이다. RAM으로 넘치거나 SSD에서 스트리밍하는 엔진까지 '실행 불가'라고 하지 않는다.
    console.log(`  (checked before a ~${fmtGB((s.publicFiles && s.publicFiles.counted.sizeGB + alongside.reduce((sum, f) => sum + f.bytes, 0) / 1024 ** 3) ?? s.param + (s.pleOffloadGB || 0) + (s.inputTableGB || 0))} GB download; engines that ${offload ? '' : 'overflow to RAM or '}stream from SSD are not calculated)`);
  }
  // canonical 슬러그(v2 /r 파서와 동일 규칙) — 비기본 ctx/kv도 영수증이 같은 조건으로 재계산하게 토큰 포함.
  // v2가 표현 못 하는 입력(카탈로그 밖 GPU·9카드+·Mac 2048GB 초과)은 깨진 URL 대신 명시 안내만.
  // fitllm.run 영수증은 맥의 GGUF 단계와 칩 이름을 아직 읽지 못한다 — 다른 조건의 답을 여는 주소는 내지 않는다.
  const chipMatters = s.device.chip && s.used !== simulate(model, s.memoryGB, ctx, { weightBpw, kvBits }).used;
  const noReceipt = runsWithRam ? 'receipts answer for the card alone, which this model does not fit'
    : !receiptCatalogModel ? 'receipts are for models on our list, not for a pasted repository'
    : released || (loadsReleased && isGpu) ? `receipts count ${isGpu ? 'GGUF files' : 'Macs at 4, 8 or 16 bits'}, not the released weights`
    : macGguf ? 'receipts count Macs with MLX builds, not GGUF files'
    : ollama ? "receipts count the file people download most, not Ollama's"
    : slotsGB > 0 ? 'receipts count one chat slot'
    : asked?.prefillStep && !isGpu ? 'receipts count the usual prompt step of 2,048 tokens'
    : chipMatters ? 'receipts count a Mac without its chip name, which needs more memory for a long prompt'
    : !receiptRepresentable({ isGpu, ramGB: isGpu ? 0 : s.memoryGB, totalCards: receiptCards, catalogGpu: receiptCatalogGpu }) ? 'receipts cover catalog GPUs, up to 8 cards, and Macs 8–2048GB'
    : null;
  if (noReceipt) console.log(`  receipt: n/a — fitllm.run ${noReceipt}${runsWithRam ? '' : ' (the calculation above is still valid)'}`);
  else {
    const slug = canonicalReceiptSlug({
      modelName: model.name, quantLabel, isGpu,
      hwLabel: hwLabel.split(' (')[0], ramGB: isGpu ? 0 : s.memoryGB,
      ctx, kvBits, maxContext: model.maxContext, env: envJson.env,
    });
    console.log(`  receipt: https://fitllm.run/r/${slug}`);
  }
  if (basis) {
    console.log(`  basis: model ${basis.model.name} (${basis.model.source.type}) · ${basis.model.totalParamsB}B params · ${basis.model.layers} layers`);
    console.log(`  attention: ${basis.attention.kind} · KV ${basis.attention.kvLayers}/${basis.attention.totalLayers} layers · ${basis.attention.kvHeads} heads × ${basis.attention.kvHeadDim} dim`);
    const ck = basis.attention.compressedKv;
    if (ck) console.log(`  compressed KV: ${ck.cachedElementsPerToken} cached elements/token (${ck.caches.map((c) => `${c.layers}×${c.dim}/${c.ratio}`).join(' + ')}) + ${ck.windowSize}-token window × ${ck.windowLayers} layers${ck.tokenStateBytesPerToken ? ` + ${ck.tokenStateBytesPerToken} B/token Engram history` : ''}`);
    console.log(`  hardware evidence: ${basis.hardware.evidence.status} · ${basis.hardware.memoryGB} GiB · ${basis.hardware.environment}`);
    const um = basis.hardware.unifiedMemory;
    if (um) console.log(`  unified-memory reserve${um.units > 1 ? ` (${um.units} units)` : ''}: ${fmtGB(um.notVisibleGiB)} not visible to the OS + ${fmtGB(um.osIdleGiB)} idle OS + ${fmtGB(um.runtimeFixedGiB)} runtime = ${fmtGB(um.reserveGiB)} GiB (sources: ${[...um.sources.osVisible, ...um.sources.osIdle].length} URLs in engine.js)`);
    console.log(`  limitation: ${basis.limitations.join(' ')}`);
  }
  console.log('  architecture inputs pinned to official configs; runtime/OS reserves are estimates — audit: github.com/click6067-ship-it/fitllm-engine');
}
process.exit(s.verdict === 'no' && !runsWithRam ? 1 : 0);
