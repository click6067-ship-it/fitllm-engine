// `fitllm scan` — 이미 받아둔 모델을 읽어 "이거 내 기기에서 되나"를 한 번에 답한다.
//
// 여기서 새로 계산하는 건 없다. provider 가 설치 목록을 주면 해석은 engine 의
// resolveLocalModel, 하드웨어는 detectHardware, 판정은 simulate 가 그대로 한다 —
// CLI 와 웹이 같은 질문에 다른 답을 내면 안 되기 때문이다.
//
// 가장 중요한 규칙: **매핑 실패는 정상 경로다.** 이름이 비슷하다고 카탈로그 행을
// 갖다 붙이면, 사용자는 자기가 가진 것과 다른 모델의 숫자를 받는다. 그건 숫자가
// 없는 것보다 나쁘다. 해석 못 하면 런타임이 알려준 **측정된 사실만** 인용한다.
import { listAllInstalled } from './scan-providers.mjs';
import { detectHardware, deviceFromDetection } from './detect-hardware.mjs';
import {
  LOCAL_MODELS, GPUS, GPU_QUANTS, calcParamMemory, formatTokens, hfBuildFor, installedFile, ollamaFile, readModelInput, simulate, resolveLocalModel, standardTier, fmtGB,
} from '../engine.js';

const DEFAULT_CTX = 8192;

// 런타임이 알려 준 양자화 이름을 우리 표기로 — 맥의 MLX 모델은 비트 수('8bit' → '8-bit'), GGUF는 단계 이름
export function tierName(quant, device) {
  const [, bits] = /^(\d+)[-_ ]?bits?$/i.exec(quant) || [];
  return bits && device?.type === 'apple' ? `${bits}-bit` : standardTier(quant);
}

// 런타임이 양자화를 알려 주지 않으면 설치된 파일의 크기로 단계를 찾는다. 단계 사이는 15% 넘게 떨어져 있다 — 8% 안에 맞는 것이 없으면(32비트 파일 등) null.
function tierBySize(bytes, model) {
  const off = (q) => Math.abs(bytes / (calcParamMemory(model, q.bpw).totalGB * 1024 ** 3) - 1);
  const [nearest] = bytes > 0 && model ? [...GPU_QUANTS].sort((a, b) => off(a) - off(b)) : [];
  return nearest && off(nearest) <= 0.08 ? nearest.tier : null;
}

// 설치된 파일을 그 크기 그대로 센다 → { model, weightBpw, quant }, 셀 수 없으면 null. 크기를 모르면 이름으로 물은 답이다 —
// Ollama의 이름이면 Ollama가 내려받는 파일, 아니면 가장 많이 받는 파일. 단계표에 없는 이름이면 그것도 없다.
export function countInstalled(model, { id, sizeBytes = null, format }, tier, device, { ollama = false } = {}) {
  if (!tier) return null;
  const bits = /^(?:4|8|16)-bit$/.test(tier) ? Number.parseInt(tier, 10) : null; // 맥에서 비트 수로 적힌 것은 MLX다(tierName)
  if (sizeBytes !== null) {
    const counted = installedFile(model, tier, sizeBytes, (format ? format === 'gguf' : !bits) ? 'gguf' : device.type === 'apple' ? 'mlx' : 'safetensors');
    return counted && { model: counted, weightBpw: hfBuildFor(counted, tier, device).weightBpw, quant: tier };
  }
  const own = ollama && !id.includes('/') ? ollamaFile(model, tier) : null;
  const weightBpw = GPU_QUANTS.find((q) => q.tier === (own?.tier ?? tier))?.bpw ?? bits;
  return weightBpw && { model: own?.model ?? model, weightBpw, quant: own?.label ?? tier };
}

function judge(counted, device, ctx) {
  if (!counted || ctx > counted.model.maxContext) return null; // 읽지 못하는 길이에 "들어간다"고 하지 않는다
  const s = simulate(counted.model, device, ctx, { weightBpw: counted.weightBpw, kvBits: 16 });
  return { verdict: s.verdict, quant: counted.quant, usedGB: s.used, freeGB: s.free, maxContext: s.maxContext };
}

function bytesLabel(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return null;
  return `${(bytes / 1073741824).toFixed(1)} GB`;
}

// Ollama 는 "qwen3:0.6b", LM Studio 는 "org/repo", 둘 다 Hugging Face에서 받은 것은 "hf.co/org/X-GGUF:Q4_K_M" 꼴이다.
// 네임스페이스와 **파일을 가리키는 낱말**(-GGUF:단계 · -MLX-4bit · 꼬리표 끝의 단계)만 떼고 나머지는 엔진 해석기에 그대로 넘긴다.
// Ollama 꼬리표의 크기를 떼지 않는 이유: Ollama 에서 `:0.6b` 는 장식이 아니라 모델 정체성이다. 떼면
// "qwen3" 만 남아 0.6B 와 1.7B 사이에서 ambiguous 가 되고, 사용자가 실제로 가진 게
// 무엇인지 아는 상태에서 모른다고 답하게 된다(실측: resolveLocalModel('qwen3:0.6b')
// 는 이미 Qwen3-0.6B 로 해석한다).
export function catalogQueryFor(installedId) {
  const last = String(installedId || '').split('/').pop().trim();
  const repo = /^(?:[a-z\d-]+_)?(.+?)(?:-i1)?-GGUF(?::.*)?$/i.exec(last) ?? /^(.+?)(?:-MLX)?-\d+bit$/i.exec(last); // 앞의 'zai-org_'는 bartowski의 표기
  return repo ? repo[1] : readModelInput(last).name;
}

export function resolveInstalled(installedId, resolver = resolveLocalModel) {
  const query = catalogQueryFor(installedId);
  if (!query) return { status: 'unresolved', model: null };
  const result = resolver(query);
  if (result?.status === 'resolved' && result.canonicalName) {
    const model = LOCAL_MODELS.find((m) => m.name === result.canonicalName) || null;
    return model ? { status: 'resolved', model } : { status: 'unresolved', model: null };
  }
  return { status: result?.status === 'ambiguous' ? 'ambiguous' : 'unresolved', model: null };
}

function describeDevice(device) {
  if (!device) return null;
  if (device.type === 'gpu') {
    const count = device.gpuCount && device.gpuCount > 1 ? ` ×${device.gpuCount}` : '';
    return `${device.gpu?.name || 'GPU'}${count} (${device.memoryGB}GB)`;
  }
  return `${device.chip ? `${device.chip} ` : ''}Mac (${device.memoryGB}GB unified memory)`;
}

// 감지에 실패하면 판정을 지어내지 않는다. 목록은 그대로 보여주되 판정 자리는 비운다.
export function detectDevice({ detect = detectHardware } = {}) {
  try { return deviceFromDetection(detect({ catalog: GPUS })).device; } catch { return null; }
}

export async function buildScan(deps = {}) {
  const providers = await listAllInstalled(deps);
  const device = deps.device !== undefined ? deps.device : detectDevice(deps);
  const ctx = Number.isFinite(deps.ctx) ? deps.ctx : DEFAULT_CTX;

  const groups = providers.map((result) => ({
    provider: result.provider,
    ok: result.ok,
    note: result.note,
    models: result.models.map((installed) => {
      const resolution = resolveInstalled(installed.id, deps.resolver);
      const reported = installed.quant && !/^unknown$/i.test(installed.quant) ? installed.quant : null;
      const tier = reported ? tierName(reported, device) : tierBySize(installed.sizeBytes, resolution.model);
      let verdict = null;
      if (resolution.status === 'resolved' && device) {
        try { verdict = judge(countInstalled(resolution.model, installed, tier, device, { ollama: result.provider === 'ollama' }), device, ctx); } catch { verdict = null; } // 표의 크기를 모르는 파일 등 — 지어내지 않는다
      }
      return {
        installedId: installed.id,
        // 런타임이 알려준 측정된 사실 — 해석 실패해도 이건 참이다.
        reported: {
          sizeBytes: installed.sizeBytes, quant: installed.quant,
          paramSizeLabel: installed.paramSizeLabel, family: installed.family,
        },
        catalogModel: resolution.status === 'resolved' ? resolution.model.name : null,
        resolution: resolution.status,
        fit: verdict,
        ...(device && resolution.status === 'resolved' && !verdict ? { noVerdict: ctx > resolution.model.maxContext ? tooLong(resolution.model, ctx) : noVerdict(installed, reported) } : {}),
      };
    }),
  }));

  return {
    device: device ? { label: describeDevice(device), type: device.type, memoryGB: device.memoryGB } : null,
    ctx,
    providers: groups,
    installedCount: groups.reduce((n, g) => n + g.models.length, 0),
    availableProviders: groups.filter((g) => g.ok).map((g) => g.provider),
  };
}

// 장비도 모델도 아는데 판정하지 않은 까닭
const inK = (n) => formatTokens(n, (ko, en) => en).replace(' tokens', '');
const tooLong = (model, ctx) => `it reads ${inK(model.maxContext)} tokens at most, less than the ${inK(ctx)} asked for`;
export function noVerdict({ sizeBytes = null }, reported) {
  const at = reported ? `at ${reported}` : 'at any precision we list';
  return sizeBytes === null ? `the runtime did not say how big it is, and this engine has no size for ${reported ?? 'an unnamed precision'}`
    : `${bytesLabel(sizeBytes)} on disk is not the size of this model ${at}`;
}

const VERDICT_MARK = { yes: '✓ FITS', tight: '△ TIGHT', no: "✗ WON'T FIT" };

export function renderScan(scan) {
  const lines = [];
  if (!scan.availableProviders.length) {
    // 빈 목록을 "설치된 모델 없음"으로 단정하지 않는다 — 우리가 못 본 것뿐일 수 있다.
    lines.push('No supported runtime answered on this machine.');
    for (const g of scan.providers) lines.push(`  ${g.provider}: ${g.note || 'unavailable'}`);
    lines.push('');
    lines.push('fitllm scan reads Ollama (loopback API) and LM Studio (lms CLI). Start one, or');
    lines.push('check a model by name instead:  fitllm "Gemma 4 31b" --detect');
    return lines.join('\n');
  }

  lines.push(scan.device
    ? `Hardware: ${scan.device.label} · ctx ${scan.ctx.toLocaleString('en-US')} · each model at its installed quant`
    : 'Hardware: not detected — listing installed models without a verdict');
  lines.push('');

  for (const group of scan.providers) {
    if (!group.ok) continue;
    lines.push(`${group.provider} (${group.models.length})`);
    if (!group.models.length) lines.push('  no models installed');
    for (const item of group.models) {
      const size = bytesLabel(item.reported.sizeBytes);
      const facts = [size, item.reported.quant].filter(Boolean).join(' · ');
      if (item.fit) {
        const mark = VERDICT_MARK[item.fit.verdict] || item.fit.verdict;
        lines.push(`  ${mark}  ${item.installedId}  →  ${item.catalogModel} @ ${item.fit.quant}`);
        lines.push(`        ${fmtGB(item.fit.usedGB)} used, ${fmtGB(item.fit.freeGB)} free${facts ? `  (on disk: ${facts})` : ''}`);
      } else if (item.noVerdict) {
        lines.push(`  ?      ${item.installedId}  →  ${item.catalogModel}  (no verdict: ${item.noVerdict})`);
      } else if (item.resolution === 'resolved') {
        lines.push(`  —      ${item.installedId}  →  ${item.catalogModel}  (no hardware detected)`);
      } else {
        // 추측 금지: 판정 자리에 숫자가 아니라 사실을 둔다.
        lines.push(`  ?      ${item.installedId}  —  not in the catalog, no verdict${facts ? `  (on disk: ${facts})` : ''}`);
      }
    }
    lines.push('');
  }
  const unresolved = scan.providers.flatMap((g) => g.models).filter((m) => m.resolution !== 'resolved').length;
  if (unresolved) {
    lines.push(`${unresolved} installed model(s) are not in the catalog. Their size is what the runtime reported;`);
    lines.push('no memory estimate is made for an architecture this engine has not verified.');
  }
  return lines.join('\n').trimEnd();
}
