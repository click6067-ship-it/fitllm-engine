import { ggufTensorBytes, hfBuilds, parseHfRef, resolveLocalModel, safetensorsBytes } from '../engine.js';

const MAX_JSON_BYTES = 1_000_000;
const MAX_METADATA_BYTES = 5_000_000;
const MAX_INDEX_BYTES = 12_000_000;
const DEFAULT_TIMEOUT_MS = 15_000;
const MAX_ORIGIN_HOPS = 4;
const COMMIT_SHA_RE = /^(?:[a-f0-9]{40}|[a-f0-9]{64})$/i;

function positiveSafeInteger(value) {
  return Number.isSafeInteger(value) && value > 0;
}

export function parseHfId(input) {
  return parseHfRef(input)?.id ?? null;
}

async function withDeadline(promise, controller, timeoutMs) {
  let timer;
  try {
    return await Promise.race([
      promise,
      new Promise((_, reject) => {
        timer = setTimeout(() => {
          controller.abort();
          reject(new Error('Hugging Face request timed out'));
        }, timeoutMs);
      }),
    ]);
  } finally {
    clearTimeout(timer);
  }
}

async function readBytesLimited(response, label, maxBytes) {
  const stated = Number(response.headers.get('content-length'));
  if (Number.isFinite(stated) && stated > maxBytes) throw new Error(`${label} is too large`);
  const reader = response.body?.getReader?.();
  if (!reader) {
    const buffer = new Uint8Array(await response.arrayBuffer());
    if (buffer.byteLength > maxBytes) throw new Error(`${label} is too large`);
    return buffer;
  }
  const chunks = [];
  let size = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    size += value.byteLength;
    if (size > maxBytes) {
      await reader.cancel();
      throw new Error(`${label} is too large`);
    }
    chunks.push(value);
  }
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

async function readJsonLimited(response, label, maxBytes = MAX_JSON_BYTES) {
  const bytes = await readBytesLimited(response, label, maxBytes);
  try {
    return JSON.parse(new TextDecoder().decode(bytes));
  } catch {
    throw new Error(`${label} is not valid JSON`);
  }
}

function checkedResponse(response, label) {
  if ([401, 403, 404].includes(response.status)) throw new Error(`${label} is gated, private, or not found`);
  if (!response.ok) throw new Error(`${label} request failed with HTTP ${response.status}`);
  return response;
}

const urlPath = (value) => value.split('/').map(encodeURIComponent).join('/');

// 요청 여러 번이 시한 하나를 나눠 쓴다
function session(fetchImpl, timeoutMs) {
  if (typeof fetchImpl !== 'function') throw new Error('fetch is unavailable in this Node runtime');
  const controller = new AbortController();
  const deadline = Date.now() + timeoutMs;
  const bounded = (operation) => {
    const remaining = deadline - Date.now();
    if (remaining <= 0) {
      controller.abort();
      return Promise.reject(new Error('Hugging Face request timed out'));
    }
    return withDeadline(Promise.resolve().then(operation), controller, remaining);
  };
  const get = (url, options = {}) => bounded(() => fetchImpl(url, { redirect: 'follow', ...options, signal: controller.signal }));
  return { bounded, get };
}

// model metadata를 먼저 읽어 immutable revision을 봉인한다. config·index·shard가 서로 다른
// main 시점을 가리키면 그럴듯하지만 서로 맞지 않는 증거 묶음이 만들어진다.
async function readMetadata({ bounded, get }, id) {
  const response = checkedResponse(await get(`https://huggingface.co/api/models/${urlPath(id)}?blobs=true`), 'model metadata');
  const metadata = await bounded(() => readJsonLimited(response, 'model metadata', MAX_METADATA_BYTES));
  const revision = String(metadata?.sha || '');
  if (!COMMIT_SHA_RE.test(revision)) {
    throw new Error('Hugging Face response did not provide an immutable model revision');
  }
  return { metadata: { ...metadata, id }, revision, root: `https://huggingface.co/${urlPath(id)}/resolve/${revision}` };
}

async function readConfig({ bounded, get }, root) {
  const response = checkedResponse(await get(`${root}/config.json`), 'config.json');
  return bounded(() => readJsonLimited(response, 'config.json'));
}

// 원본 가중치 저장소의 크기 증거
async function readCheckpoint({ bounded, get }, { metadata, revision, root }) {
  // 실제 checkpoint bytes는 blob 크기 합계로만 구한다. index의 metadata.total_size와
  // safetensors.total은 레포에 따라 parameter/element 수라서 바이트로 쓰면 2배 과소계산이 난다.
  // https://huggingface.co/docs/hub/api#get-apimodelsrepoid
  const siblingSizes = new Map(
    (Array.isArray(metadata?.siblings) ? metadata.siblings : [])
      .filter((file) => typeof file?.rfilename === 'string' && positiveSafeInteger(file?.size))
      .map((file) => [file.rfilename, file.size]),
  );
  // index가 있으면 그 레포는 샤드 레포다 — 샤드 합계를 못 만들면 크기를 포기하지, 루트
  // model.safetensors로 내려가지 않는다. "original + fp8" 류 레포는 루트에 훨씬 작은 잔여
  // 파일을 두는데, 거기로 폴백하면 30B급 레포를 몇 B로 읽어 다시 거짓 FITS가 된다.
  let totalSize = null;
  if (siblingSizes.get('model.safetensors.index.json') > MAX_INDEX_BYTES) {
    totalSize = safetensorsBytes(metadata.siblings); // 읽기에는 너무 큰 색인(GLM-5.4 13.2 MB) — 이름이 빠짐없는 조각 묶음만 더한다
  } else {
    const indexResponse = await get(`${root}/model.safetensors.index.json`);
    if (indexResponse.ok) {
      const index = await bounded(() => readJsonLimited(indexResponse, 'model.safetensors.index.json', MAX_INDEX_BYTES));
      const shardNames = [...new Set(Object.values(index?.weight_map || {}))];
      if (shardNames.length && shardNames.every((name) => typeof name === 'string' && siblingSizes.has(name))) {
        const sum = shardNames.reduce((acc, name) => acc + siblingSizes.get(name), 0);
        if (positiveSafeInteger(sum)) totalSize = sum;
      }
    } else if (indexResponse.status === 404) {
      if (positiveSafeInteger(siblingSizes.get('model.safetensors'))) {
        totalSize = siblingSizes.get('model.safetensors');
      }
      if (!totalSize) {
        const head = await get(`${root}/model.safetensors`, { method: 'HEAD' });
        if (head.ok) {
          const sz = Number(head.headers.get('x-linked-size') || head.headers.get('content-length'));
          if (positiveSafeInteger(sz)) totalSize = sz;
        }
      }
    } else {
      checkedResponse(indexResponse, 'model.safetensors.index.json');
    }
  }

  const rawParameters = metadata?.safetensors?.parameters;
  const safetensorsParameters = rawParameters
    && typeof rawParameters === 'object'
    && !Array.isArray(rawParameters)
    && Object.keys(rawParameters).length > 0
    ? rawParameters
    : null;
  const safetensorsTotal = metadata?.safetensors?.total ?? null;
  if (!safetensorsParameters && !totalSize) {
    throw Object.assign(new Error('Hugging Face model size is unavailable; refusing to guess'), { noSize: true });
  }
  return { totalSize, parameterEvidence: safetensorsParameters ? { revision, safetensorsParameters, safetensorsTotal } : null };
}

const inCatalog = (id) => resolveLocalModel(id).status === 'resolved';
const coded = (code, message) => Object.assign(new Error(message), { code });
const noOrigin = (id) => coded('no_base_model', `${id} does not lead to one original model (base_model), so its layer structure is unknown`);

// 원본을 적지 않은(또는 원본이 잠긴) 맥용 저장소 — 자기 config가 구조다. 가중치는 파일 크기로 세므로 파라미터 수는 모양 확인에만 쓴다.
function ownStructure({ metadata, revision }, config, builds) {
  const { bits, group_size: group } = config.quantization || {};
  const [file] = Object.values(builds.files);
  if (!file || !(bits > 0) || !(group > 0)) return null;
  const counts = metadata.safetensors?.parameters || {};
  const sum = Object.values(counts).reduce((a, n) => a + n, 0);
  // HF는 4·8비트의 U32 묶음을 값 개수로 풀어 적지만 1비트는 묶음 수 그대로 적는다 — 4바이트씩으로 파일 크기와 맞아떨어지면 여기서 푼다
  const words = counts.U32 || 0;
  const packed = words > 0 && Math.abs(words * 4 + (sum - words) * 2 - file.bytes) < file.bytes * 0.02;
  const params = !sum ? Math.round((file.bytes * 8) / (bits + 32 / group)) // 그룹마다 스케일·바이어스 16비트씩
    : packed ? Math.round((words * 32) / bits) + sum - words : sum;
  const { quantization, quantization_config: _, ...plain } = config;
  return { id: metadata.id, revision, config: plain, totalSize: params * 2, parameterEvidence: { revision, safetensorsParameters: { BF16: params }, safetensorsTotal: params } };
}

const finetuneOf = (metadata) => {
  const ids = [...new Set((metadata.tags || []).map((t) => /^base_model:finetune:(.+)$/.exec(t)?.[1]).filter(Boolean))];
  return ids.length === 1 && parseHfId(ids[0]) === ids[0] ? ids[0] : null; // 둘을 섞은 판은 어느 쪽 구조인지 모른다
};

// 양자화 저장소의 구조가 어디서 오는가 → { baseId, base }. 목록에 있는 모델이면 base는 null, 아니면 읽어 온 원본.
// 원본이 또 다른 양자화 저장소거나 크기를 읽을 수 없는 개조판이면 그 원본까지 따라간다. 서로를 가리키거나 끝이 없으면 구조를 모르는 것이다.
async function structureOf(hf, id, seen) {
  if (inCatalog(id)) return { baseId: id, base: null };
  if (seen.has(id.toLowerCase()) || seen.size > MAX_ORIGIN_HOPS) throw noOrigin(id);
  seen.add(id.toLowerCase());
  const repo = await readMetadata(hf, id);
  let builds = hfBuilds(repo.metadata, null);
  const config = builds ? null : await readConfig(hf, repo.root);
  builds ||= hfBuilds(repo.metadata, config);
  if (builds) return structureBehind(hf, repo, config, builds, seen);
  try {
    return { baseId: id, base: { id, revision: repo.revision, config, ...await readCheckpoint(hf, repo) } };
  } catch (error) {
    const next = error.noSize ? finetuneOf(repo.metadata) : null;
    if (!next) throw error;
    const text = config.text_config || config;
    return { ...await structureOf(hf, next, seen), shape: { layers: text.num_hidden_layers, hidden: text.hidden_size } }; // 층을 덜어 낸 판이면 여기서 걸린다
  }
}
async function structureBehind(hf, repo, config, builds, seen) {
  const { id } = repo.metadata;
  const own = builds.kind === 'mlx' ? ownStructure(repo, config, builds) : null;
  // 태그 없이 올린 공식 'X-GGUF'는 같은 조직의 'X'가 원본이다(파라미터 수와 파일 크기로 다시 확인한다)
  const sibling = !builds.baseId && !builds.tagged && builds.kind === 'gguf' ? id.replace(/[-_.]gguf$/i, '') : id;
  const next = builds.baseId || (sibling !== id ? sibling : null);
  if (!next) {
    if (own) return { baseId: id, base: own };
    throw noOrigin(id);
  }
  try {
    return await structureOf(hf, next, seen);
  } catch (error) {
    if (own) return { baseId: id, base: own };
    if (!builds.baseId || error.code) throw error.code ? error : noOrigin(id);
    throw coded('base_model_unread', `the original model ${next} could not be read (${error.message})`);
  }
}

// 저장소 하나를 읽는다. 결과를 engine.js modelFromHfRepo에 그대로 넘기면 모델이 된다.
//  · 원본 가중치 저장소 → config + 크기 증거
//  · 양자화 저장소(GGUF · MLX · FP8 …) → builds(단계별 파일 크기). 원본이 목록에 없으면 원본 저장소도 읽어 base에 담는다.
export async function fetchHfModel(input, { fetchImpl = globalThis.fetch, timeoutMs = DEFAULT_TIMEOUT_MS } = {}) {
  const ref = parseHfRef(input);
  if (!ref) throw new Error('expected a Hugging Face ID like org/model or a huggingface.co model URL');
  const { id, file } = ref;
  let { tier } = ref;
  const hf = session(fetchImpl, timeoutMs);
  const repo = await readMetadata(hf, id);
  let builds = hfBuilds(repo.metadata, null, { gguf: Boolean(tier || file), file });
  const config = builds ? null : await readConfig(hf, repo.root);
  builds ||= hfBuilds(repo.metadata, config);
  if (!builds) return { id, tier, revision: repo.revision, config, ...await readCheckpoint(hf, repo) };
  if (file) {
    tier = Object.keys(builds.files).find((t) => builds.files[t].names.includes(file));
    if (!tier) throw coded('not_main_file', `${file.split('/').pop()} is not the model itself (it is an image encoder, a draft model or another helper file)`);
  }
  const { baseId, base, shape } = await structureBehind(hf, repo, config, builds, new Set([id.toLowerCase()]));
  return { id, tier, revision: repo.revision, builds: { ...builds, baseId, ...(shape && { shape }) }, base };
}

// 카드 밖에 놓이는 표(per_layer_token_embd)의 바이트를 파일 머리글에서 읽는다. 표의 정밀도는 배포자마다 달라(4.5~8.5비트) 추정하지 않는다.
// 자리(2026-12-31 실측): 나뉜 파일은 뒤 조각의 맨 앞(unsloth · ggml-org), 한 파일은 토크나이저 바로 뒤 — Qwen4 10,948,133 · Gemma 4 15,784,239번째 바이트.
// 그 구간에 없으면 앞 24 MiB를 한 번 더 본다. 못 읽으면 null.
const TABLE_WINDOW = 512 * 1024;
const TABLE_WIDE = 24 * 1024 * 1024;
export async function fetchTableBytes(model, tier, { revision, fetchImpl = globalThis.fetch, timeoutMs = 30_000 } = {}) {
  if (model.builds.files[tier].tableBytes) return model.builds.files[tier].tableBytes; // 표를 따로 올린 저장소는 목록에서 이미 안다
  const name = 'per_layer_token_embd.weight';
  const [first, ...rest] = model.builds.files[tier].names;
  const hf = session(fetchImpl, timeoutMs);
  const read = async (file, from, length) => {
    try {
      const response = await hf.get(`https://huggingface.co/${urlPath(model.sourceId)}/resolve/${revision}/${urlPath(file)}`, { headers: { Range: `bytes=${from}-${from + length - 1}` } });
      if (response.status !== 206) { await response.body?.cancel?.(); return null; } // 구간 요청을 무시하면 수십 GB가 온다
      return ggufTensorBytes(await hf.bounded(() => readBytesLimited(response, file, length)), name);
    } catch {
      return null;
    }
  };
  const near = model.pleKind === 'ngram' ? 10_900_000 : 15_740_000;
  const hits = await Promise.all([...rest.map((file) => read(file, 0, TABLE_WINDOW)), read(first, near, TABLE_WINDOW)]);
  return hits.find(Boolean) ?? read(first, 0, TABLE_WIDE);
}
