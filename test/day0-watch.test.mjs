import { test } from 'node:test';
import { strict as assert } from 'node:assert';
import { createHash } from 'node:crypto';
import { mkdtemp, readFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { parseHfConfig } from '../engine.js';
import {
  applyIssuePlan,
  attachArtifactRef,
  buildEvidenceManifest,
  buildIssueBotBlock,
  canonicalCandidateId,
  classifyCapability,
  detectCapabilityBlockers,
  discoverCandidates,
  fetchAllGitHubIssues,
  fetchJsonWithRetry,
  loadSourcePolicy,
  mergeIssueBotBlock,
  pinEvidence,
  planIssueMutations,
  runDay0Watch,
  sha256CanonicalManifest,
  isAlreadyInCatalog,
  renderRunSummary,
  demandTier,
  candidateSort,
  catalogModelNamesFrom,
} from '../.github/scripts/day0-core.mjs';

const FIXTURES = new URL('./fixtures/day0/', import.meta.url);
const REVISION = 'de4b8e4d43b917e7706784d8bb445c9af86a3540';
const CONFIG_SHA = '889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b';
const INDEX_SHA = '99e815241ef03325536b0aaa4441deea45174c17fae31e10f0bb456410c590de';
const TRUSTED_ISSUE_AUTHORS = ['click6067-ship-it', 'github-actions[bot]'];

async function fixture(name, encoding = 'utf8') {
  return readFile(new URL(name, FIXTURES), encoding);
}

function jsonResponse(value, { status = 200, headers = {} } = {}) {
  return new Response(JSON.stringify(value), {
    status,
    headers: { 'content-type': 'application/json', ...headers },
  });
}

async function sourcePolicy() {
  return loadSourcePolicy(await readFile(new URL('../.github/day0-sources.json', import.meta.url), 'utf8'));
}

function planMutations(records, issues, options = {}) {
  return planIssueMutations(records, issues, { ...options, trustedIssueAuthors: TRUSTED_ISSUE_AUTHORS });
}

test('source policy는 explicit unique trusted issue author allowlist를 요구한다', async () => {
  const raw = JSON.parse(await readFile(new URL('../.github/day0-sources.json', import.meta.url), 'utf8'));
  assert.throws(() => loadSourcePolicy({ ...raw, trustedIssueAuthors: undefined }), /trustedIssueAuthors/);
  assert.throws(
    () => loadSourcePolicy({ ...raw, trustedIssueAuthors: ['github-actions[bot]', 'GITHUB-ACTIONS[BOT]'] }),
    /duplicate trusted issue author/,
  );
});

test('공식 namespace release와 global trend를 합치고 pipeline을 로컬 exact filter한다', async () => {
  const feeds = JSON.parse(await fixture('hf-qwen-models.json'));
  const policy = await sourcePolicy();
  assert.deepEqual(policy.trustedIssueAuthors, TRUSTED_ISSUE_AUTHORS);
  const fetchImpl = async (url) => {
    const parsed = new URL(url);
    if (parsed.searchParams.get('author') === 'Qwen') return jsonResponse(feeds.release);
    if (parsed.searchParams.has('author')) return jsonResponse([]);
    return jsonResponse(feeds.trending);
  };

  const result = await discoverCandidates({ policy, fetchImpl, now: new Date('2026-09-03T00:00:00Z') });
  assert.deepEqual(result.candidates.map((candidate) => candidate.id), [
    'Qwen/Qwen3.8-Flash-Next',
    'Qwen/Qwen-Unclassified',
    'Qwen/Qwen3.8-Flash-Next-FP8',
  ]);
  assert.deepEqual(result.candidates[0].discoverySources, [
    'hf_official_namespace_release',
    'hf_official_namespace_trending',
  ]);
  assert.equal(result.candidates[2].checkpointKind, 'quantized_variant');
  assert.ok(!result.candidates.some(({ id }) => id.startsWith('AtomicChat/')));
  assert.ok(!result.candidates.some(({ pipelineTag }) => pipelineTag === 'text-to-speech'));
  assert.ok(!result.candidates.some(({ id }) => /(?:BF16|F16)$/.test(id)));
  assert.deepEqual(
    result.droppedCandidates
      .filter(({ reason }) => reason === 'FULL_PRECISION_VARIANT_EXCLUDED')
      .map(({ candidateId }) => candidateId)
      .sort(),
    ['Qwen/Qwen3.8-Flash-Next-BF16', 'Qwen/Qwen3.8-Flash-Next-F16', 'Qwen/Qwen-Trend-BF16'].sort(),
  );
});

test('candidate identity는 정확히 namespace/repo 두 segment만 허용한다', () => {
  assert.equal(canonicalCandidateId({ id: 'Qwen/Qwen3.8-Flash-Next' }), 'Qwen/Qwen3.8-Flash-Next');
  for (const id of ['Qwen', 'Qwen/a/b', 'Qwen/<script>', 'Qwen//model', '/model']) {
    assert.throws(() => canonicalCandidateId({ id }), /candidate id/i);
  }
});

test('fetchJsonWithRetry는 non-JSON을 재시도하고 JSON array를 반환한다', async () => {
  let calls = 0;
  const fetchImpl = async () => {
    calls += 1;
    return calls === 1
      ? new Response('<html>wait</html>', { headers: { 'content-type': 'text/html' } })
      : jsonResponse([{ id: 'Qwen/ok' }]);
  };
  const value = await fetchJsonWithRetry('https://example.test/feed', {
    fetchImpl,
    attempts: 2,
    timeoutMs: 100,
    retryDelayMs: 0,
  });
  assert.equal(calls, 2);
  assert.equal(value[0].id, 'Qwen/ok');
});

test('discovery fetch는 timeout과 content-length/stream byte cap을 강제한다', async () => {
  await assert.rejects(
    fetchJsonWithRetry('https://example.test/timeout', {
      attempts: 1,
      timeoutMs: 5,
      fetchImpl: async () => new Promise(() => {}),
    }),
    /failed after 1 attempts/,
  );
  await assert.rejects(
    fetchJsonWithRetry('https://example.test/declared-too-large', {
      attempts: 1,
      maxBytes: 16,
      fetchImpl: async () => new Response('[]', {
        headers: { 'content-type': 'application/json', 'content-length': '17' },
      }),
    }),
    /byte limit/i,
  );
  await assert.rejects(
    fetchJsonWithRetry('https://example.test/stream-too-large', {
      attempts: 1,
      maxBytes: 16,
      fetchImpl: async () => new Response(JSON.stringify({ value: 'x'.repeat(32) }), {
        headers: { 'content-type': 'application/json' },
      }),
    }),
    /byte limit/i,
  );
});

test('Qwen evidence는 revision URL, raw bytes, SHA-256, total_size를 고정한다', async () => {
  const [model, config, index, license] = await Promise.all([
    fixture('qwen3.8-flash-next.model.json').then(JSON.parse),
    fixture('qwen3.8-flash-next.config.json', null),
    fixture('qwen3.8-flash-next.index.json', null),
    fixture('qwen3.8-flash-next.LICENSE', null),
  ]);
  const fetchImpl = async (url) => {
    const name = new URL(url).pathname.split('/').at(-1);
    const bytes = name === 'config.json' ? config : name === 'model.safetensors.index.json' ? index : license;
    return new Response(bytes, {
      headers: {
        'content-type': 'text/plain; charset=utf-8',
        'x-repo-commit': REVISION,
        etag: name === 'config.json' ? 'W/"491017e9980e44ef01afa2c4782f5c7e169b9b26"' : 'W/"sealed"',
      },
    });
  };
  const evidence = await pinEvidence({
    id: model.id,
    namespace: 'Qwen',
    identityEvidenceUrl: 'https://github.com/QwenLM',
    revision: model.sha,
    pipelineTag: model.pipeline_tag,
    createdAt: model.createdAt,
    discoverySources: ['hf_official_namespace_release'],
    modelInfo: model,
  }, { fetchImpl });

  assert.equal(evidence.lifecycleState, 'EVIDENCE_PINNED');
  assert.equal(evidence.config.bytes, 4745);
  assert.equal(evidence.config.sha256, CONFIG_SHA);
  assert.equal(evidence.weightsIndex.bytes, 170726);
  assert.equal(evidence.weightsIndex.sha256, INDEX_SHA);
  assert.equal(evidence.weightsIndex.totalSizeBytes, 359999963128);
  assert.equal(evidence.license.id, 'qwen-community-1.0');
  assert.equal(evidence.license.bytes, 3235);
  for (const slot of [evidence.config, evidence.weightsIndex, evidence.license]) {
    assert.match(slot.url, new RegExp(`/resolve/${REVISION}/`));
    assert.ok(!slot.url.includes('/main/'));
  }
});

test('evidence fetch는 content-length byte cap을 body read 전에 차단한다', async () => {
  let bodyReads = 0;
  const candidate = {
    id: 'Qwen/oversized', namespace: 'Qwen', identityEvidenceUrl: 'https://github.com/QwenLM',
    revision: REVISION, pipelineTag: 'text-generation', discoverySources: ['hf_official_namespace_release'],
    modelInfo: {
      id: 'Qwen/oversized', sha: REVISION, cardData: { license: 'mit' },
      siblings: [
        { rfilename: 'config.json' },
        { rfilename: 'model.safetensors.index.json' },
        { rfilename: 'LICENSE' },
      ],
    },
  };
  const oversized = {
    ok: true,
    status: 200,
    headers: new Headers({
      'content-length': String(2 * 1024 * 1024),
      'x-repo-commit': REVISION,
      etag: '"oversized"',
    }),
    arrayBuffer: async () => { bodyReads += 1; return new ArrayBuffer(0); },
  };
  const evidence = await pinEvidence(candidate, {
    fetchImpl: async (url) => {
      if (url.endsWith('/config.json')) return oversized;
      if (url.endsWith('/model.safetensors.index.json')) {
        return new Response(JSON.stringify({ metadata: { total_size: 1_000_000 } }), {
          headers: { 'x-repo-commit': REVISION, etag: '"index"' },
        });
      }
      return new Response('MIT', { headers: { 'x-repo-commit': REVISION, etag: '"license"' } });
    },
  });
  assert.equal(evidence.lifecycleState, 'INSUFFICIENT_EVIDENCE');
  assert.ok(evidence.failureCodes.includes('CONFIG_PAYLOAD_TOO_LARGE'));
  assert.equal(bodyReads, 0);
});

test('evidence fetch timeout은 non-cooperative fetch도 bounded SOURCE_UNAVAILABLE로 남긴다', async () => {
  const evidence = await pinEvidence({
    id: 'Qwen/timeout', namespace: 'Qwen', identityEvidenceUrl: 'https://github.com/QwenLM',
    revision: REVISION, pipelineTag: 'text-generation', discoverySources: ['hf_official_namespace_release'],
    modelInfo: {
      id: 'Qwen/timeout', sha: REVISION, cardData: { license: 'mit' },
      siblings: ['config.json', 'model.safetensors.index.json', 'LICENSE'].map((rfilename) => ({ rfilename })),
    },
  }, { fetchImpl: async () => new Promise(() => {}), timeoutMs: 5 });
  assert.equal(evidence.lifecycleState, 'SOURCE_UNAVAILABLE');
  assert.ok(evidence.failureCodes.includes('CONFIG_TIMEOUT'));
});

test('identity/evidence failure는 typed numeric-null manifest로 남고 parser를 호출하지 않는다', async () => {
  const invalid = await pinEvidence({
    id: 'Qwen/Qwen3.8-Flash-Next', namespace: 'Qwen', revision: 'main',
    pipelineTag: 'image-text-to-text', discoverySources: [], modelInfo: {},
  }, { fetchImpl: () => assert.fail('invalid identity must not fetch') });
  assert.equal(invalid.lifecycleState, 'UNVERIFIED_IDENTITY');

  const changed = await pinEvidence({
    id: 'Qwen/Qwen3.8-Flash-Next', namespace: 'Qwen', revision: REVISION,
    identityEvidenceUrl: 'https://github.com/QwenLM',
    pipelineTag: 'image-text-to-text', discoverySources: [],
    modelInfo: {
      cardData: { license: 'other' },
      siblings: [
        { rfilename: 'config.json' },
        { rfilename: 'model.safetensors.index.json' },
        { rfilename: 'LICENSE' },
      ],
    },
  }, {
    fetchImpl: async () => new Response('{}', {
      headers: { 'content-type': 'application/json', 'x-repo-commit': 'f'.repeat(40), etag: '"x"' },
    }),
  });
  assert.equal(changed.lifecycleState, 'EVIDENCE_CHANGED');
  const manifest = buildEvidenceManifest(changed, null, 'capability-v1');
  assert.equal(manifest.capability, null);
  assert.deepEqual(manifest.failureCodes, ['REVISION_HEADER_MISMATCH']);
  assert.ok(!('verdict' in manifest));
  assert.ok(!('usedGB' in manifest));
});

test('Qwen official config는 five blocker와 numeric-null unsupported로 분류한다', async () => {
  const rawConfig = JSON.parse(await fixture('qwen3.8-flash-next.config.json'));
  const blockers = detectCapabilityBlockers(rawConfig);
  assert.deepEqual(blockers, {
    state: 'UNSUPPORTED_ARCHITECTURE',
    unsupportedComponents: [
      'QSA_INDEXER',
      'NGRAM_RESIDENCY',
      'MTP_RESIDENCY',
      'HC_ACTIVATION',
      'MULTIMODAL_WORKLOAD',
    ],
    numericResult: null,
  });
  assert.equal(createHash('sha256').update(await fixture('qwen3.8-flash-next.config.json', null)).digest('hex'), CONFIG_SHA);
  const capability = classifyCapability({
    lifecycleState: 'EVIDENCE_PINNED', pipelineTag: 'image-text-to-text', rawConfig,
    weightsIndex: { totalSizeBytes: 359999963128 }, id: 'Qwen/Qwen3.8-Flash-Next',
  });
  assert.deepEqual(capability, blockers);
  // 2.26.0에 자기 행이 생겨, 공식 config 그대로는 그 행으로 답한다. 값이 하나라도 다르면 종래처럼 모르는 구조로 거부한다
  assert.equal(parseHfConfig('Qwen/Qwen3.8-Flash-Next', rawConfig, 359999963128).quantAdjustRow, 'Qwen3.8-Flash-Next');
  assert.throws(
    () => parseHfConfig('Qwen/Qwen3.8-Flash-Next', { ...rawConfig, text_config: { ...rawConfig.text_config, indexer_budget: 4096 } }, 359999963128),
    /구조를 알 수 없는|linear\/recurrent/,
  );
  for (const key of ['verdict', 'usedGB', 'maxContext']) assert.ok(!(key in capability));
});

test('inactive blocker fields는 supported 가능하고 ambiguous presence만 CAPABILITY_UNKNOWN이다', () => {
  const base = {
    model_type: 'llama', num_hidden_layers: 2, num_attention_heads: 2,
    num_key_value_heads: 2, hidden_size: 128, head_dim: 64,
    intermediate_size: 256, vocab_size: 1024, torch_dtype: 'bfloat16',
  };
  const inactiveConfigs = [
    { ...base, mtp: false },
    { ...base, mtp_num_hidden_layers: 0 },
    { ...base, hc_count: 0 },
  ];
  const ambiguousConfigs = [
    { ...base, indexer_budget: null },
    { text_config: base, vision_config: {} },
  ];
  for (const rawConfig of inactiveConfigs) {
    const capability = classifyCapability({
      lifecycleState: 'EVIDENCE_PINNED', id: 'Qwen/inactive', pipelineTag: 'text-generation',
      rawConfig, weightsIndex: { totalSizeBytes: 1_000_000 },
    });
    assert.notEqual(capability.state, 'UNSUPPORTED_ARCHITECTURE', JSON.stringify(rawConfig));
    assert.equal(capability.numericResult, null);
  }
  for (const rawConfig of ambiguousConfigs) {
    const capability = classifyCapability({
      lifecycleState: 'EVIDENCE_PINNED', id: 'Qwen/inactive', pipelineTag: 'text-generation',
      rawConfig, weightsIndex: { totalSizeBytes: 1_000_000 },
    });
    assert.equal(capability.state, 'CAPABILITY_UNKNOWN', JSON.stringify(rawConfig));
    assert.equal(capability.numericResult, null);
  }
});

test('parser 성공은 supported이되 AWAITING_GOLDEN_VECTOR에서 멈춘다', () => {
  const capability = classifyCapability({
    lifecycleState: 'EVIDENCE_PINNED',
    id: 'meta-llama/Llama-test',
    pipelineTag: 'text-generation',
    rawConfig: {
      model_type: 'llama', num_hidden_layers: 32, num_attention_heads: 32,
      num_key_value_heads: 8, hidden_size: 4096, head_dim: 128,
      intermediate_size: 14336, vocab_size: 128256, torch_dtype: 'bfloat16',
    },
    weightsIndex: { totalSizeBytes: 16e9 },
  });
  assert.equal(capability.state, 'SUPPORTED_BY_CURRENT_ENGINE');
  assert.equal(capability.lifecycleState, 'AWAITING_GOLDEN_VECTOR');
  assert.equal(capability.numericResult, null);
  assert.ok(!('verdict' in capability));
});

test('pipeline null과 generic parser rejection은 CAPABILITY_UNKNOWN이지 unsupported가 아니다', () => {
  const unknownWorkload = classifyCapability({ lifecycleState: 'EVIDENCE_PINNED', pipelineTag: null });
  assert.equal(unknownWorkload.state, 'CAPABILITY_UNKNOWN');
  const parserRejected = classifyCapability({
    lifecycleState: 'EVIDENCE_PINNED', id: 'Qwen/unknown', pipelineTag: 'text-generation',
    rawConfig: { model_type: 'future_attention' }, weightsIndex: { totalSizeBytes: 100 },
  });
  assert.equal(parserRejected.state, 'CAPABILITY_UNKNOWN');
  assert.equal(parserRejected.numericResult, null);
});

function manifestFor(revision = REVISION, lifecycleState = 'CAPABILITY_UNKNOWN') {
  const evidence = {
    lifecycleState: 'EVIDENCE_PINNED', id: 'Qwen/Qwen3.8-Flash-Next', revision,
    identityEvidenceUrl: 'https://github.com/QwenLM', pipelineTag: 'image-text-to-text',
    createdAt: '2026-08-24T08:24:59.000Z', discoverySources: ['hf_official_namespace_release'],
    config: { url: `https://huggingface.co/x/resolve/${revision}/config.json`, bytes: 1, etag: '"c"', sha256: 'a'.repeat(64) },
    weightsIndex: { url: `https://huggingface.co/x/resolve/${revision}/model.safetensors.index.json`, bytes: 2, etag: '"i"', sha256: 'b'.repeat(64), totalSizeBytes: 3 },
    license: { id: 'other', url: `https://huggingface.co/x/resolve/${revision}/LICENSE`, bytes: 4, etag: '"l"', sha256: 'c'.repeat(64) },
    failureCodes: [],
  };
  return buildEvidenceManifest(evidence, { state: lifecycleState, numericResult: null }, 'capability-v1');
}

test('manifest digest는 결정적이고 create/noop/update는 human text를 보존한다', async () => {
  const issues = JSON.parse(await fixture('github-issues.json'));
  const manifest = manifestFor();
  const digest = sha256CanonicalManifest(manifest);
  assert.equal(digest, sha256CanonicalManifest(structuredClone(manifest)));
  const block = buildIssueBotBlock(manifest, { url: 'https://artifact.test/1', digest: 'd'.repeat(64) });
  const merged = mergeIssueBotBlock(issues[0].body, block);
  assert.ok(merged.startsWith('Human triage notes. Keep this exact.'));
  assert.ok(merged.endsWith('Human footer.'));

  const create = planMutations([{ manifest }], []);
  assert.equal(create.mutationCount, 1);
  assert.equal(create.operations[0].action, 'create');

  const sameIssue = [{ ...issues[0], body: `human\n\n${buildIssueBotBlock(manifest, null)}\n\nfooter` }];
  const noop = planMutations([{ manifest }], sameIssue);
  assert.equal(noop.mutationCount, 0);
  assert.equal(noop.operations[0].action, 'noop');

  const nextManifest = manifestFor('e'.repeat(40));
  const update = planMutations([{ manifest: nextManifest }], sameIssue);
  assert.equal(update.operations[0].action, 'update');
  assert.ok(update.operations[0].body.startsWith('human'));
  assert.ok(update.operations[0].body.endsWith('footer'));
  assert.equal(update.operations[0].state, undefined);
});

test('noop은 label + 단일 정상 managed block 내부의 exact model/digest만 신뢰한다', () => {
  const manifest = manifestFor();
  const validBlock = buildIssueBotBlock(manifest, null);
  const digest = sha256CanonicalManifest(manifest);
  const baseIssue = {
    number: 80,
    title: 'day0: Qwen/Qwen3.8-Flash-Next',
    user: { login: 'github-actions[bot]' },
    labels: [{ name: 'day0-candidate' }],
  };
  const forgedUnlabelled = {
    ...baseIssue,
    labels: [{ name: 'human-label' }],
    body: `human prefix\n\n${validBlock.replace('pending explicit apply workflow upload', 'https://evil.example/artifact')}\n\nhuman footer`,
  };
  const digestOutsideMalformedBlock = {
    ...baseIssue,
    body: `<!-- fitllm-day0:digest=${digest} -->\n<!-- fitllm-day0:begin -->\n<!-- fitllm-day0:model=Qwen/Qwen3.8-Flash-Next -->\nmissing in-block digest\n<!-- fitllm-day0:end -->`,
  };
  const multipleBlocks = { ...baseIssue, body: `${validBlock}\n\n${validBlock}` };

  for (const issue of [forgedUnlabelled, digestOutsideMalformedBlock, multipleBlocks]) {
    const plan = planMutations([{ manifest }], [issue]);
    assert.equal(plan.operations[0].action, 'update');
  }
  const repaired = planMutations([{ manifest }], [multipleBlocks]).operations[0].body;
  const secondPlan = planMutations([{ manifest }], [{ ...baseIssue, body: repaired }]);
  assert.equal(secondPlan.operations[0].action, 'noop');
});

test('untrusted author의 완벽히 위조된 labelled block은 noop/update/duplicate blocker가 아니다', async () => {
  const manifest = manifestFor();
  const forgedIssue = {
    number: 82,
    title: 'day0: Qwen/Qwen3.8-Flash-Next',
    user: { login: 'public-attacker' },
    labels: [{ name: 'day0-candidate' }],
    body: buildIssueBotBlock(manifest, null).replace(
      '- Run artifact: pending explicit apply workflow upload',
      `- Run artifact: <https://evil.example/forged-artifact>\n- Artifact digest: \`${'e'.repeat(64)}\``,
    ),
  };
  let plan = planMutations([{ manifest }], [forgedIssue]);
  assert.equal(plan.operations[0].action, 'create');
  assert.equal(plan.operations[0].issueNumber, undefined);

  plan = attachArtifactRef(plan, {
    url: 'https://github.com/example/repo/actions/runs/1/artifacts/4', digest: 'd'.repeat(64),
  });
  const calls = [];
  const ghClient = {
    requestWithHeaders: async () => ({ data: [forgedIssue], headers: new Headers() }),
    request: async (requestPath, init = {}) => {
      calls.push([requestPath, init.method || 'GET']);
      if (requestPath === '/labels/day0-candidate') return { name: 'day0-candidate' };
      if (requestPath === '/issues' && init.method === 'POST') return { number: 83 };
      assert.fail(`untrusted issue must never be touched: ${init.method || 'GET'} ${requestPath}`);
    },
  };
  const applied = await applyIssuePlan(plan, ghClient, async (modelId) => ({ id: modelId, sha: REVISION }));
  assert.equal(applied.results[0].status, 'CREATED');
  assert.deepEqual(calls, [
    ['/labels/day0-candidate', 'GET'],
    ['/issues', 'POST'],
  ]);
});

test('unlabelled update apply는 현재 human labels/text/state를 보존하며 managed label을 복원한다', async () => {
  const manifest = manifestFor('e'.repeat(40));
  const currentIssue = {
    number: 81,
    title: 'day0: Qwen/Qwen3.8-Flash-Next',
    user: { login: 'click6067-ship-it' },
    state: 'closed',
    labels: [{ name: 'human-label' }],
    body: 'human prefix\n\nold body\n\nhuman footer',
  };
  const plan = attachArtifactRef(planMutations([{ manifest }], [currentIssue]), {
    url: 'https://github.com/example/repo/actions/runs/1/artifacts/3', digest: 'c'.repeat(64),
  });
  let patchBody;
  const ghClient = {
    request: async (requestPath, init = {}) => {
      if (requestPath === '/issues/81' && !init.method) return currentIssue;
      if (requestPath === '/labels/day0-candidate') return { name: 'day0-candidate' };
      if (requestPath === '/issues/81' && init.method === 'PATCH') { patchBody = init.body; return currentIssue; }
      assert.fail(`unexpected GitHub call: ${init.method || 'GET'} ${requestPath}`);
    },
  };
  const applied = await applyIssuePlan(plan, ghClient, async (modelId) => ({ id: modelId, sha: 'e'.repeat(40) }));
  assert.equal(applied.results[0].status, 'UPDATED');
  assert.deepEqual(patchBody.labels, ['human-label', 'day0-candidate']);
  assert.ok(patchBody.body.startsWith('human prefix'));
  assert.ok(patchBody.body.includes('human footer'));
  assert.ok(!('state' in patchBody));
});

test('mutation은 최대 3개이며 dropped candidate가 결정적으로 기록된다', () => {
  const records = ['A', 'B', 'C', 'D'].map((name, index) => ({
    manifest: {
      ...manifestFor(String(index + 1).repeat(40)),
      candidateId: `Qwen/${name}@${String(index + 1).repeat(40)}`,
      idempotencyKey: `Qwen/${name}@${String(index + 1).repeat(40)}#capability-v1`,
      officialModelUrl: `https://huggingface.co/Qwen/${name}`,
    },
  }));
  const plan = planMutations(records, [], { maxMutations: 3 });
  assert.equal(plan.mutationCount, 3);
  assert.deepEqual(plan.dropped, [{ candidateId: `Qwen/D@${'4'.repeat(40)}`, reason: 'MUTATION_LIMIT' }]);
});

test('invalid revision은 blocked이고 같은 plan의 valid create를 막지 않는다', async () => {
  const invalidManifest = buildEvidenceManifest({
    lifecycleState: 'UNVERIFIED_IDENTITY', id: 'Qwen/invalid', revision: null,
    identityEvidenceUrl: 'https://github.com/QwenLM', pipelineTag: 'text-generation',
    discoverySources: ['hf_official_namespace_release'], failureCodes: ['IDENTITY_OR_REVISION_INVALID'],
  }, null, 'capability-v1');
  const validManifest = manifestFor();
  let plan = planMutations([{ manifest: invalidManifest }, { manifest: validManifest }], []);
  assert.deepEqual(plan.operations.map(({ action }) => action), ['blocked', 'create']);
  assert.equal(plan.mutationCount, 1);

  plan = attachArtifactRef(plan, {
    url: 'https://github.com/example/repo/actions/runs/1/artifacts/2', digest: 'b'.repeat(64),
  });
  const mutations = [];
  const ghClient = {
    requestWithHeaders: async () => ({ data: [], headers: new Headers() }),
    request: async (requestPath, init = {}) => {
      if (init.method === 'POST') mutations.push(requestPath);
      return requestPath === '/issues' ? { number: 92 } : { name: 'day0-candidate' };
    },
  };
  const applied = await applyIssuePlan(plan, ghClient, async (modelId) => ({ id: modelId, sha: REVISION }));
  assert.deepEqual(applied.results.map(({ status }) => status), ['BLOCKED', 'CREATED']);
  assert.deepEqual(mutations, ['/issues']);
});

test('apply-time body/revision conflict는 PATCH 없이 중단된다', async () => {
  const manifest = manifestFor('e'.repeat(40));
  const existing = {
    number: 77, title: 'day0: Qwen/Qwen3.8-Flash-Next', body: 'old human body',
    user: { login: 'github-actions[bot]' },
  };
  const plan = planMutations([{ manifest }], [existing]);
  const calls = [];
  const ghClient = {
    request: async (path, init = {}) => {
      calls.push([path, init.method || 'GET']);
      if ((init.method || 'GET') === 'GET') return { ...existing, body: 'human edited after planning' };
      assert.fail('conflict must not mutate');
    },
  };
  const result = await applyIssuePlan(plan, ghClient, async () => assert.fail('body conflict comes first'));
  assert.equal(result.results[0].status, 'BODY_CHANGED');
  assert.equal(calls.filter(([, method]) => method === 'PATCH').length, 0);
});

test('apply update는 planning 뒤 author가 untrusted로 보이면 PATCH하지 않는다', async () => {
  const manifest = manifestFor('e'.repeat(40));
  const existing = {
    number: 84, title: 'day0: Qwen/Qwen3.8-Flash-Next', body: 'trusted planning body',
    user: { login: 'github-actions[bot]' },
  };
  const plan = planMutations([{ manifest }], [existing]);
  const ghClient = {
    request: async (requestPath, init = {}) => {
      if (requestPath === '/issues/84' && !init.method) {
        return { ...existing, user: { login: 'public-attacker' } };
      }
      assert.fail(`untrusted issue must not be mutated: ${init.method || 'GET'} ${requestPath}`);
    },
  };
  const result = await applyIssuePlan(plan, ghClient, async () => assert.fail('author gate comes before HF recheck'));
  assert.equal(result.results[0].status, 'UNTRUSTED_AUTHOR');
});

test('apply-time stale HF revision은 POST/PATCH를 막는다', async () => {
  const manifest = manifestFor();
  const plan = planMutations([{ manifest }], []);
  const mutations = [];
  const ghClient = {
    requestWithHeaders: async () => ({ data: [], headers: new Headers() }),
    request: async (requestPath, init = {}) => mutations.push([requestPath, init.method]),
  };
  const result = await applyIssuePlan(plan, ghClient, async () => ({ sha: 'f'.repeat(40) }));
  assert.equal(result.results[0].status, 'STALE_REVISION');
  assert.equal(mutations.length, 0);
});

test('existing issue scan은 label 제거된 exact marker/title도 찾도록 label filter를 쓰지 않는다', async () => {
  const paths = [];
  const issues = await fetchAllGitHubIssues({
    requestWithHeaders: async (requestPath) => {
      paths.push(requestPath);
      if (paths.length > 1) return { data: [], headers: new Headers() };
      return {
        data: [{ number: 44, title: 'day0: Qwen/unlabelled', body: 'human', labels: [] }],
        headers: new Headers({
          link: '<https://api.github.com/repositories/123/issues?state=all&per_page=100&page=2&after=cursor>; rel="next"',
        }),
      };
    },
  });
  assert.equal(issues.length, 1);
  assert.ok(paths.every((requestPath) => !requestPath.includes('labels=')));
  assert.match(paths[1], /^\/issues\?/);
});

test('create apply는 trusted managed issue를 다시 조회해 concurrent duplicate를 만들지 않는다', async () => {
  const manifest = manifestFor();
  const plan = planMutations([{ manifest }], []);
  const ghClient = {
    requestWithHeaders: async () => ({
      data: [{
        number: 90,
        title: 'day0: Qwen/Qwen3.8-Flash-Next',
        user: { login: 'github-actions[bot]' },
        body: buildIssueBotBlock(manifest, null),
        labels: [{ name: 'day0-candidate' }],
      }],
      headers: new Headers(),
    }),
    request: async () => assert.fail('duplicate recheck must stop all mutation calls'),
  };
  const applied = await applyIssuePlan(plan, ghClient, async () => assert.fail('duplicate check runs before HF recheck'));
  assert.equal(applied.results[0].status, 'ALREADY_EXISTS');
  assert.equal(applied.mutationCount, 0);
});

test('explicit apply create는 pinned revision 재검사 뒤 issue endpoint만 쓴다', async () => {
  const manifest = manifestFor();
  const plan = attachArtifactRef(planMutations([{ manifest }], []), {
    url: 'https://github.com/example/repo/actions/runs/1/artifacts/2',
    digest: 'a'.repeat(64),
  });
  const calls = [];
  const ghClient = {
    requestWithHeaders: async () => ({ data: [], headers: new Headers() }),
    request: async (requestPath, init = {}) => {
      calls.push([requestPath, init.method || 'GET', init.body]);
      if (requestPath === '/issues') return { number: 91 };
      return { name: 'day0-candidate' };
    },
  };
  const result = await applyIssuePlan(plan, ghClient, async (modelId) => ({ id: modelId, sha: REVISION }));
  assert.equal(result.mutationCount, 1);
  assert.deepEqual(calls.map(([requestPath, method]) => [requestPath, method]), [
    ['/labels/day0-candidate', 'GET'],
    ['/issues', 'POST'],
  ]);
  assert.deepEqual(Object.keys(calls[1][2]).sort(), ['body', 'labels', 'title']);
});

test('runDay0Watch dry-run은 GET 외 GitHub 호출 없이 temp evidence만 쓴다', async () => {
  const feeds = JSON.parse(await fixture('hf-qwen-models.json'));
  const [config, index, license] = await Promise.all([
    fixture('qwen3.8-flash-next.config.json', null),
    fixture('qwen3.8-flash-next.index.json', null),
    fixture('qwen3.8-flash-next.LICENSE', null),
  ]);
  const fetchImpl = async (url) => {
    const parsed = new URL(url);
    if (parsed.pathname === '/api/models') {
      if (parsed.searchParams.get('author') === 'Qwen') return jsonResponse(feeds.release);
      if (parsed.searchParams.has('author')) return jsonResponse([]);
      return jsonResponse(feeds.trending);
    }
    const name = parsed.pathname.split('/').at(-1);
    const bytes = name === 'config.json' ? config : name === 'model.safetensors.index.json' ? index : license;
    return new Response(bytes, { headers: { 'x-repo-commit': REVISION, etag: '"fixture"' } });
  };
  const githubCalls = [];
  const ghClient = {
    requestWithHeaders: async (requestPath) => {
      githubCalls.push(['GET', requestPath]);
      return { data: [], headers: new Headers() };
    },
    request: async () => assert.fail('dry-run must not call a GitHub mutation method'),
  };
  const outputDir = await mkdtemp(path.join(tmpdir(), 'fitllm-day0-test-'));
  const result = await runDay0Watch({
    policy: await sourcePolicy(), fetchImpl, ghClient, now: new Date('2026-09-03T00:00:00Z'),
  }, { outputDir, sourceRoot: new URL('..', import.meta.url).pathname, mode: 'dry-run' });
  assert.equal(result.summary.mode, 'dry-run');
  const flashNext = result.records.find(({ manifest }) => manifest.candidateId.startsWith('Qwen/Qwen3.8-Flash-Next@'));
  assert.equal(flashNext.manifest.lifecycleState, 'UNSUPPORTED_ARCHITECTURE');
  // 수요 순(2026-10-18): 좋아요 4,709 인 base 가 먼저, 좋아요 101 인 미상 파이프라인이 다음.
  // 예전 순서는 좋아요 20 인 FP8 변종을 맨 앞에 두었다 — 그 변종은 이제 base 가 같은 런에 있어 빠진다.
  assert.deepEqual(result.records.map(({ manifest }) => manifest.pipelineTag), ['image-text-to-text', null]);
  assert.ok(result.issuePlan.dropped.some(({ candidateId, reason }) => candidateId === 'Qwen/Qwen3.8-Flash-Next-FP8'
    && reason === 'VARIANT_OF_DISCOVERED_BASE'));
  assert.deepEqual(githubCalls.map(([method]) => method), ['GET']);
  assert.equal(JSON.parse(await readFile(path.join(outputDir, 'summary.json'), 'utf8')).mode, 'dry-run');
});

test('13개 중 선두 12개가 trusted noop이어도 13번째 신규 후보를 12회 cap 안에서 우선 평가한다', async () => {
  const policy = await sourcePolicy();
  policy.officialNamespaces = policy.officialNamespaces.slice(0, 1);
  const baseConfig = {
    model_type: 'llama', num_hidden_layers: 2, num_attention_heads: 2,
    num_key_value_heads: 2, hidden_size: 128, head_dim: 64,
    intermediate_size: 256, vocab_size: 1024, torch_dtype: 'bfloat16',
  };
  const bytesByName = {
    'config.json': Buffer.from(JSON.stringify(baseConfig)),
    'model.safetensors.index.json': Buffer.from(JSON.stringify({ metadata: { total_size: 1_000_000 } })),
    LICENSE: Buffer.from('MIT'),
  };
  const models = 'ABCDEFGHIJKLM'.split('').map((name, index) => ({
    id: `Qwen/${name}`,
    sha: (index + 1).toString(16).repeat(40),
    pipeline_tag: 'text-generation',
    createdAt: new Date(Date.UTC(2026, 8, 20 - index)).toISOString(),
    tags: ['license:mit'],
    siblings: Object.keys(bytesByName).map((rfilename) => ({ rfilename })),
  }));
  const fetchImpl = async (url) => {
    const parsed = new URL(url);
    if (parsed.pathname === '/api/models') return jsonResponse(parsed.searchParams.has('author') ? models : []);
    const [, revision, filename] = parsed.pathname.match(/\/resolve\/([0-9a-f]{40})\/(.+)$/);
    return new Response(bytesByName[filename], { headers: { 'x-repo-commit': revision, etag: `"${filename}"` } });
  };
  const discovery = await discoverCandidates({ policy, fetchImpl, now: new Date('2026-09-21T12:00:00Z') });
  const existingIssues = [];
  for (const candidate of discovery.candidates.slice(0, 12)) {
    const evidence = await pinEvidence(candidate, { fetchImpl });
    const manifest = buildEvidenceManifest(evidence, classifyCapability(evidence), 'capability-v1');
    existingIssues.push({
      number: existingIssues.length + 1,
      title: `day0: ${candidate.id}`,
      body: buildIssueBotBlock(manifest, null),
      user: { login: 'github-actions[bot]' },
      labels: [{ name: 'day0-candidate' }],
    });
  }
  const outputDir = await mkdtemp(path.join(tmpdir(), 'fitllm-day0-starvation-'));
  const result = await runDay0Watch({
    policy, fetchImpl, existingIssues, now: new Date('2026-09-21T12:00:00Z'),
  }, { outputDir, sourceRoot: new URL('..', import.meta.url).pathname, mode: 'dry-run' });
  assert.equal(result.summary.evaluated, 12);
  assert.ok(result.issuePlan.operations.some(({ action, modelId }) => action === 'create' && modelId === 'Qwen/M'));
  assert.equal(result.issuePlan.mutationCount, 1);
  assert.ok(result.issuePlan.dropped.some(({ candidateId, reason }) => candidateId.startsWith('Qwen/L@') && reason === 'EVALUATION_LIMIT'));
});

test('선두 12개 revision이 invalid여도 13번째 valid 후보를 evidence cap 전에 우선 평가한다', async () => {
  const policy = await sourcePolicy();
  policy.officialNamespaces = policy.officialNamespaces.slice(0, 1);
  const bytesByName = {
    'config.json': Buffer.from(JSON.stringify({
      model_type: 'llama', num_hidden_layers: 2, num_attention_heads: 2,
      num_key_value_heads: 2, hidden_size: 128, head_dim: 64,
      intermediate_size: 256, vocab_size: 1024, torch_dtype: 'bfloat16',
    })),
    'model.safetensors.index.json': Buffer.from(JSON.stringify({ metadata: { total_size: 1_000_000 } })),
    LICENSE: Buffer.from('MIT'),
  };
  const models = 'ABCDEFGHIJKLM'.split('').map((name, index) => ({
    id: `Qwen/${name}`,
    sha: index < 12 ? `invalid-${index}` : 'd'.repeat(40),
    pipeline_tag: 'text-generation',
    createdAt: new Date(Date.UTC(2026, 8, 20 - index)).toISOString(),
    tags: ['license:mit'],
    siblings: Object.keys(bytesByName).map((rfilename) => ({ rfilename })),
  }));
  const fetchImpl = async (url) => {
    const parsed = new URL(url);
    if (parsed.pathname === '/api/models') return jsonResponse(parsed.searchParams.has('author') ? models : []);
    const [, revision, filename] = parsed.pathname.match(/\/resolve\/([0-9a-f]{40})\/(.+)$/);
    return new Response(bytesByName[filename], { headers: { 'x-repo-commit': revision, etag: `"${filename}"` } });
  };
  const outputDir = await mkdtemp(path.join(tmpdir(), 'fitllm-day0-invalid-starvation-'));
  const result = await runDay0Watch({
    policy, fetchImpl, existingIssues: [], now: new Date('2026-09-21T12:00:00Z'),
  }, { outputDir, sourceRoot: new URL('..', import.meta.url).pathname, mode: 'dry-run' });
  assert.equal(result.summary.evaluated, 12);
  assert.ok(result.issuePlan.operations.some(({ action, modelId }) => action === 'create' && modelId === 'Qwen/M'));
  assert.equal(result.issuePlan.mutationCount, 1);
  assert.ok(result.issuePlan.dropped.some(({ candidateId, reason }) => candidateId.startsWith('Qwen/L@') && reason === 'EVALUATION_LIMIT'));
});

async function mixedPipelineFixture() {
  const policy = await sourcePolicy();
  policy.officialNamespaces = policy.officialNamespaces.slice(0, 1);
  const bytesByName = {
    'config.json': Buffer.from(JSON.stringify({
      model_type: 'llama', num_hidden_layers: 2, num_attention_heads: 2,
      num_key_value_heads: 2, hidden_size: 128, head_dim: 64,
      intermediate_size: 256, vocab_size: 1024, torch_dtype: 'bfloat16',
    })),
    'model.safetensors.index.json': Buffer.from(JSON.stringify({ metadata: { total_size: 1_000_000 } })),
    LICENSE: Buffer.from('MIT'),
  };
  // Newest first: one unknown-pipeline and three image-text-to-text checkpoints are newer than
  // every text-generation checkpoint, so createdAt order alone would starve the text tier.
  const models = [
    ['Unknown-P', null, 21],
    ['Img-A', 'image-text-to-text', 20],
    ['Img-B', 'image-text-to-text', 19],
    ['Img-C', 'image-text-to-text', 18],
    ['Text-U', 'text-generation', 17],
    ['Text-N1', 'text-generation', 16],
    ['Text-N2', 'text-generation', 15],
  ].map(([name, pipelineTag, day], index) => ({
    id: `Qwen/${name}`,
    sha: (index + 1).toString(16).repeat(40),
    ...(pipelineTag === null ? {} : { pipeline_tag: pipelineTag }),
    createdAt: new Date(Date.UTC(2026, 8, day)).toISOString(),
    tags: ['license:mit'],
    siblings: Object.keys(bytesByName).map((rfilename) => ({ rfilename })),
  }));
  const fetchImpl = async (url) => {
    const parsed = new URL(url);
    if (parsed.pathname === '/api/models') return jsonResponse(parsed.searchParams.has('author') ? models : []);
    const [, revision, filename] = parsed.pathname.match(/\/resolve\/([0-9a-f]{40})\/(.+)$/);
    return new Response(bytesByName[filename], { headers: { 'x-repo-commit': revision, etag: `"${filename}"` } });
  };
  const now = new Date('2026-09-22T12:00:00Z');
  const discovery = await discoverCandidates({ policy, fetchImpl, now });
  const trustedIssueFor = async (modelId, verifierSchemaVersion) => {
    const candidate = discovery.candidates.find(({ id }) => id === modelId);
    const evidence = await pinEvidence(candidate, { fetchImpl });
    const manifest = buildEvidenceManifest(evidence, classifyCapability(evidence), verifierSchemaVersion);
    return {
      number: 100 + discovery.candidates.indexOf(candidate),
      title: `day0: ${modelId}`,
      body: buildIssueBotBlock(manifest, null),
      user: { login: 'github-actions[bot]' },
      labels: [{ name: 'day0-candidate' }],
    };
  };
  const run = async (existingIssues, prefix) => runDay0Watch({ policy, fetchImpl, existingIssues, now }, {
    outputDir: await mkdtemp(path.join(tmpdir(), prefix)),
    sourceRoot: new URL('..', import.meta.url).pathname,
    mode: 'dry-run',
  });
  return { discovery, trustedIssueFor, run };
}

const mutationOps = (plan) => plan.operations
  .filter(({ action }) => action === 'create' || action === 'update')
  .map(({ action, modelId }) => [action, modelId]);

// 화제·수요가 같은 후보들(전부 0)일 때만 아래 두 테스트의 순서가 성립한다 — 그때 파이프라인이
// text → 미상 → 비전 순으로 정하고, 이미 이슈가 있는 모델(갱신)은 어느 파이프라인이든 새 모델 뒤다.
test('수요가 같으면 새 모델이 갱신보다, text가 미상·비전보다 먼저 상한을 쓴다', async () => {
  const { discovery, trustedIssueFor, run } = await mixedPipelineFixture();
  assert.equal(discovery.candidates.length, 7);
  // 최신순이었다면 미상·비전 넷이 맨 앞이었다(픽스처가 그렇게 짜여 있다).
  assert.deepEqual(discovery.candidates.map(({ pipelineTag }) => pipelineTag), [
    'text-generation', 'text-generation', 'text-generation', null,
    'image-text-to-text', 'image-text-to-text', 'image-text-to-text',
  ]);
  // Text-U already has a trusted managed issue with a stale digest, so it is an update: it queues
  // behind every issue-less candidate even though it is the newest text checkpoint.
  const result = await run([await trustedIssueFor('Qwen/Text-U', 'capability-v0')], 'fitllm-day0-mixed-cap-');
  assert.equal(result.summary.sourceFailures, 0);
  assert.equal(result.issuePlan.mutationCount, 3);
  assert.deepEqual(mutationOps(result.issuePlan), [
    ['create', 'Qwen/Text-N1'],
    ['create', 'Qwen/Text-N2'],
    ['create', 'Qwen/Unknown-P'],
  ]);
  for (const modelId of ['Qwen/Text-U', 'Qwen/Img-A', 'Qwen/Img-B', 'Qwen/Img-C']) {
    assert.ok(
      result.issuePlan.dropped.some(({ candidateId, reason }) => candidateId.startsWith(`${modelId}@`) && reason === 'MUTATION_LIMIT'),
      `${modelId} must stay queued behind the mutation cap, not be excluded`,
    );
  }
});

test('text 후보가 전부 이미 이슈면 평가 예산도 쓰지 않고 미상 다음 비전이 상한을 쓴다', async () => {
  const { trustedIssueFor, run } = await mixedPipelineFixture();
  const existingIssues = await Promise.all(
    ['Qwen/Text-U', 'Qwen/Text-N1', 'Qwen/Text-N2'].map((modelId) => trustedIssueFor(modelId, 'capability-v1')),
  );
  const result = await run(existingIssues, 'fitllm-day0-mixed-freed-');
  // Already-filed (noop) models queue behind every new one, so they are not even re-evaluated here ...
  assert.ok(!result.issuePlan.operations.some(({ action }) => action === 'noop'));
  // ... and the slots go to unknown-pipeline before image-text-to-text, in discovery order.
  assert.equal(result.issuePlan.mutationCount, 3);
  assert.deepEqual(mutationOps(result.issuePlan), [
    ['create', 'Qwen/Unknown-P'],
    ['create', 'Qwen/Img-A'],
    ['create', 'Qwen/Img-B'],
  ]);
  assert.ok(result.issuePlan.dropped.some(({ candidateId, reason }) => candidateId.startsWith('Qwen/Img-C@') && reason === 'MUTATION_LIMIT'));
});

// ── 2026-09-14: 발견 파이프라인의 두 갭 ────────────────────────────────────────
// 실측 계기: 2026-09-13 스케줄 dry-run 이 deepseek-ai/DeepSeek-V4.1-Flash(HF 트렌딩 1위)를
// MUTATION_LIMIT 으로 떨어뜨렸다 — 상한 3건을 이미 카탈로그에 있는 zai-org/GLM-5.3 와
// meta-llama/Llama-3.1-8B-Instruct 가 먹었기 때문이다. 같은 런에서 openbmb/MiniCPM5-2B 는
// NAMESPACE_NOT_ALLOWLISTED 로 떨어졌는데, 우리는 이미 MiniCPM5-1B 를 카탈로그에 갖고 있다.
test('namespaceAllowlistCoversCatalogVendors: 카탈로그에 행이 있는 벤더는 허용목록에 있다', async () => {
  const { LOCAL_MODELS } = await import('../engine.js');
  const policy = loadSourcePolicy(await readFile(new URL('../.github/day0-sources.json', import.meta.url), 'utf8'));
  const allowed = new Set(policy.officialNamespaces.map((entry) => entry.namespace));
  // 카탈로그 그룹 → 그 모델이 실제로 사는 HF 네임스페이스(전부 라이브 확인).
  const vendorByGroup = {
    Aion: 'microsoft', Mellum: 'JetBrains', Flint: 'RecursiveSI', Sarvam: 'sarvamai',
    Qwen4: 'Qwen', Nemotron: 'nvidia', Nanbeige: 'Nanbeige',
    DeepSeek: 'deepseek-ai',
    Muse: 'meta-models',
    Nex: 'nex-agi',
    Granite: 'ibm-granite',
    Spark: 'XHToken',
    'Qwen 3.8': 'Qwen',
    Laguna: 'poolside',
    GLM: 'zai-org',
    'gpt-oss': 'openai',
    'Qwen 3.6': 'Qwen',
    'Qwen3.5': 'Qwen',
    Hunyuan: 'tencent',
    'Gemma 4': 'google',
    Llama: 'meta-llama',
    MiniCPM: 'openbmb',
    Draft: 'Qwen',
    Inkling: 'thinkingmachines',
    NemoChonk: 'mistralai',
  };
  const groups = [...new Set(LOCAL_MODELS.map((m) => m.group))];
  for (const group of groups) {
    const vendor = vendorByGroup[group];
    assert.ok(vendor, `카탈로그 그룹 ${group} 의 벤더 네임스페이스가 이 표에 없다 — 표를 먼저 갱신하라`);
    assert.ok(allowed.has(vendor), `${vendor} (${group}) 가 허용목록에 없다 — 자기 카탈로그 벤더의 신모델을 영영 못 본다`);
  }
});

test('catalogPresentCandidatesDropBeforeMutationLimit: 이미 카탈로그에 있는 모델은 상한을 먹지 않는다', () => {
  // 순수 함수 단위로 고정한다 — 네트워크·GitHub 없이 "무엇을 떨어뜨리는가"만 본다.
  const catalog = ['GLM-5.3', 'Llama-3.1-8B-Instruct', 'MiniCPM5-2B'];
  const keep = (id) => !isAlreadyInCatalog(id, catalog);

  // 정확 일치(문장부호 무시)면 떨어진다 — 상한을 먹기 전에.
  assert.equal(keep('zai-org/GLM-5.3'), false);
  assert.equal(keep('meta-llama/Llama-3.1-8B-Instruct'), false);
  assert.equal(keep('openbmb/MiniCPM5-2B'), false);
  assert.equal(keep('Qwen/GLM_5_3'), false); // 문장부호만 다른 표기

  // 이름이 비슷하다고 떨어뜨리지 않는다(부분일치 금지) — 놓치는 쪽이 훨씬 비싸다.
  for (const id of [
    'deepseek-ai/DeepSeek-V4.1-Flash',
    'openbmb/MiniCPM5-1B-Instruct', // 접미사가 붙으면 다른 체크포인트다
    'zai-org/GLM-5.3-Flash',
    'meta-llama/Llama-3.1-8B',
  ]) assert.equal(keep(id), true, `${id} 는 새 모델인데 떨어졌다`);

  // 카탈로그가 비면 아무것도 안 떨어뜨린다(fail-open) — 필터가 조용히 전부 삼키는 사고 방지.
  assert.equal(isAlreadyInCatalog('zai-org/GLM-5.3', []), false);
});

// ── 2026-09-22: 이미 가진 모델의 양자화 미러가 이슈 상한을 먹는다 ──────────────
// 실측 계기: 9/22 스케줄 dry-run 이 상한 3칸 중 2칸을 openbmb/MiniCPM5-2B-GGUF 와
// openbmb/MiniCPM5-2B-DSpark-GGUF 로 채웠다 — 둘 다 **우리가 이미 카탈로그에 가진**
// MiniCPM5-2B 의 GGUF 재배포본이다. 그 사이 zai-org/GLM-5.3-Flash(카탈로그 벤더의
// 진짜 신모델)는 MUTATION_LIMIT 으로 탈락했다.
//
// 원인: checkpointKind 는 양자화 변종을 **후순위로 정렬**할 뿐 제외하지 않는다(의도된 설계).
// base 후보가 얇은 주에는 그래서 미러가 그대로 올라온다. 여기서 고치는 건 그 설계가 아니라
// **"우리가 이미 가진 모델의 미러"** 라는 더 좁은 경우다.
test('quantVariantOfCatalogModelDrops: 보유 모델의 양자화 미러는 카탈로그 중복으로 떨어진다', () => {
  const catalog = ['MiniCPM5-2B', 'Qwen 3.8 27B', 'GLM-5.3'];

  // 실제로 상한을 먹었던 순수 미러.
  assert.equal(isAlreadyInCatalog('openbmb/MiniCPM5-2B-GGUF', catalog), true);

  // 다른 표기의 변종들도 같은 취급.
  for (const id of [
    'unsloth/Qwen3.8-27B-GGUF',
    'nvidia/Qwen3.8-27B-NVFP4',
    'mlx-community/GLM-5.3-mlx',
    'someone/MiniCPM5-2B-AWQ',
    'someone/MiniCPM5-2B.Q4_K_M.gguf',
  ]) assert.equal(isAlreadyInCatalog(id, catalog), true, `${id} 가 안 떨어졌다`);

  // ⚠️ 접미사를 지웠을 때 카탈로그에 **없는** 모델이면 떨어뜨리면 안 된다 —
  // 신모델의 GGUF가 먼저 뜨는 일은 흔하고, 그건 우리가 봐야 할 신호다.
  for (const id of [
    'zai-org/GLM-5.3-Flash',          // Flash 는 별개 체크포인트다
    'openbmb/MiniCPM5-2B-DSpark-GGUF', // DSpark 는 draft 레이어가 붙은 별개 체크포인트 —
                                       // 양자화 접미사만 떼면 MiniCPM5-2B-DSpark 가 남고 그건 우리에게 없다.
                                       // 정렬(checkpointKind)이 이미 뒤로 보내므로 여기서 지어내 떨어뜨리지 않는다.
    'unsloth/Xing4.0-29B-A4B-GGUF',   // base 가 카탈로그에 없다
    'openbmb/MiniCPM5-1B-GGUF',       // 1B 는 2B 가 아니다
    'someone/MiniCPM5-2B-Instruct',   // 양자화 접미사가 아니다 — 다른 체크포인트
  ]) assert.equal(isAlreadyInCatalog(id, catalog), false, `${id} 를 잘못 떨어뜨렸다`);

  // 카탈로그가 비면 여전히 아무것도 안 떨어뜨린다(fail-open 유지).
  assert.equal(isAlreadyInCatalog('openbmb/MiniCPM5-2B-GGUF', []), false);
});

// 발견 결과가 사람에게 닿는 경로. 스케줄 런은 이슈를 안 만드는 설계라, 이 요약이
// 유일한 노출 지점이다 — 여기가 비면 발견은 매일 일어나고 아무도 모르는 상태로 돌아간다.
test('runSummaryShowsCandidatesAndWhyTheRestDropped: 요약이 후보와 탈락 사유를 드러낸다', () => {
  const md = renderRunSummary({
    mode: 'dry-run',
    discovered: 13,
    evaluated: 3,
    issueMutationsPlanned: 2,
    operations: [
      { action: 'create', modelId: 'zai-org/GLM-5.3-Flash' },
      { action: 'update', modelId: 'tencent/Simple-Attention-Sparsification' },
    ],
    droppedCandidates: [
      { candidateId: 'a/b', reason: 'CATALOG_ALREADY_PRESENT' },
      { candidateId: 'c/d', reason: 'CATALOG_ALREADY_PRESENT' },
      { candidateId: 'e/f', reason: 'MUTATION_LIMIT' },
    ],
    sourceFailures: [],
  });
  assert.match(md, /discovered \*\*13\*\*/);
  assert.match(md, /planned issue mutations \*\*2\*\*/);
  assert.match(md, /GLM-5\.3-Flash/);
  assert.match(md, /CATALOG_ALREADY_PRESENT.*2|2.*CATALOG_ALREADY_PRESENT/s);
  // 읽는 사람이 다음에 뭘 해야 하는지까지 적혀 있어야 노출이 완성된다.
  assert.match(md, /apply-issues/);
});

test('runSummaryIsHonestWhenNothingFound: 후보 0건이면 그렇게 적고 소스 실패를 숨기지 않는다', () => {
  const md = renderRunSummary({
    mode: 'dry-run', discovered: 0, evaluated: 0, issueMutationsPlanned: 0,
    operations: [], droppedCandidates: [], sourceFailures: [{ source: 'hf', message: 'timeout' }],
  });
  assert.match(md, /No candidates cleared the gates/);
  assert.match(md, /1 discovery source\(s\) failed/);
  assert.doesNotMatch(md, /apply-issues/); // 할 일이 없으면 행동 유도도 없다
});

// ── 2026-09-22: 후보 순서에 수요 신호가 없다 ──────────────────────────────────
// 실측 계기: 9/22 런의 상한 3칸이 Simple-Attention-Sparsification(likes 8, dl 0),
// MiniCPM5-2B-DSpark-GGUF(dl 5,920), Qwen-Image-2.1-PE-I2I(dl 5,501)로 찼다.
// 셋 다 트리아지에서 "추가 불가"가 났다. 정렬 기준이 base/variant → 릴리스출처 →
// 최신순이라, "사람이 실제로 물어볼 모델인가"가 순서에 전혀 안 들어간다.
//
// 밴드로 나누는 이유: 원시 숫자로 정렬하면 다운로드가 몇 건 흔들릴 때마다 순서가 바뀌어
// 같은 주에 같은 후보가 올랐다 내렸다 한다. 계단이면 안정적이다.
test('demandTierBandsNotRawCounts: 수요는 밴드로 나뉘고 경계가 고정된다', () => {
  // tier 0 = 확실한 수요, tier 1 = 게이트는 통과, tier 2 = 그 아래
  assert.equal(demandTier({ likes: 2525, downloads: 3547021 }), 0); // GLM-5.3-Flash 급
  assert.equal(demandTier({ likes: 1307, downloads: 150110 }), 0);  // MiniCPM5-2B 급
  assert.equal(demandTier({ likes: 40, downloads: 150000 }), 0);    // 다운로드만 높아도 0
  assert.equal(demandTier({ likes: 1200, downloads: 50 }), 0);      // likes만 높아도 0
  assert.equal(demandTier({ likes: 621, downloads: 30289 }), 1);    // Nex-N2.5-Pro 급
  assert.equal(demandTier({ likes: 24, downloads: 5920 }), 2);      // DSpark-GGUF 급
  assert.equal(demandTier({ likes: 8, downloads: 0 }), 2);          // 논문 레포 급
  assert.equal(demandTier({}), 2);                                  // 값이 없으면 최하위(추측 금지)
});

test('candidateOrderPutsDemandAheadOfRecency: 수요 높은 후보가 최신 저수요보다 먼저 온다', () => {
  const make = (id, likes, downloads, createdAt, kind = 'base') => ({
    id, checkpointKind: kind, discoverySources: ['hf_official_namespace_trending'],
    createdAt, modelInfo: { likes, downloads },
  });
  // 9/22 런의 실제 구도: 저수요 신규가 고수요를 밀어냈다.
  const highDemandOlder = make('zai-org/GLM-5.3-Flash', 2525, 3547021, '2026-08-25T00:00:00Z');
  const lowDemandNewer = make('tencent/Simple-Attention-Sparsification', 8, 0, '2026-09-20T00:00:00Z');
  assert.ok(candidateSort(highDemandOlder, lowDemandNewer) < 0,
    '고수요 후보가 저수요 신규보다 뒤로 갔다 — 상한이 또 낭비된다');

  // base/variant 구분은 수요보다 **앞선다**: 우리는 base 체크포인트를 카탈로그에 넣는다.
  const hugeVariant = make('someone/Whatever-GGUF', 9999, 9999999, '2026-09-21T00:00:00Z', 'quantized_variant');
  const modestBase = make('vendor/Real-Model', 120, 12000, '2026-09-01T00:00:00Z');
  assert.ok(candidateSort(modestBase, hugeVariant) < 0,
    'base 보다 양자화 미러가 앞섰다 — 다운로드 수가 원칙을 이겨선 안 된다');

  // 같은 밴드면 기존 기준(최신순)이 그대로 유지된다.
  const a = make('v/A', 200, 20000, '2026-09-10T00:00:00Z');
  const b = make('v/B', 210, 21000, '2026-09-01T00:00:00Z');
  assert.ok(candidateSort(a, b) < 0, '같은 수요 밴드에서 최신순이 깨졌다');
});

// ── 2026-10-18: 파이프라인 태그가 수요를 이긴다 ────────────────────────────────
// 실측 계기: 10/18 dry-run 이 상한 3칸을 tencent/Hy-Memory-30B-A3B(좋아요 172) ·
// ibm-granite/granite-switch-4.1-8b·30b(좋아요 25·21, 트렌딩 밖)로 채웠다. 그 사이
// deepseek-ai/DeepSeek-V4.1-Flash-1017(10/17 공개, HF 트렌딩 1위 1071점)이 MUTATION_LIMIT
// 으로 떨어졌다. 9/13 에도 V4.1-Flash 가 같은 이유로 떨어졌다(위 2026-09-14 블록).
//
// 원인: 평가 큐의 첫 키가 pipeline_tag(text-generation 먼저)였다(9/6 도입 — "image-text-to-text
// 는 지원 못 하는 추적용"이라는 전제). 지금 화제작은 대부분 image-text-to-text 이고 카탈로그도
// 멀티모달(Qwen 3.8 27B, Gemma 4)을 담는다. 수요 밴드(9/22)는 그 키 **아래**에 있어서 이겨 본 적이 없다.
// 또 release 피드와 trending 피드를 합칠 때 release 쪽 modelInfo 가 이겨 trendingScore 가 버려졌다.
//
// 결함류: "중요도가 아닌 키가 상한을 정한다". 9/14(카탈로그 중복)·9/22(수요 없음)·10/18(파이프라인)
// 이 같은 류다. 그래서 개별 사례가 아니라 **순서 계약**을 고정한다: 화제(트렌딩) → 수요 → 그 밖의 것.
const D1018_CONFIG = Buffer.from(JSON.stringify({
  model_type: 'llama', num_hidden_layers: 2, num_attention_heads: 2,
  num_key_value_heads: 2, hidden_size: 128, head_dim: 64,
  intermediate_size: 256, vocab_size: 1024, torch_dtype: 'bfloat16',
}));

function oct18Feeds() {
  // [id, pipeline, likes, downloads, trendingScore|null, createdAt, feeds]
  const rows = [
    ['deepseek-ai/DeepSeek-V4.1-Flash-1017', 'image-text-to-text', 1149, 10233, 1071, '2026-10-17', ['release', 'trending']],
    ['openbmb/MiniCPM-V-4.7-35B-A3B', 'image-text-to-text', 909, 57935, 727, '2026-10-07', ['release', 'trending']],
    ['meta-models/Muse-Spark-Open-816B-A42B', 'image-text-to-text', 521, 1809, 484, '2026-09-15', ['trending']],
    ['meta-models/Muse-Spark-Open-816B-A42B-NVFP4', 'image-text-to-text', 168, 2875, 148, '2026-09-15', ['trending']],
    ['tencent/Hy-Memory-30B-A3B', 'text-generation', 172, 1187, 172, '2026-10-15', ['release', 'trending']],
    ['tencent/Hy-Memory-30B-A3B-FP8', 'text-generation', 6, 32, null, '2026-10-16', ['release']],
    ['ibm-granite/granite-switch-4.1-8b', 'text-generation', 25, 762, null, '2026-10-14', ['release']],
    ['ibm-granite/granite-switch-4.1-30b', 'text-generation', 21, 563, null, '2026-10-14', ['release']],
    // 허용목록 밖 — 보고서 리드 후보(공식 벤더일 수도, 커뮤니티일 수도)
    ['LiquidAI/LFM2.5-24B-A2B', 'text-generation', 454, 13007, 439, '2026-10-12', ['trending']],
    ['LiquidAI/LFM2.5-24B-A2B-GGUF', 'text-generation', 198, 107599, 194, '2026-10-09', ['trending']],
    ['fishaudio/drama-3', 'text-to-speech', 641, 9620, 617, '2026-10-01', ['trending']],
  ];
  const models = rows.map(([id, pipelineTag, likes, downloads, trendingScore, day, feeds], index) => ({
    id, feeds,
    info: {
      id,
      sha: (index + 1).toString(16).padStart(2, '0').repeat(20),
      pipeline_tag: pipelineTag, likes, downloads,
      createdAt: `${day}T00:00:00.000Z`,
      tags: ['license:mit'],
      siblings: ['config.json', 'model.safetensors.index.json', 'LICENSE'].map((rfilename) => ({ rfilename })),
    },
    trendingScore,
  }));
  const fetchImpl = async (url) => {
    const parsed = new URL(url);
    if (parsed.pathname === '/api/models') {
      const author = parsed.searchParams.get('author');
      // 실측과 같게: release 피드(author=…)에는 trendingScore 가 없고 trending 피드에만 있다.
      if (author) return jsonResponse(models.filter((m) => m.feeds.includes('release') && m.id.startsWith(`${author}/`)).map((m) => m.info));
      return jsonResponse(models.filter((m) => m.feeds.includes('trending')).map((m) => ({ ...m.info, trendingScore: m.trendingScore })));
    }
    const [, revision, filename] = parsed.pathname.match(/\/resolve\/([0-9a-f]{40})\/(.+)$/);
    const bytes = filename === 'config.json' ? D1018_CONFIG
      : filename === 'model.safetensors.index.json' ? Buffer.from(JSON.stringify({ metadata: { total_size: 1_000_000 } }))
        : Buffer.from('MIT');
    return new Response(bytes, { headers: { 'x-repo-commit': revision, etag: `"${filename}"` } });
  };
  return { fetchImpl, now: new Date('2026-10-18T09:00:00Z') };
}

test('oct18HotModelsTakeTheCap: 화제작 셋이 3칸을 먹고 저수요 text 후보는 뒤로 간다', async () => {
  const { fetchImpl, now } = oct18Feeds();
  const result = await runDay0Watch({ policy: await sourcePolicy(), fetchImpl, existingIssues: [], now }, {
    outputDir: await mkdtemp(path.join(tmpdir(), 'fitllm-day0-oct18-')),
    sourceRoot: new URL('..', import.meta.url).pathname,
    mode: 'dry-run',
  });
  assert.deepEqual(mutationOps(result.issuePlan), [
    ['create', 'deepseek-ai/DeepSeek-V4.1-Flash-1017'],
    ['create', 'openbmb/MiniCPM-V-4.7-35B-A3B'],
    ['create', 'meta-models/Muse-Spark-Open-816B-A42B'],
  ]);
  const reasonOf = (modelId) => result.issuePlan.dropped.find(({ candidateId }) => candidateId.replace(/@.*/, '') === modelId)?.reason;
  // 떨어지는 게 아니라 다음 런으로 밀린다 — 저수요라도 공식 신모델은 결국 이슈가 된다.
  for (const modelId of ['tencent/Hy-Memory-30B-A3B', 'ibm-granite/granite-switch-4.1-8b', 'ibm-granite/granite-switch-4.1-30b']) {
    assert.equal(reasonOf(modelId), 'MUTATION_LIMIT', modelId);
  }
  // 같은 런에 base 가 있는 양자화 변종은 이슈 거리가 아니다(base 이슈 하나면 된다).
  assert.equal(reasonOf('tencent/Hy-Memory-30B-A3B-FP8'), 'VARIANT_OF_DISCOVERED_BASE');
  assert.equal(reasonOf('meta-models/Muse-Spark-Open-816B-A42B-NVFP4'), 'VARIANT_OF_DISCOVERED_BASE');
});

test('trendingScoreSurvivesFeedMerge: release 피드와 합쳐져도 trending 점수가 남는다', async () => {
  const { fetchImpl, now } = oct18Feeds();
  const discovery = await discoverCandidates({ policy: await sourcePolicy(), fetchImpl, now });
  const ds = discovery.candidates.find(({ id }) => id === 'deepseek-ai/DeepSeek-V4.1-Flash-1017');
  assert.deepEqual(ds.discoverySources, ['hf_official_namespace_release', 'hf_official_namespace_trending']);
  assert.equal(ds.trendingScore, 1071);
  assert.equal(discovery.candidates.find(({ id }) => id === 'ibm-granite/granite-switch-4.1-8b').trendingScore, null);
});

test('importanceOutranksPipelineAndRecency: 파이프라인·최신순은 화제·수요가 같을 때만 순서를 정한다', () => {
  const make = (id, { pipelineTag = 'text-generation', likes = 0, downloads = 0, trendingScore = null, createdAt = '2026-10-01T00:00:00Z', kind = 'base', sources = ['hf_official_namespace_release'] } = {}) => ({
    id, pipelineTag, checkpointKind: kind, discoverySources: sources, createdAt, trendingScore, modelInfo: { likes, downloads },
  });
  const hotVision = make('v/HotVision', { pipelineTag: 'image-text-to-text', likes: 1149, downloads: 10233, trendingScore: 1071 });
  const coldText = make('v/ColdText', { likes: 25, downloads: 762, createdAt: '2026-10-17T00:00:00Z' });
  assert.ok(candidateSort(hotVision, coldText) < 0, '저수요 text 후보가 화제작보다 앞섰다 — 10/18 사고 재발');
  // 트렌딩은 누적 수요보다 앞선다: 오래 쌓인 다운로드보다 지금 관심이 day-0 의 질문이다.
  const trendingNow = make('v/TrendingNow', { pipelineTag: 'image-text-to-text', likes: 521, downloads: 1809, trendingScore: 484 });
  const oldPopular = make('v/OldPopular', { likes: 6314, downloads: 2485835, trendingScore: 175 });
  assert.ok(candidateSort(trendingNow, oldPopular) < 0);
  // 트렌딩 밖이면 기존 수요 밴드가 정한다.
  assert.ok(candidateSort(make('v/Tier1', { likes: 172 }), make('v/Tier2', { likes: 25 })) < 0);
  // base/variant 원칙은 그대로 맨 앞이다.
  assert.ok(candidateSort(coldText, make('v/HotVision-GGUF', { trendingScore: 9999, likes: 9999, kind: 'quantized_variant' })) < 0);
  // 화제·수요가 같을 때만 파이프라인(text → 미상 → 비전)이 정한다.
  assert.ok(candidateSort(make('v/T', {}), make('v/I', { pipelineTag: 'image-text-to-text' })) < 0);
});

test('notAllowlistedLeadsSurfaceInSummary: 허용목록 밖 상위 후보가 보고서에 뜬다', async () => {
  const { fetchImpl, now } = oct18Feeds();
  const result = await runDay0Watch({ policy: await sourcePolicy(), fetchImpl, existingIssues: [], now }, {
    outputDir: await mkdtemp(path.join(tmpdir(), 'fitllm-day0-leads-')),
    sourceRoot: new URL('..', import.meta.url).pathname,
    mode: 'dry-run',
  });
  // base 체크포인트·허용 파이프라인만, 트렌딩 순. GGUF 미러와 TTS 는 리드가 아니다.
  assert.deepEqual(result.summary.notAllowlistedLeads.map(({ modelId }) => modelId), ['LiquidAI/LFM2.5-24B-A2B']);
  assert.deepEqual(result.summary.notAllowlistedLeads[0], {
    modelId: 'LiquidAI/LFM2.5-24B-A2B', trendingScore: 439, likes: 454, downloads: 13007,
  });
  const md = renderRunSummary(result.summary);
  assert.match(md, /LiquidAI\/LFM2\.5-24B-A2B/);
  assert.match(md, /day0-sources\.json/); // 무엇을 하면 되는지까지 적는다
});

test('metaModelsIsAllowlisted: Meta 의 새 공식 네임스페이스가 허용목록에 있다', async () => {
  const policy = await sourcePolicy();
  const entry = policy.officialNamespaces.find(({ namespace }) => namespace === 'meta-models');
  assert.ok(entry, 'meta-models 가 없으면 Muse 계열은 NAMESPACE_NOT_ALLOWLISTED 로 아예 안 보인다');
  // 근거는 Meta 자신의 도메인이어야 한다(HF 조직 페이지는 자기 주장일 뿐이다).
  assert.equal(new URL(entry.identityEvidenceUrl).hostname, 'dev.meta.ai');
});

test('variantStaysWhenBaseCannotBeFiled: base 가 blocked 면 변종은 빠지지 않고 이슈가 된다', async () => {
  const policy = await sourcePolicy();
  policy.officialNamespaces = policy.officialNamespaces.slice(0, 1);
  const models = [
    { id: 'Qwen/New-Model', sha: 'not-a-sha' },          // revision 무효 → blocked
    { id: 'Qwen/New-Model-FP8', sha: 'b'.repeat(40) },   // 유효 → 이 모델의 유일한 이슈 경로
  ].map((m) => ({
    ...m, pipeline_tag: 'text-generation', createdAt: '2026-10-17T00:00:00.000Z', tags: ['license:mit'],
    siblings: ['config.json', 'model.safetensors.index.json', 'LICENSE'].map((rfilename) => ({ rfilename })),
  }));
  const fetchImpl = async (url) => {
    const parsed = new URL(url);
    if (parsed.pathname === '/api/models') return jsonResponse(parsed.searchParams.has('author') ? models : []);
    const [, revision, filename] = parsed.pathname.match(/\/resolve\/([0-9a-f]{40})\/(.+)$/);
    const bytes = filename === 'config.json' ? D1018_CONFIG
      : filename === 'model.safetensors.index.json' ? Buffer.from(JSON.stringify({ metadata: { total_size: 1_000_000 } }))
        : Buffer.from('MIT');
    return new Response(bytes, { headers: { 'x-repo-commit': revision, etag: `"${filename}"` } });
  };
  const result = await runDay0Watch({ policy, fetchImpl, existingIssues: [], now: new Date('2026-10-18T00:00:00Z') }, {
    outputDir: await mkdtemp(path.join(tmpdir(), 'fitllm-day0-blocked-base-')),
    sourceRoot: new URL('..', import.meta.url).pathname,
    mode: 'dry-run',
  });
  assert.deepEqual(mutationOps(result.issuePlan), [['create', 'Qwen/New-Model-FP8']]);
  assert.ok(result.issuePlan.operations.some(({ action, modelId }) => action === 'blocked' && modelId === 'Qwen/New-Model'));
  assert.ok(!result.issuePlan.dropped.some(({ reason }) => reason === 'VARIANT_OF_DISCOVERED_BASE'));
});

// ── 2026-10-18 (2): 카탈로그 별칭을 안 봐서 이미 가진 모델이 칸을 먹었다 ───────────
// 실측 계기: 첫 정기 apply 런(#153)이 meta-models/Muse-Spark-Open-816B-A42B 이슈를 만들었다.
// 그 모델은 같은 날 2.21.0 에 'Muse Spark Open' 으로 들어갔고, HF ID 는 행의 aliases 에 있다.
// 어댑터가 name 만 넘겨서 정확 일치가 실패했다 — 9/14(카탈로그 중복이 상한을 먹음)와 같은 류.
test('catalogAliasesCountAsPresent: 카탈로그 행의 별칭(HF ID 포함)도 중복으로 본다', async () => {
  const { LOCAL_MODELS } = await import('../engine.js');
  const names = catalogModelNamesFrom(LOCAL_MODELS);
  assert.equal(isAlreadyInCatalog('meta-models/Muse-Spark-Open-816B-A42B', names), true);
  assert.equal(isAlreadyInCatalog('meta-models/Muse-Spark-Open-816B-A42B-NVFP4', names), true); // 양자화 미러도
  // 계약: 행에 org/name 형태로 적힌 HF ID 는 전부 그 자체로 카탈로그 중복이다.
  for (const model of LOCAL_MODELS) {
    for (const alias of (model.aliases || []).filter((value) => value.includes('/'))) {
      assert.equal(isAlreadyInCatalog(alias, names), true, `${model.name} 의 별칭 ${alias} 가 중복으로 안 잡힌다`);
    }
  }
  // 정확 일치 원칙은 그대로다 — 별칭이 생겼다고 이웃 체크포인트를 삼키지 않는다.
  assert.equal(isAlreadyInCatalog('meta-models/Muse-Spark-Open-2-816B-A42B', names), false);
  assert.equal(isAlreadyInCatalog('meta-models/Muse-Glimmer-30B', names), false);
});
