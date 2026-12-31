function attentionBasis(model) {
  const basis = {
    totalLayers: model.layerCount,
    // Parsed sliding configs carry exact counts; linear layers in the same stack hold no KV.
    kvLayers: model.slidingAttnLayers != null
      ? (model.globalAttnLayers ?? 0) + model.slidingAttnLayers
      : model.fullAttnLayers ?? model.layerCount,
    kvHeads: model.kvHeads,
    kvHeadDim: model.kvHeadDim,
    ...(model.layerLoops ? { layerLoops: model.layerLoops } : {}), // totalLayers = 가중치 층 × 바퀴 수
    ...(model.indexerKeyDim ? { indexKeyElementsPerLayerToken: model.indexerKeyDim } : {}),
    ...(model.recurrentStateBytes ? { extraRecurrentStateBytes: model.recurrentStateBytes } : {}),
  };

  if (model.linearAttn) {
    return {
      kind: 'hybrid-linear',
      ...basis,
      ...(model.slidingWindow ? { slidingWindow: model.slidingWindow, slidingLayers: model.slidingAttnLayers, globalLayers: model.globalAttnLayers } : {}),
      linearAttention: {
        layers: model.linearAttn.layers,
        numKHeads: model.linearAttn.numKHeads,
        numVHeads: model.linearAttn.numVHeads,
        headKDim: model.linearAttn.headKDim,
        headVDim: model.linearAttn.headVDim,
        convKernel: model.linearAttn.convKernel,
      },
    };
  }

  if (model.compressedKv) {
    const ck = model.compressedKv;
    return {
      kind: 'compressed-sparse',
      ...basis,
      kvLayers: ck.kvLayers, // 자기 압축 캐시를 가진 층(나머지는 창만, 또는 앞 층 캐시를 재사용)
      compressedKv: {
        windowSize: ck.windowSize,
        windowLayers: ck.windowLayers,
        caches: ck.caches.map((c) => ({ ...c })),
        cachedElementsPerToken: ck.caches.reduce((s, c) => s + (c.layers * c.dim) / c.ratio, 0),
        tokenStateBytesPerToken: ck.tokenStateBytes,
        fixedStateBytes: ck.stateBytes,
      },
    };
  }

  if (model.mlaKvLoraRank) {
    return {
      kind: 'mla',
      ...basis,
      mlaKvLoraRank: model.mlaKvLoraRank,
      mlaRopeDim: model.mlaRopeDim,
    };
  }

  if (model.slidingWindow) {
    return {
      kind: 'sliding-window',
      ...basis,
      slidingWindow: model.slidingWindow,
      ...(model.slidingPattern ? { slidingPattern: model.slidingPattern } : {}),
      ...(model.globalKvHeads ? { globalKvHeads: model.globalKvHeads } : {}),
      ...(model.globalHeadDim ? { globalHeadDim: model.globalHeadDim } : {}),
    };
  }

  return { kind: 'gqa', ...basis };
}

// 통합 메모리(GB10) reserve의 구성 — 판정이 쓰는 값과 그 근거를 그대로 보여 준다.
function unifiedBasis(device) {
  const u = device.gpu.unifiedMemory;
  const units = device.clusterUnits || 1; // GB10 클러스터: 대당 값 × 대수(각 대가 자기 DGX OS·런타임을 돌린다)
  const perUnitGiB = device.gpu.perCardVramGB ?? device.memoryGB;
  return {
    units,
    osVisibleGiB: u.osVisibleGB,
    notVisibleGiB: (perUnitGiB - u.osVisibleGB) * units,
    osIdleGiB: u.osIdleGB * units,
    runtimeFixedGiB: u.runtimeFixedGB * units,
    reserveGiB: device.reserveGB,
    sources: { osVisible: [...u.sources.osVisibleGB], osIdle: [...u.sources.osIdleGB] },
    estimates: { ...u.estimates },
  };
}

function hardwareBasis(device, detection) {
  if (device.type === 'gpu') {
    return {
      type: 'gpu',
      name: device.gpu.name,
      memoryGB: device.memoryGB,
      environment: device.env,
      gpuCount: device.gpuCount,
      detected: Boolean(detection),
      evidence: {
        status: device.gpu.status ?? (detection ? 'DETECTED' : 'UNVERIFIED'),
        verifiedAt: device.gpu.verifiedAt ?? null,
        sources: device.gpu.sources?.vramGB ?? [],
      },
      ...(device.unifiedMemory ? { unifiedMemory: unifiedBasis(device) } : {}),
    };
  }

  return {
    type: 'apple',
    name: detection?.chip || device.chip ? `${detection?.chip ?? device.chip} Mac` : 'Apple Silicon Mac',
    memoryGB: device.memoryGB,
    environment: 'apple-unified',
    detected: Boolean(detection),
    evidence: {
      status: detection ? 'DETECTED' : 'USER_PROVIDED',
      verifiedAt: null,
      sources: detection?.source ? [detection.source] : [],
    },
  };
}

export function buildExplanation({
  model,
  device,
  simulation,
  quantLabel,
  kvBits,
  ctx,
  modelSource,
  detection,
}) {
  return {
    schemaVersion: 1,
    verdict: simulation.verdict,
    model: {
      name: model.name,
      source: modelSource ?? { type: 'catalog' },
      totalParamsB: model.totalParams,
      activeParamsB: model.activeParams ?? model.totalParams,
      layers: model.layerCount,
      maxContext: model.maxContext,
      tags: [...(model.tags ?? [])],
    },
    hardware: hardwareBasis(device, detection),
    configuration: {
      quant: quantLabel,
      weightBpw: simulation.weightBpw,
      kvBits,
      contextTokens: ctx,
    },
    attention: attentionBasis(model),
    memoryGiB: {
      weights: simulation.param,
      kvCache: simulation.kv,
      linearState: simulation.linearState,
      runtimeDynamic: simulation.rtDyn,
      ...(simulation.promptTableGB > 0 ? { promptScoreTable: simulation.promptTableGB } : {}), // runtimeDynamic 가운데 MLX가 긴 프롬프트를 읽을 때만 잡는 몫
      reserve: simulation.reserve,
      total: simulation.used,
      available: simulation.memoryGB,
      free: simulation.free,
    },
    assumptions: [
      'Model architecture inputs come from the catalog or the pinned Hugging Face revision shown above.',
      'The configured quantization applies to model weights; KV-cache precision is reported separately.',
      'A fit verdict estimates memory capacity for one inference workload at the requested context.',
    ],
    limitations: [
      'This is a memory-capacity estimate, not a speed prediction.',
      'Runtime overhead and reserve are estimates; real usage varies by runtime, OS, drivers, and workload.',
    ],
    ...(simulation.structuralAssumptions
      ? { structuralAssumptions: simulation.structuralAssumptions }
      : {}),
  };
}
