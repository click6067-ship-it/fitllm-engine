// ============================================================================
//  FitLLM — Memory Engine
//  검증된 계산 엔진(v1에서 실모델 config.json 대조로 교정한 값/식)을 그대로 이식.
//  데이터·수식은 신뢰의 핵 → 건드리지 않음. v2는 이 위에 직관적 UI만 새로 얹는다.
//  벤치마크: 공개·검증된 GPQA(Diamond) · MMLU-Pro · SWE-Bench(Verified)만 사용.
// ============================================================================

export const MODELS = [
  // 정렬: 최신·화제 순 (GLM → gpt-oss → Qwen 3.6 → Qwen3.5 → Gemma 4 → Llama → Cloud) — 2026-07-09 재정렬·구세대(Qwen3/2.5) 정리.
  // 확장분은 Track A(Claude) ∥ Track B(Codex) 블라인드 이중검증(CONFLICT=0). 구조=공식 HF config.json, 파라미터=safetensors index.
  // ⚠️ ?m= 공유링크는 이 배열 인덱스 기준 — 순서 변경 시 기존 링크가 다른 모델을 가리킴(2026-07-09 사용자 승인 하에 변경).
  // added = 행이 카탈로그에 처음 들어온 날(KST). 계산에 쓰지 않는 메타데이터 — fitllm.run의 '새 모델' 띠가 최근 순으로 뽑는다(2.21.2).
  //   값은 fitllm-v2 src/lib/engine.js · fitllm-engine engine.js git 기록에서 그 이름 행이 처음 생긴 커밋 날짜 중 이른 쪽이다.
  //   2026-05-25 = v2 첫 커밋(v1에서 이식한 행). 새 행은 추가하는 날로 채운다 — 비면 test/catalog-added.test.mjs가 막는다.
  // officialParams = 모델 카드가 공표한 총 파라미터(B, 출처 URL은 그 줄 주석). 표시용 메타데이터 — 메모리 계산은 totalParams(저장 텐서 실측)를 쓴다.
  //   카드가 '백본'만 세거나(DeepSeek-V4.1 Engram 별도) 비전·오디오를 빼면 두 값이 다르다. null = 카드 미공표(2.21.3).

  // --- GLM (zAI, MLA) — 압축 KV(kv_lora_rank 512 + qk_rope 64 = 576 elem/tok/layer, ×1) ---
  { name: 'GLM-4.7-Flash', aliases: ['zai-org/GLM-4.7-Flash'], group: 'GLM', added: '2026-07-09', tags: ['moe', 'mla'],
    // Exact tensor count: HF API at pinned revision; 30B-A3B class corroboration: official model card.
    // https://huggingface.co/api/models/zai-org/GLM-4.7-Flash/revision/7dd20894a642a0aa287e9827cb1a1f7f91386b67
    // https://huggingface.co/zai-org/GLM-4.7-Flash
    totalParams: 31.2, activeParams: 3, layerCount: 47, kvHeads: 20, kvHeadDim: 256, attnHeads: 20, hiddenSize: 2048, vocabSize: 154880,
    numExperts: 64, expertsPerToken: 4, mlaKvLoraRank: 512, mlaRopeDim: 64, experts: { count: 64, used: 4, width: 1536, first: 1, others: 1843129984 }, maxContext: 202752, benchmarks: null,
    ggufFileSource: { parameters: { BF16: 31221485568, F32: 3008 }, config: { num_hidden_layers: 47, hidden_size: 2048, intermediate_size: 10240, moe_intermediate_size: 1536, n_routed_experts: 64, num_attention_heads: 20, num_key_value_heads: 20, vocab_size: 154880, tie_word_embeddings: false } }, // zai-org/GLM-4.7-Flash@7dd2089
    desc: 'MoE · MLA · ~31B / ~3B active · 64 experts(top-4) · 압축 KV(576/tok/layer) · 최대 202K' }, // config.json: zai-org/GLM-4.7-Flash
  { name: 'GLM-5.2', aliases: ['zai-org/GLM-5.2'], group: 'GLM', added: '2026-07-09', tags: ['moe', 'mla'],
    totalParams: 753, activeParams: 40, layerCount: 78, kvHeads: 64, kvHeadDim: 256, attnHeads: 64, hiddenSize: 6144, vocabSize: 154880,
    numExperts: 256, expertsPerToken: 8, mlaKvLoraRank: 512, mlaRopeDim: 64, indexerKeyDim: 128, indexerLayers: 21, promptBuffer: { baseMiB: 216, bytesPerCell: 3072 },
    experts: { count: 256, used: 8, width: 2048, first: 3, others: 18183904512 }, maxContext: 1048576, benchmarks: null,
    ggufFileSource: { parameters: { BF16: 753329921024, F32: 19456 }, config: { num_hidden_layers: 78, hidden_size: 6144, intermediate_size: 12288, moe_intermediate_size: 2048, n_routed_experts: 256, num_attention_heads: 64, num_key_value_heads: 64, head_dim: 192, vocab_size: 154880, tie_word_embeddings: false } }, // zai-org/GLM-5.2@cf457fa
    desc: 'MoE · MLA · 753B / ~40B active · 256 experts(top-8) · 압축 KV · 최대 1M (4bit도 512GB급만 fit)' }, // config.json+index(1.5TB÷2 bf16): zai-org/GLM-5.2

  // --- gpt-oss (OpenAI, MoE + 슬라이딩 128, 절반이 full-attn) — MXFP4 네이티브 ---
  // totalParams는 모델카드 반올림(21B/117B)이 아니라 HF API safetensors.parameters(dtype별 *논리* 파라미터 수)의
  // immutable revision 합계를 parseHfConfig와 같은 0.1B 정밀도로 옮긴 값이다 — 카탈로그 행과 같은 모델의 HF 즉석 파싱이
  // 같은 판정을 내야 한다(#98 잔여: 21↔20.9, 117↔116.8 차이로 no↔tight 경계 케이스가 갈렸다).
  // BF16 = attention·router·embedding, U8 = MXFP4 packed expert(논리 수). 검증: src/lib/gpt-oss-hf-parity.test.js
  //   gpt-oss-20b  @ 6cee5e81ee83917806bbde320786a8fb61efebee — BF16 1,804,459,584 + U8 19,110,297,600 = 20,914,757,184 → 20.9
  //     https://huggingface.co/api/models/openai/gpt-oss-20b/revision/6cee5e81ee83917806bbde320786a8fb61efebee
  //     https://huggingface.co/openai/gpt-oss-20b/resolve/6cee5e81ee83917806bbde320786a8fb61efebee/config.json
  //   gpt-oss-120b @ b5c939de8f754692c1647ca79fbf85e8c1e70f8a — BF16 2,167,371,072 + U8 114,661,785,600 = 116,829,156,672 → 116.8
  //     https://huggingface.co/api/models/openai/gpt-oss-120b/revision/b5c939de8f754692c1647ca79fbf85e8c1e70f8a
  //     https://huggingface.co/openai/gpt-oss-120b/resolve/b5c939de8f754692c1647ca79fbf85e8c1e70f8a/config.json
  // 활성 파라미터 3.6B/5.1B는 OpenAI 모델카드 표기를 유지한다(https://huggingface.co/openai/gpt-oss-20b · https://huggingface.co/openai/gpt-oss-120b).
  // nativeFp4Params = 위 U8(MXFP4 전문가) 논리 수 — 어느 정밀도를 골라도 이 몫은 출시 크기(4.25 bit)로 센다(FP4_STORAGE_BPW 주석).
  //  공개 파일 바이트(HF 파일 목록, 2026-10-23 조회 · 단계 폴더/파일 합) — 출시 원본보다 큰 GGUF 단계는 F16뿐이다(F32 노름·메타데이터):
  //   20b  원본 13,761,316,904 · unsloth/gpt-oss-20b-GGUF@d449b42 Q4_K_M 11,624,759,488 · Q5_K_M 11,717,357,248 · Q6_K 12,041,000,128
  //        · Q8_0 12,109,567,168 · F16 13,792,639,168 · ggml-org/gpt-oss-20b-GGUF@15dcfc7 MXFP4 12,109,566,624
  //        · MLX mlx-community/gpt-oss-20b-MXFP4-Q4@f356f27 11,178,569,159 · -MXFP4-Q8@773a7da 12,076,207,568
  //   120b 원본 65,248,893,184 · unsloth/gpt-oss-120b-GGUF@ff1a82d Q4_K_M 62,768,723,552 · Q5_K_M 62,889,522,272 · Q6_K 63,284,496,960
  //        · Q8_0 63,387,347,520 · F16 65,369,017,728 · ggml-org/gpt-oss-120b-GGUF@7200b74 MXFP4 63,387,346,208
  //        · MLX mlx-community/gpt-oss-120b-MXFP4-Q4@bce781b 62,330,057,589 · -MXFP4-Q8@81e5ac3 63,386,948,506 · -mxfp4-bf16@a0ed0ff 65,248,907,820
  //   https://huggingface.co/api/models/unsloth/gpt-oss-120b-GGUF/revision/ff1a82da6ad466e32284fa3d2b86694db3204789?blobs=true
  //   https://huggingface.co/api/models/ggml-org/gpt-oss-120b-GGUF/revision/7200b74bea78b0a2964ef9f3897eefa401e890ff?blobs=true
  //   https://huggingface.co/api/models/unsloth/gpt-oss-20b-GGUF/revision/d449b42d93e1c2c7bda5312f5c25c8fb91dfa9b4?blobs=true
  //   https://huggingface.co/api/models/ggml-org/gpt-oss-20b-GGUF/revision/15dcfc7e7c608c6161507211ed43c5b590801b4b?blobs=true
  //   https://huggingface.co/api/models/bartowski/openai_gpt-oss-120b-GGUF/revision/8d64014efc314685c68ad448590f905fcb20e534?blobs=true
  //   https://huggingface.co/api/models/bartowski/openai_gpt-oss-20b-GGUF/revision/e39ba3aa000c47c83dacdc9e1ca2c9dd0808c205?blobs=true
  //  ggufFileSource = 공개 GGUF(PUBLIC_GGUF)가 나온 텐서 목록(HF dtype별 정확한 수 + 텐서 형상을 정하는 config 값). HF 즉석 파싱은 이것이 정확히 같을 때만
  //   크기를 물려받는다 — 반올림한 총 파라미터만 보면 어휘를 늘린 파생 모델이 원본 파일 크기를 받는다(Codex 2차 검수).
  //   hidden 2880이 K-quant 블록 256의 배수가 아니라 llama.cpp가 2880폭 텐서를 Q8_0 등으로 대체해, 비전문가 몫은 단계 평균보다 크다
  //   (bartowski Q4_K_M 120b 62,841,713,344 · 20b 11,673,418,816 · Q5_K_M 20b 11,728,415,296; bf16 120b 65,369,016,768 · 20b 13,792,637,760).
  //  Q4_K_M ~ Q6_K 단계는 그 이름의 파일이 아니라 출시 형식 그대로의 파일(…-MXFP4.gguf)로 센다(2.26.0): 가장 많이 받는 파일이고(ggml-org 20b 91만 · 120b 97만 회/월,
  //   LM Studio도 이 파일) 단계 이름이 붙은 파일보다 20b 0.4 · 120b 0.5 GiB 크다 — 2.25.0까지는 그만큼 낮게 답했다(PUBLIC_GGUF).
  //   https://huggingface.co/api/models/ggml-org/gpt-oss-20b-GGUF?blobs=true · https://huggingface.co/api/models/ggml-org/gpt-oss-120b-GGUF?blobs=true (2026-12-31)
  //   F16 GGUF는 1차원 텐서·바이어스를 F32로 담아 원본 safetensors보다 120 MB(120b)·31 MB(20b) 크다 — 실제로 내려받는 파일이라 그대로 쓴다.
  //  2.21.4까지는 전부 선택 단계 평균 bit로 세서 120b Q8_0이 115.6 GiB(실파일 59.0), Q4_K_M이 66.6 GiB(실파일 58.5)였다.
  //  MXFP4 전문가를 K-quant·Q8_0으로 다시 편 빌드는 기준이 아니다(FP4_STORAGE_BPW 주석, 2026-10-23 조회): mradermacher/gpt-oss-20b-GGUF@07fca4b
  //   Q4_K_M 15,805,136,896 · Q8_0 22,261,912,576 · DevQuasar/openai.gpt-oss-120b-GGUF@05ec54f Q4_K_M 87,850,986,112 · Q8_0 124,301,418,400.
  { name: 'gpt-oss-20b', aliases: ['openai/gpt-oss-20b'], group: 'gpt-oss', added: '2026-07-09', tags: ['moe'],
    totalParams: 20.9, activeParams: 3.6, layerCount: 24, kvHeads: 8, kvHeadDim: 64, attnHeads: 64, hiddenSize: 2880,
    numExperts: 32, expertsPerToken: 4, experts: { count: 32, used: 4, width: 2880, others: 1218690624 }, maxContext: 131072, slidingWindow: 128, globalAttnLayers: 12, benchmarks: null,
    nativeFp4Params: 19.1102976, // 19,110,297,600 = 24층 × 32 전문가 × (2880×5760 + 2880×2880)
    fp4ReleaseBytes: 13761316904, // 출시 safetensors 샤드 합(original/ 제외)
    ggufFileSource: { parameters: { BF16: 1804459584, U8: 19110297600 }, config: { num_hidden_layers: 24, hidden_size: 2880, intermediate_size: 2880, num_local_experts: 32, num_attention_heads: 64, num_key_value_heads: 8, head_dim: 64, vocab_size: 201088, tie_word_embeddings: false } },
    desc: 'MoE · 20.9B / 3.6B active · 32 experts(top-4) · 슬라이딩128(full 12/24) · 최대 128K' }, // config.json: openai/gpt-oss-20b @ 6cee5e8
  { name: 'gpt-oss-120b', aliases: ['openai/gpt-oss-120b'], group: 'gpt-oss', added: '2026-07-09', tags: ['moe'],
    totalParams: 116.8, activeParams: 5.1, layerCount: 36, kvHeads: 8, kvHeadDim: 64, attnHeads: 64, hiddenSize: 2880,
    numExperts: 128, expertsPerToken: 4, experts: { count: 128, used: 4, width: 2880, others: 1548424512 }, maxContext: 131072, slidingWindow: 128, globalAttnLayers: 18, benchmarks: null,
    nativeFp4Params: 114.6617856, // 114,661,785,600 = 36층 × 128 전문가 × (2880×5760 + 2880×2880)
    fp4ReleaseBytes: 65248893184, // 출시 safetensors 샤드 합(original/ 제외)
    ggufFileSource: { parameters: { BF16: 2167371072, U8: 114661785600 }, config: { num_hidden_layers: 36, hidden_size: 2880, intermediate_size: 2880, num_local_experts: 128, num_attention_heads: 64, num_key_value_heads: 8, head_dim: 64, vocab_size: 201088, tie_word_embeddings: false } },
    desc: 'MoE · 116.8B / 5.1B active · 128 experts(top-4) · 슬라이딩128(full 18/36) · 최대 128K' }, // config.json: openai/gpt-oss-120b @ b5c939d

  // === Qwen 3.6 27B (dense, 하이브리드 linear+full attn ~3:1) — HF config.json ===
  {
    name: 'Qwen 3.6 27B', aliases: ['Qwen/Qwen3.6-27B'],
    group: 'Qwen 3.6',
    added: '2026-05-25',
    tags: ['dense'],
    totalParams: 27.2,
    activeParams: null,
    layerCount: 64,
    fullAttnLayers: 16, // 64레이어 중 16개만 Gated(full) attention, 48개는 Gated DeltaNet(linear) → KV 캐시는 16레이어만
    // Gated DeltaNet 고정 상태(ctx 무관) — Qwen/Qwen3.6-27B config.json linear_* 필드
    linearAttn: { layers: 48, numKHeads: 16, numVHeads: 48, headKDim: 128, headVDim: 128, convKernel: 4 },
    kvHeads: 4,
    kvHeadDim: 256,
    attnHeads: 24,
    hiddenSize: 5120,
    maxContext: 262144,
    benchmarks: { GPQA: 0.878, 'MMLU-Pro': 0.817, 'SWE-Bench': 0.772 },
    ggufFileSource: { parameters: { BF16: 27781427952 }, config: { num_hidden_layers: 64, hidden_size: 5120, intermediate_size: 17408, num_attention_heads: 24, num_key_value_heads: 4, head_dim: 256, vocab_size: 248320, tie_word_embeddings: false } }, // Qwen/Qwen3.6-27B@6a9e13b
    desc: 'Dense · 64레이어(풀어텐션 16 + linear 48, 1:3) · KV는 16레이어만 · 최대 256K',
  },
  // === Qwen 3.6 35B-A3B (MoE) — HF config.json (qwen3_5_moe) ===
  {
    name: 'Qwen 3.6 35B-A3B', aliases: ['Qwen/Qwen3.6-35B-A3B'],
    group: 'Qwen 3.6',
    added: '2026-05-25',
    tags: ['moe'],
    totalParams: 35.0,
    activeParams: 3.0,
    layerCount: 40,
    fullAttnLayers: 10, // 40레이어 중 10개만 full attention(4개마다 1개), 30개는 linear attention → KV 캐시는 10레이어만
    // Gated DeltaNet 고정 상태 — Qwen/Qwen3.6-35B-A3B config.json linear_* 필드
    linearAttn: { layers: 30, numKHeads: 16, numVHeads: 32, headKDim: 128, headVDim: 128, convKernel: 4 },
    kvHeads: 2,
    kvHeadDim: 256,
    attnHeads: 16,
    hiddenSize: 2048,
    numExperts: 256,
    expertsPerToken: 8,
    experts: { count: 256, used: 8, width: 512, others: 1939796608 }, maxContext: 262144,
    benchmarks: { GPQA: 0.86, 'MMLU-Pro': 0.852, 'SWE-Bench': null },
    ggufFileSource: { parameters: { BF16: 35951822704 }, config: { num_hidden_layers: 40, hidden_size: 2048, moe_intermediate_size: 512, num_experts: 256, num_attention_heads: 16, num_key_value_heads: 2, head_dim: 256, vocab_size: 248320, tie_word_embeddings: false } }, // Qwen/Qwen3.6-35B-A3B@995ad96
    desc: 'MoE · ~35B total / ~3B active · 256 experts · 풀어텐션 10/40(linear 30) · 최대 256K',
  },
  // --- Qwen3.5 하이브리드 linear (AgentWorld) — 40레이어 중 full 10 + linear 30(DeltaNet), KV는 full 10만 ---
  { name: 'Qwen-AgentWorld-35B-A3B', aliases: ['Qwen/Qwen-AgentWorld-35B-A3B'], group: 'Qwen3.5', added: '2026-07-09', tags: ['moe'],
    totalParams: 34.7, activeParams: 3.0, layerCount: 40, fullAttnLayers: 10, kvHeads: 2, kvHeadDim: 256, attnHeads: 16, hiddenSize: 2048, vocabSize: 248320,
    linearAttn: { layers: 30, numKHeads: 16, numVHeads: 32, headKDim: 128, headVDim: 128, convKernel: 4 }, // config.json linear_* 필드
    numExperts: 256, expertsPerToken: 8, experts: { count: 256, used: 8, width: 512, others: 1939796608 }, maxContext: 262144, benchmarks: null,
    ggufFileSource: { parameters: { BF16: 34660610688 }, config: { num_hidden_layers: 40, hidden_size: 2048, moe_intermediate_size: 512, num_experts: 256, num_attention_heads: 16, num_key_value_heads: 2, head_dim: 256, vocab_size: 248320, tie_word_embeddings: false } }, // Qwen/Qwen-AgentWorld-35B-A3B@60d2b04
    desc: 'MoE · ~34.7B / ~3B active · 하이브리드(full 10 + linear 30) · KV는 10레이어만 · 최대 256K' }, // config.json+index: Qwen/Qwen-AgentWorld-35B-A3B

  // === Gemma 4 E2B (Dense + Per-Layer-Embeddings, NOT MoE) — HF config.json ===
  {
    name: 'Gemma 4 e2b', aliases: ['google/gemma-4-E2B-it', 'google/gemma-4-E2B'],
    group: 'Gemma 4',
    added: '2026-05-25',
    tags: ['dense', 'ple'],
    promptBuffer: { baseMiB: 543, bytesPerCell: 2048 },
    totalParams: 5.1,
    activeParams: 2.3,
    // PLE 텐서 = vocab_size_per_layer_input 262144 × hidden_size_per_layer_input 256 × 35L = 2,348,810,240
    // 출처: google/gemma-4-E2B-it config.json(text_config) + GGUF per_layer_token_embd 실측 산술 일치
    // (unsloth GGUF discussion: 1,837MiB = 262144×256×35 × Q6_K 6.5625bpw 정확 재현). GPU 상주 제외 근거는 residentParamsB 참조.
    pleParams: 2.349,
    pleOffloadVerified: true,
    layerCount: 35,
    kvHeads: 1,
    kvHeadDim: 256,
    attnHeads: 8,
    hiddenSize: 1536,
    maxContext: 131072,
    slidingWindow: 512,
    slidingPattern: '4:1', // layer_types 실측: sliding 28 : full 7 (google/gemma-4-E2B-it config.json — 구 '5:1'은 글로벌 6층 오계산, 2026-07-11 정정)
    // 캐시를 갖는 층은 앞쪽 35 − num_kv_shared_layers 20 = 15층(sliding 12 · full 3)뿐이고, 전역 층은 KV헤드 1 × global_head_dim 512다.
    // 뒤쪽 20층은 앞 층의 K·V를 다시 읽는다 — 근거와 로그 = test/gemma4-shared-kv.test.mjs (2026-12-31 정정, 구값 = 전역 7층 × 256).
    globalAttnLayers: 3,
    slidingAttnLayers: 12,
    globalHeadDim: 512,
    benchmarks: { GPQA: 0.3, 'MMLU-Pro': 0.68, 'SWE-Bench': null },
    ggufFileSource: { parameters: { BF16: 5123178051 }, config: { num_hidden_layers: 35, hidden_size: 1536, intermediate_size: 6144, num_attention_heads: 8, num_key_value_heads: 1, head_dim: 256, vocab_size: 262144, tie_word_embeddings: true } }, // google/gemma-4-E2B-it@3e22461
    desc: 'Dense+PLE · 5.1B raw / 2.3B 유효 · 슬라이딩윈도우 512(4:1) · 최대 128K · 벤치 근사치',
  },
  // === Gemma 4 E4B (Dense + PLE) — HF config.json ===
  {
    name: 'Gemma 4 e4b', aliases: ['google/gemma-4-E4B-it', 'google/gemma-4-E4B'],
    group: 'Gemma 4',
    added: '2026-05-25',
    tags: ['dense', 'ple'],
    promptBuffer: { baseMiB: 555, bytesPerCell: 2048 },
    totalParams: 8,
    activeParams: 4.5,
    // PLE 텐서 = 262144 × 256 × 42L = 2,818,572,288 — google/gemma-4-E4B-it config.json(text_config).
    // 공식 유효치 역산 정합: raw 7,996.2M − PLE 2,818.6M − token_embd 671.1M ≈ 4,506M = "4.5B effective" (모델카드·HF 블로그)
    pleParams: 2.819,
    pleOffloadVerified: true,
    layerCount: 42,
    kvHeads: 2,
    kvHeadDim: 256,
    attnHeads: 8,
    hiddenSize: 2560,
    maxContext: 131072,
    slidingWindow: 512,
    slidingPattern: '5:1',
    // layer_types 실측은 sliding 35 : full 7이지만, 캐시를 갖는 층은 앞쪽 42 − num_kv_shared_layers 18 = 24층(sliding 20 · full 4)뿐이고
    // 전역 층은 KV헤드 2 × global_head_dim 512다 — 근거와 로그 = test/gemma4-shared-kv.test.mjs (2026-12-31 정정, 구값 = 전역 7층 × 256).
    globalAttnLayers: 4,
    slidingAttnLayers: 20,
    globalHeadDim: 512,
    benchmarks: { GPQA: 0.586, 'MMLU-Pro': 0.694, 'SWE-Bench': null },
    ggufFileSource: { parameters: { BF16: 7996156490 }, config: { num_hidden_layers: 42, hidden_size: 2560, intermediate_size: 10240, num_attention_heads: 8, num_key_value_heads: 2, head_dim: 256, vocab_size: 262144, tie_word_embeddings: true } }, // google/gemma-4-E4B-it@ee0ef60
    desc: 'Dense+PLE · 8B raw / 4.5B 유효 · 슬라이딩윈도우 512(5:1) · 최대 128K',
  },
  // === Gemma 4 12B Unified (dense) — https://huggingface.co/google/gemma-4-12B-it/blob/main/config.json ===
  {
    name: 'Gemma 4 12b', aliases: ['google/gemma-4-12B-it', 'google/gemma-4-12B'],
    group: 'Gemma 4',
    added: '2026-06-05',
    tags: ['dense'],
    totalParams: 11.95, // 모델카드 "Total Parameters: 11.95B" (encoder-free Unified, 별도 비전/오디오 인코더 없음)
    activeParams: 11.95,
    layerCount: 48,
    kvHeads: 8, // 슬라이딩 40레이어: KV헤드 8 × head_dim 256 (config num_key_value_heads/head_dim)
    kvHeadDim: 256,
    globalKvHeads: 1, // 글로벌(풀어텐션) 8레이어: KV헤드 1 × head_dim 512 (config num_global_key_value_heads/global_head_dim — 이종)
    globalHeadDim: 512,
    attnHeads: 16,
    hiddenSize: 3840,
    maxContext: 262144,
    slidingWindow: 1024,
    slidingPattern: '5:1', // layer_types 실측 카운트: sliding_attention 40 : full_attention 8 (full @ 5,11,…,47)
    benchmarks: { GPQA: 0.788, 'MMLU-Pro': 0.772, 'SWE-Bench': null }, // README 공식 벤치표(GPQA Diamond·MMLU Pro)
    ggufFileSource: { parameters: { BF16: 11959730224 }, config: { num_hidden_layers: 48, hidden_size: 3840, intermediate_size: 15360, num_attention_heads: 16, num_key_value_heads: 8, head_dim: 256, vocab_size: 262144, tie_word_embeddings: true } }, // google/gemma-4-12B-it@707f0a3
    desc: 'Dense · 11.95B · 48레이어 · 슬라이딩윈도우 1024(5:1, 글로벌 8레이어 head_dim 512×1KV) · Unified 멀티모달 · 최대 256K',
  },
  // === Gemma 4 26B A4B (true MoE) — HF config.json ===
  {
    name: 'Gemma 4 26b A4B', aliases: ['google/gemma-4-26B-A4B-it', 'google/gemma-4-26B-A4B'],
    group: 'Gemma 4',
    added: '2026-05-25',
    tags: ['moe'],
    totalParams: 25.5,
    activeParams: 4.0,
    layerCount: 30,
    kvHeads: 8, // 슬라이딩 레이어: KV헤드 8 × head_dim 256
    kvHeadDim: 256,
    globalKvHeads: 2, // 글로벌(풀어텐션) 5레이어: KV헤드 2 × head_dim 512 (이종)
    globalHeadDim: 512,
    attnHeads: 16,
    hiddenSize: 2816,
    numExperts: 128,
    expertsPerToken: 8,
    experts: { count: 128, used: 8, width: 704, others: 2395152926 }, maxContext: 262144,
    slidingWindow: 1024,
    slidingPattern: '5:1',
    benchmarks: { GPQA: 0.823, 'MMLU-Pro': 0.826, 'SWE-Bench': null },
    ggufFileSource: { parameters: { BF16: 25805936206 }, config: { num_hidden_layers: 30, hidden_size: 2816, intermediate_size: 2112, moe_intermediate_size: 704, num_experts: 128, num_attention_heads: 16, num_key_value_heads: 8, head_dim: 256, vocab_size: 262144, tie_word_embeddings: true } }, // google/gemma-4-26B-A4B-it@4d7ae49
    desc: 'MoE · ~26B total / ~4B active · 128 experts · 슬라이딩윈도우 1024(5:1, 글로벌 head_dim 512) · 최대 256K',
  },
  // === Gemma 4 31B (dense) — HF config.json ===
  {
    name: 'Gemma 4 31b', aliases: ['google/gemma-4-31B-it', 'google/gemma-4-31B'],
    group: 'Gemma 4',
    added: '2026-05-25',
    tags: ['dense'],
    totalParams: 30.7,
    activeParams: 30.7,
    layerCount: 60,
    kvHeads: 16, // 슬라이딩 50레이어: KV헤드 16 × head_dim 256
    kvHeadDim: 256,
    globalKvHeads: 4, // 글로벌(풀어텐션) 10레이어: KV헤드 4 × head_dim 512 (이종)
    globalHeadDim: 512,
    attnHeads: 32,
    hiddenSize: 5376,
    maxContext: 262144,
    slidingWindow: 1024,
    slidingPattern: '5:1',
    benchmarks: { GPQA: 0.843, 'MMLU-Pro': 0.852, 'SWE-Bench': null },
    ggufFileSource: { parameters: { BF16: 31273088876 }, config: { num_hidden_layers: 60, hidden_size: 5376, intermediate_size: 21504, num_attention_heads: 32, num_key_value_heads: 16, head_dim: 256, vocab_size: 262144, tie_word_embeddings: true } }, // google/gemma-4-31B-it@842da37
    desc: 'Dense · 30.7B · 60레이어 · 슬라이딩윈도우 1024(5:1, 글로벌 10레이어 head_dim 512) · 최대 256K',
  },
  // --- Llama (Meta) — 별개 생태계 기준점(유지). 공식 config gated(401), unsloth·NousResearch 미러 교차검증(동일) ---
  { name: 'Llama-3.2-3B-Instruct', aliases: ['meta-llama/Llama-3.2-3B-Instruct', 'meta-llama/Llama-3.2-3B'], group: 'Llama', added: '2026-07-09', tags: ['dense'],
    totalParams: 3.2, activeParams: 3.2, layerCount: 28, kvHeads: 8, kvHeadDim: 128, attnHeads: 24, hiddenSize: 3072,
    maxContext: 131072, benchmarks: null,
    ggufFileSource: { parameters: { BF16: 3212749824 }, config: { num_hidden_layers: 28, hidden_size: 3072, intermediate_size: 8192, num_attention_heads: 24, num_key_value_heads: 8, head_dim: 128, vocab_size: 128256, tie_word_embeddings: true } }, // meta-llama/Llama-3.2-3B-Instruct@0cb88a4 수 · config는 gated라 unsloth/Llama-3.2-3B-Instruct@006f5dc 미러(같은 수)
    desc: 'Dense · 3.2B · 28레이어 · GQA(24/8) · 최대 128K' }, // meta-llama/Llama-3.2-3B-Instruct (gated) ↔ unsloth 미러
  { name: 'Llama-3.1-8B-Instruct', aliases: ['meta-llama/Llama-3.1-8B-Instruct', 'meta-llama/Meta-Llama-3.1-8B-Instruct', 'meta-llama/Llama-3.1-8B'], group: 'Llama', added: '2026-07-09', tags: ['dense'],
    totalParams: 8.0, activeParams: 8.0, layerCount: 32, kvHeads: 8, kvHeadDim: 128, attnHeads: 32, hiddenSize: 4096, vocabSize: 128256,
    maxContext: 131072, benchmarks: null,
    ggufFileSource: { parameters: { BF16: 8030261248 }, config: { num_hidden_layers: 32, hidden_size: 4096, intermediate_size: 14336, num_attention_heads: 32, num_key_value_heads: 8, head_dim: 128, vocab_size: 128256, tie_word_embeddings: false } }, // meta-llama/Llama-3.1-8B-Instruct@0e9e39f — config는 unsloth 미러
    desc: 'Dense · 8.0B · 32레이어 · GQA(32/8) · 최대 128K' }, // meta-llama/Llama-3.1-8B-Instruct (gated) ↔ unsloth/Meta-Llama-3.1-8B-Instruct 미러

  // --- MiniCPM (openbmb) — on-device/edge 계열 ---
  { name: 'MiniCPM5-1B', aliases: ['openbmb/MiniCPM5-1B', 'openbmb/MiniCPM5-1B-Base'], group: 'MiniCPM', added: '2026-07-16', tags: ['dense'],
    totalParams: 1.081, activeParams: 1.081, layerCount: 24, kvHeads: 2, kvHeadDim: 128, attnHeads: 16, hiddenSize: 1536,
    maxContext: 131072, benchmarks: null,
    // openbmb/MiniCPM5-1B config.json(model_type=llama·tie_word_embeddings=false). 2독립출처 파라미터: safetensors.index total_size 2,161,265,664B ÷ 2(bf16) = 1,080,632,832 == config-dim 손계산(embed 130560×1536 + 미tied lm_head + 24층×(attn 7,077,888 + mlp 21,233,664)) = 1,080,632,832 정확 일치
    ggufFileSource: { parameters: { BF16: 1080632832 }, config: { num_hidden_layers: 24, hidden_size: 1536, intermediate_size: 4608, num_attention_heads: 16, num_key_value_heads: 2, head_dim: 128, vocab_size: 130560, tie_word_embeddings: false } }, // openbmb/MiniCPM5-1B@87179e5
    desc: 'Dense · 1.1B · GQA(16/2) · on-device/edge · 최대 128K' },

  // --- Draft 소형모델 — Stack 탭(speculative decoding draft+target · IDE 자동완성) 페어용. 플래그십 아님(카탈로그 최신순 정리와 별개 기능군) ---
  // ⚠️ Qwen3 2종 totalParams = GGUF/디스크 기준(임베딩 1회): safetensors 카운트(751.6M/2031.7M)는 tied lm_head 중복 저장 포함 — 사용 금지.
  //    검증(2026-07-09 verifier): Qwen3-0.6B-Q8_0.gguf 실측 639,446,688B = 596.0M×Q8_0+메타 ✓ / 1.7B GGUF 1,834,426,016B ✓ (2출처+GGUF 실측)
  //    단, 그건 공식 Qwen GGUF·unsloth 빌드다. bartowski·ggml-org·lmstudio·mradermacher GGUF는 lm_head를 output으로 따로 담는다
  //    (bartowski Q8_0 헤더 실측 751.6M = token_embd 155.6M + output 155.6M + 본체, 2026-10-23) — 같은 이름의 가장 큰 파일(PUBLIC_GGUF의 largest)이 이쪽이다.
  { name: 'Qwen3-0.6B', aliases: ['Qwen/Qwen3-0.6B', 'Qwen/Qwen3-0.6B-Base'], group: 'Draft', added: '2026-07-09', tags: ['dense', 'draft'],
    totalParams: 0.596, activeParams: 0.596, layerCount: 28, kvHeads: 8, kvHeadDim: 128, attnHeads: 16, hiddenSize: 1024,
    maxContext: 40960, benchmarks: null, // config max_position_embeddings 40960 (모델카드 공표 native 32K — config 기준 원칙)
    ggufFileSource: { parameters: { BF16: 751632384 }, config: { num_hidden_layers: 28, hidden_size: 1024, intermediate_size: 3072, num_attention_heads: 16, num_key_value_heads: 8, head_dim: 128, vocab_size: 151936, tie_word_embeddings: true } }, // Qwen/Qwen3-0.6B@c1899de
    desc: 'Dense · 0.6B · vLLM 표준 draft — Qwen 계열 타깃 페어 (vocab 151936 호환)' }, // Qwen/Qwen3-0.6B config.json + HF API + GGUF 실측
  { name: 'Qwen3-1.7B', aliases: ['Qwen/Qwen3-1.7B', 'Qwen/Qwen3-1.7B-Base'], group: 'Draft', added: '2026-07-09', tags: ['dense', 'draft'],
    totalParams: 1.721, activeParams: 1.721, layerCount: 28, kvHeads: 8, kvHeadDim: 128, attnHeads: 16, hiddenSize: 2048,
    maxContext: 40960, benchmarks: null,
    ggufFileSource: { parameters: { BF16: 2031739904 }, config: { num_hidden_layers: 28, hidden_size: 2048, intermediate_size: 6144, num_attention_heads: 16, num_key_value_heads: 8, head_dim: 128, vocab_size: 151936, tie_word_embeddings: true } }, // Qwen/Qwen3-1.7B@70d244c
    desc: 'Dense · 1.7B · 30B급 타깃엔 0.6B보다 스루풋 우위(vLLM 벤치) — Qwen 계열 draft' }, // Qwen/Qwen3-1.7B config.json + HF API + GGUF 실측
  { name: 'Llama-3.2-1B-Instruct', aliases: ['meta-llama/Llama-3.2-1B-Instruct', 'meta-llama/Llama-3.2-1B'], group: 'Draft', added: '2026-07-09', tags: ['dense', 'draft'],
    totalParams: 1.236, activeParams: 1.236, layerCount: 16, kvHeads: 8, kvHeadDim: 64, attnHeads: 32, hiddenSize: 2048,
    maxContext: 131072, benchmarks: null, // params 1,235,814,400 = 분석 카운트 바이트단위 일치(tied·lm_head 미저장 — 그대로 디스크 기준)
    ggufFileSource: { parameters: { BF16: 1235814400 }, config: { num_hidden_layers: 16, hidden_size: 2048, intermediate_size: 8192, num_attention_heads: 32, num_key_value_heads: 8, head_dim: 64, vocab_size: 128256, tie_word_embeddings: true } }, // meta-llama/Llama-3.2-1B-Instruct@9213176 수 · config는 gated라 unsloth/Llama-3.2-1B-Instruct@5a8abab 미러(같은 수)
    desc: 'Dense · 1.2B · Llama 3.x 타깃 표준 draft (vocab 128256 호환) · 최대 128K' }, // meta-llama(gated) ↔ unsloth·NousResearch 미러 2종 일치
  { name: 'Gemma-3-1B-it', aliases: ['google/gemma-3-1b-it', 'google/gemma-3-1b-pt'], group: 'Draft', added: '2026-07-09', tags: ['dense', 'draft'],
    totalParams: 1.0, activeParams: 1.0, layerCount: 26, kvHeads: 1, kvHeadDim: 256, attnHeads: 4, hiddenSize: 1152,
    maxContext: 32768, slidingWindow: 512, globalAttnLayers: 4, // transformers gemma3 + google/gemma_pytorch 2출처: 26층 중 full-attention 4(레이어 6·12·18·24), 나머지 22층 window 512
    benchmarks: null,
    ggufFileSource: { parameters: { BF16: 999885952 }, config: { num_hidden_layers: 26, hidden_size: 1152, intermediate_size: 6912, num_attention_heads: 4, num_key_value_heads: 1, head_dim: 256, vocab_size: 262144 } }, // google/gemma-3-1b-it@dcc83ea 수 · config는 gated라 unsloth/gemma-3-1b-it@5b11413 미러(같은 수)
    desc: 'Dense · 1.0B · MQA(4/1) · 슬라이딩 512(글로벌 4레이어) — Gemma 계열 draft · 최대 32K' }, // google/gemma-3-1b-it(gated) ↔ unsloth·mlx 미러 + gemma_pytorch

  // === Claude Opus 4.7 — Cloud (벤치마크 기준점, 메모리 시뮬 제외) ===
  // 출처: Claude Opus 4.7 System Card, Table 8.1.A(p.190-191) 및 §8.2 — 2026-09-14 원문 직접 확인.
  //   https://www-cdn.anthropic.com/037f06850df7fbe871e206dad004c3db5fd50340/Claude%20Opus%204.7%20System%20Card.pdf
  //   SWE-bench Verified 87.6% · GPQA Diamond 94.2% (둘 다 adaptive thinking max effort, 5회 평균)
  // ⚠️ MMLU-Pro = null: Anthropic은 이 모델에 MMLU-Pro를 공표한 적이 없다(공표하는 건 MMMLU 91.5% §8.5,
  //   GMMLU 평균 89.9% §8.12.1). 2026-09-14 이전까지 이 자리에 있던 0.899 는 그 GMMLU 89.9% 와 정확히
  //   일치해 다른 벤치가 MMLU-Pro 칸에 들어간 것으로 판단하고 제거했다 — 출처 없는 숫자는 남기지 않는다.
  {
    name: 'Claude Opus 4.7',
    group: 'Claude (Cloud)',
    added: '2026-05-25',
    tags: ['cloud', 'dense'],
    totalParams: null,
    activeParams: null,
    layerCount: null,
    kvHeads: null,
    kvHeadDim: null,
    attnHeads: null,
    hiddenSize: null,
    maxContext: 1000000,
    isCloud: true,
    benchmarks: { GPQA: 0.942, 'MMLU-Pro': null, 'SWE-Bench': 0.876 },
    contextLimit: '1M',
    desc: 'Cloud 모델 — 벤치마크 기준점 (로컬 설치 불가, 비교용)',
  },

  // === Hy3 (Tencent, MoE 192E top-8 + shared 1) — Day-0 2026-07-13, https://huggingface.co/tencent/Hy3 config.json ===
  // ⚠️ 배열 끝 append 고정(?m= 링크 보존). BF16 확정: HF API safetensors BF16 298,786,140,416 + F32 15,360
  //    → ×2B(+×4B) = index total 597,572,342,272 B 바이트 정확 일치. FP8은 별도 레포(tencent/Hy3-FP8).
  {
    name: 'Hy3', aliases: ['tencent/Hy3'],
    group: 'Hunyuan',
    added: '2026-07-13',
    tags: ['moe'],
    // 298.8 = 디스크/로드 풋프린트(엔진 관례) — 모델카드 "295B 본체 + MTP 3.8B". ⚠️ 커뮤니티 GGUF가 MTP를 포함
    //    ("80 layers + 1 MTP", Q4_K_M 181GB = 298.8B×4.8944/8 ±1.5% — vcruz305/Hy3-GGUF 실측, verifier 2026-07-13)
    //    → nextn 탈락 가정(295) 기각, 실파일 기준 298.8 채택.
    totalParams: 298.8,
    activeParams: 21, // 모델카드 "Activated: 21B" (산술 재구성 ≈20.6B 부합: attn 6.04 + MoE 79L×(8+1shared)×18.87M + dense L0 + embed×2 untied)
    layerCount: 80,
    kvHeads: 8,
    kvHeadDim: 128,
    attnHeads: 64,
    hiddenSize: 4096,
    numExperts: 192,
    expertsPerToken: 8,
    experts: { count: 192, used: 8, width: 1536, first: 1, others: 8252201792, draftOnCard: true }, maxContext: 262144, // config max_position_embeddings, rope_type default(스케일링 없음) — 모델카드 "256K"
    benchmarks: { GPQA: 0.904, 'MMLU-Pro': null, 'SWE-Bench': 0.78 }, // 모델카드 공식: GPQA Diamond 90.4 / SWE-Bench Verified 78 / MMLU-Pro 미공표
    ggufFileSource: { parameters: { BF16: 298786140416, F32: 15360 }, config: { num_hidden_layers: 80, hidden_size: 4096, intermediate_size: 13312, moe_intermediate_size: 1536, num_experts: 192, num_attention_heads: 64, num_key_value_heads: 8, head_dim: 128, vocab_size: 120832, tie_word_embeddings: false } }, // tencent/Hy3@a960ebc
    desc: 'MoE · 295B(+3.8B MTP) / 21B active · 표준 GQA(8KV×128) 전층 풀어텐션 · 최대 256K · Apache 2.0',
  },

  // ==========================================================================
  //  Qwen 3.8 (Alibaba) — 2026-08 Day-0. qwen3_5 아키(Gated DeltaNet 3 : Gated Attention 1).
  //  ⚠️ 배열 끝 append 고정(?m= 링크 보존) — Hy3와 동일 규칙.
  //  3중 교차검증: ① config.json layer_types 카운트 ② safetensors index total_size÷2
  //               ③ 모델카드 "Hidden Layout" 서술 — 셋이 완전 일치.
  // ==========================================================================
  {
    name: 'Qwen 3.8 27B', aliases: ['Qwen/Qwen3.8-27B'],
    group: 'Qwen 3.8',
    added: '2026-08-24',
    tags: ['dense', 'vlm'],
    // 27,781,427,952 = HF API safetensors BF16 == index total_size 55,562,855,904 ÷ 2 (바이트 정확 일치)
    // 비전 인코더(model.visual 333텐서, SigLIP depth 27) 포함한 실제 체크포인트 전체 — 사용자 확정 2026-08-24.
    totalParams: 27.781,
    activeParams: null, // dense
    layerCount: 64,
    fullAttnLayers: 16, // layer_types: full_attention 16 / linear_attention 48 (모델카드 "16 × (3×DeltaNet → 1×Gated Attention)")
    kvHeads: 4,         // num_key_value_heads (모델카드 "4 for KV")
    kvHeadDim: 256,     // head_dim (모델카드 "Head Dimension: 256")
    attnHeads: 24,      // 모델카드 "24 for Q"
    hiddenSize: 5120,
    linearAttn: { layers: 48, numKHeads: 16, numVHeads: 48, headKDim: 128, headVDim: 128, convKernel: 4 }, // 모델카드 "48 for V, 16 for QK, Head Dim 128"
    maxContext: 262144, // config max_position_embeddings — 모델카드 "262,144 natively"(1M은 호스티드 확장)
    benchmarks: { GPQA: 0.892, 'MMLU-Pro': null, 'SWE-Bench': null }, // 모델카드 GPQA Diamond 89.2. MMLU-Pro 미공표, SWE는 Pro만 공표(Verified 아님 → 미기입)
    ggufFileSource: { parameters: { BF16: 27781427952 }, config: { num_hidden_layers: 64, hidden_size: 5120, intermediate_size: 17408, num_attention_heads: 24, num_key_value_heads: 4, head_dim: 256, vocab_size: 248320, tie_word_embeddings: false } }, // Qwen/Qwen3.8-27B@1d4bf0f
    desc: 'Dense · 27.8B(비전 인코더 포함) · 64레이어(풀어텐션 16 + DeltaNet 48) · KV는 16레이어만 · 최대 256K',
  },
  {
    name: 'Qwen 3.8 2.4T-A95B', aliases: ['Qwen/Qwen3.8-2.4T-A95B'],
    group: 'Qwen 3.8',
    added: '2026-08-24',
    tags: ['moe'],
    // 2,446,182,725,504 = HF API safetensors BF16 == index total_size 4,892,365,451,008 ÷ 2 (바이트 정확 일치)
    totalParams: 2446.183,
    activeParams: 95, // 모델카드 "2.4T in total and 95B activated"
    layerCount: 92,
    fullAttnLayers: 23, // layer_types: full 23 / linear 69 (모델카드 "23 × (3×DeltaNet → 1×Gated Attention)")
    kvHeads: 4,
    kvHeadDim: 256,
    attnHeads: 64,
    hiddenSize: 8192,
    vocabSize: 248320,
    linearAttn: { layers: 69, numKHeads: 16, numVHeads: 128, headKDim: 128, headVDim: 128, convKernel: 4 }, // 모델카드 "128 for V, 16 for QK, Head Dim 128"
    numExperts: 512,
    expertsPerToken: 10, // 모델카드 "10 Routed + 1 Shared"
    experts: { count: 512, used: 10, width: 2048, others: 46948513152 }, maxContext: 262144,  // 모델카드 "262,144 natively"
    benchmarks: null,    // 카드의 벤치 열 헤더가 호스티드 변형 "Qwen3.8-Max" — 오픈 체크포인트 귀속 불확실 → 미기입
    ggufFileSource: { parameters: { BF16: 2446182725504 }, config: { num_hidden_layers: 92, hidden_size: 8192, moe_intermediate_size: 2048, num_experts: 512, num_attention_heads: 64, num_key_value_heads: 4, head_dim: 256, vocab_size: 248320, tie_word_embeddings: false } }, // Qwen/Qwen3.8-2.4T-A95B@4f885e5
    desc: 'MoE · 2.4T / 95B active · 512 experts(top-10+shared) · 풀어텐션 23/92(DeltaNet 69) · 최대 256K',
  },

  // ==========================================================================
  //  Laguna 2.1 (poolside) — 2026-07 릴리스. 표준 GQA + full/SWA(window 512) 인터리브.
  //  현 엔진의 슬라이딩 경로로 그대로 계산 가능(신규 수학 불필요).
  //  교차검증: config.json layer_types 카운트 ↔ 모델카드 서술 일치.
  // ==========================================================================
  {
    name: 'Laguna XS 2.1', aliases: ['poolside/Laguna-XS-2.1'],
    group: 'Laguna',
    added: '2026-08-24',
    tags: ['moe'],
    // 33,442,617,088 = HF API safetensors BF16 == index total_size 66,885,234,176 ÷ 2
    totalParams: 33.443,
    activeParams: 3, // 모델카드 "33B total ... with 3B activated parameters per token"
    layerCount: 40,
    globalAttnLayers: 10, // layer_types: full_attention 10 / sliding_attention 30
    slidingWindow: 512,   // config sliding_window
    kvHeads: 8,
    kvHeadDim: 128,
    attnHeads: 48,
    hiddenSize: 2048,
    numExperts: 256,
    expertsPerToken: 8,
    experts: { count: 256, used: 8, width: 512, first: 1, others: 1830147840 }, maxContext: 262144,
    benchmarks: { GPQA: null, 'MMLU-Pro': null, 'SWE-Bench': 0.709 }, // 모델카드 SWE-bench Verified 70.9%(pass@1 4회 평균). GPQA·MMLU-Pro 미공표
    ggufFileSource: { parameters: { BF16: 33442617088 }, config: { num_hidden_layers: 40, hidden_size: 2048, intermediate_size: 8192, moe_intermediate_size: 512, num_experts: 256, num_attention_heads: 48, num_key_value_heads: 8, head_dim: 128, vocab_size: 100352, tie_word_embeddings: false } }, // poolside/Laguna-XS-2.1@c5f3626
    desc: 'MoE · 33.4B / 3B active · 256 experts(top-8) · 슬라이딩512(full 10/40) · 최대 256K · OpenMDW-1.1',
  },
  {
    name: 'Laguna S 2.1', aliases: ['poolside/Laguna-S-2.1'],
    group: 'Laguna',
    added: '2026-08-24',
    tags: ['moe'],
    // 117,561,977,600 = HF API safetensors BF16 == index total_size 235,123,955,200 ÷ 2
    totalParams: 117.562,
    activeParams: 8, // 모델카드 "118B total ... with 8B activated"
    layerCount: 48,
    globalAttnLayers: 12, // 모델카드 "48 layers in a 1:3 global-to-SWA ratio (12 global, 36 sliding, window 512)" — config layer_types와 일치
    slidingWindow: 512,
    kvHeads: 8,
    kvHeadDim: 128,
    attnHeads: 48,
    hiddenSize: 3072,
    numExperts: 256,
    expertsPerToken: 10,
    experts: { count: 256, used: 10, width: 1024, first: 1, others: 3705498368 }, maxContext: 1048576, // config max_position_embeddings
    benchmarks: null,    // 카드 벤치표에 SWE-bench Verified·GPQA·MMLU-Pro 없음(Multilingual/Pro/Terminal만) → 미기입
    ggufFileSource: { parameters: { BF16: 117561977600 }, config: { num_hidden_layers: 48, hidden_size: 3072, intermediate_size: 12288, moe_intermediate_size: 1024, num_experts: 256, num_attention_heads: 48, num_key_value_heads: 8, head_dim: 128, vocab_size: 100352, tie_word_embeddings: false } }, // poolside/Laguna-S-2.1@0f57314
    desc: 'MoE · 117.6B / 8B active · 256 experts(top-10) · 슬라이딩512(full 12/48) · 최대 1M · OpenMDW-1.1',
  },

  // ==========================================================================
  //  Spark-X2.5 (XHToken) — 2026-09 Day-0 (#103). model_type spark2_5: 표준 GQA(16/4, head_dim 256) + SWA(512) 3:1 인터리브.
  //  ⚠️ 배열 끝 append 고정(?m= 링크 보존). 1차 출처(전부 pinned revision 5e10fcc0286756aebf7c41dc52c1e42d95c70281):
  //   config.json  https://huggingface.co/XHToken/Spark-X2.5-4B/blob/5e10fcc0286756aebf7c41dc52c1e42d95c70281/config.json
  //   modeling     https://huggingface.co/XHToken/Spark-X2.5-4B/blob/5e10fcc0286756aebf7c41dc52c1e42d95c70281/modeling_spark.py
  //   index        https://huggingface.co/XHToken/Spark-X2.5-4B/blob/5e10fcc0286756aebf7c41dc52c1e42d95c70281/model.safetensors.index.json
  //   HF API       https://huggingface.co/api/models/XHToken/Spark-X2.5-4B/revision/5e10fcc0286756aebf7c41dc52c1e42d95c70281
  //  3중 교차검증(바이트 정확 일치): ① HF API safetensors BF16 4,112,079,360 == index total_parameters == total_size 8,224,158,720 ÷ 2
  //   ② 5개 shard 헤더의 텐서 shape 곱 합계 == 4,112,079,360
  //   ③ config 치수 손계산 == 4,112,079,360: 36 × [q_k_v_proj 2560×6144 + out_proj 4096×2560 + g_proj 2560×16
  //      + MLP 3×2560×10240 + norm 2×2560] + embedding 131072×2560(tied) + 최종 norm 2560
  //  g_proj(hidden→num_heads)는 어텐션 출력에 곱하는 헤드별 게이트(modeling_spark.py Spark2_5Attention) — 가중치 40,960/layer만
  //  늘고 K/V 캐시 shape(4 kvh × 256)는 불변. 라이선스 Apache-2.0(모델카드·LICENSE). 1.7B 형제 모델은 이번 변경에 미포함.
  // ==========================================================================
  {
    name: 'Spark-X2.5-4B', aliases: ['XHToken/Spark-X2.5-4B'], onlySize: true,
    group: 'Spark',
    added: '2026-09-05',
    tags: ['dense'],
    totalParams: 4.112, // 4,112,079,360
    activeParams: 4.112, // dense — 전 파라미터 활성
    layerCount: 36,
    globalAttnLayers: 9,   // layer_types: full_attention 9 (idx 3,7,…,35) / sliding_attention 27
    slidingWindow: 512,    // config sliding_window
    slidingPattern: '3:1', // 27:9 실카운트 — 모델카드 "one full-attention layer with three sliding-window attention layers"
    kvHeads: 4,
    kvHeadDim: 256,
    attnHeads: 16,
    hiddenSize: 2560,
    maxContext: 1048576, // config max_position_embeddings — 모델카드 "native context windows of up to 1M tokens"
    benchmarks: null,    // 카드 표의 "GPQA"는 Diamond 명시·체크포인트 귀속이 없고 MMLU-Pro 미공표 → 미기입(엔진 원칙: 공개·검증된 것만)
    ggufFileSource: { parameters: { BF16: 4112079360 }, config: { num_hidden_layers: 36, hidden_size: 2560, intermediate_size: 10240, num_attention_heads: 16, num_key_value_heads: 4, head_dim: 256, vocab_size: 131072, tie_word_embeddings: true } }, // XHToken/Spark-X2.5-4B@0bcb356
    desc: 'Dense · 4.1B · 36레이어 · GQA(16/4, head_dim 256) · 슬라이딩512(3:1, full 9/36) · 최대 1M · Apache 2.0',
  },
  // ==========================================================================
  //  Granite-4.2-30B (IBM, model_type granite / GraniteForCausalLM) — 2026-09-05 Day-0 (#93)
  //  구조 = 표준 dense GQA(32 heads / 8 kv-heads, head_dim = hidden 4096 / 32 = 128) · 64 레이어 전부 full attention
  //  (sliding·layer_types·linear·MoE·MLA·PLE·MTP 키 전무). Granite 고유 스칼라(attention_multiplier 0.0078125 = 1/128 ·
  //  embedding_multiplier · residual_multiplier · logits_scaling)는 값 스케일링만 하고 텐서 치수·KV 레이아웃을 바꾸지 않는다
  //  (config-gate BENIGN). trust_remote_code/auto_map 없음(transformers 4.57.1 네이티브); 레포의 granite_thinking_parser.py는
  //  vLLM 추론 텍스트(<think>) 파서 플러그인, model.sig는 서명 파일 — 둘 다 메모리와 무관.
  //  1차 출처(전부 pinned revision 9e668ce1c538387ef24d3644e9b0606647762636 — 2026-09-04 모델카드 갱신 커밋.
  //   config/generation_config/index blob은 이슈 #93 코멘트의 8b445a5c315f32da0f89e1f648bfec0cd601b154 와 byte-identical):
  //   config.json  https://huggingface.co/ibm-granite/granite-4.2-30b/blob/9e668ce1c538387ef24d3644e9b0606647762636/config.json
  //   index        https://huggingface.co/ibm-granite/granite-4.2-30b/blob/9e668ce1c538387ef24d3644e9b0606647762636/model.safetensors.index.json
  //   HF API       https://huggingface.co/api/models/ibm-granite/granite-4.2-30b/revision/9e668ce1c538387ef24d3644e9b0606647762636
  //   모델카드     https://huggingface.co/ibm-granite/granite-4.2-30b/blob/9e668ce1c538387ef24d3644e9b0606647762636/README.md
  //  3중 교차검증(바이트 정확 일치): ① HF API safetensors BF16 29,276,770,304 == index total_size 58,553,540,608 ÷ 2
  //   ② 11개 shard 헤더의 텐서 shape 곱 합계 == 29,276,770,304 (579 텐서 전부 BF16; shard 합 58,553,607,904 − 텐서 = 헤더 67,296 B)
  //   ③ config 치수 손계산 == 29,276,770,304: 64 × [q 4096×4096 + k 1024×4096 + v 1024×4096 + o 4096×4096
  //      + MLP 3×4096×32768 + norm 2×4096] + embed 100352×4096 + lm_head 100352×4096(untied) + 최종 norm 4096
  //  maxContext = config max_position_embeddings 131072(모델카드 "Natively Supports 128K"). 카드의 "512K 확장"은 config에 없어
  //  미반영(config 기준 원칙). 라이선스 Apache-2.0(모델카드·HF cardData). 3B/8B 형제·base 모델은 이번 변경에 미포함.
  // ==========================================================================
  {
    name: 'Granite-4.2-30B', aliases: ['ibm-granite/granite-4.2-30b'],
    group: 'Granite',
    added: '2026-09-05',
    tags: ['dense'],
    totalParams: 29.277, // 29,276,770,304
    activeParams: 29.277, // dense — 전 파라미터 활성
    layerCount: 64,
    kvHeads: 8,
    kvHeadDim: 128, // config에 head_dim 키 없음 → 4096/32. shard 헤더 k_proj.weight [1024, 4096] = 8 × 128 로 확인
    attnHeads: 32,
    hiddenSize: 4096,
    maxContext: 131072,
    benchmarks: null, // 카드 표의 "GPQA"는 Diamond 명시가 없고 체크포인트(thinking 모드) 귀속이 불명 → 미기입(엔진 원칙: 공개·검증된 것만)
    ggufFileSource: { parameters: { BF16: 29276770304 }, config: { num_hidden_layers: 64, hidden_size: 4096, intermediate_size: 32768, num_attention_heads: 32, num_key_value_heads: 8, vocab_size: 100352, tie_word_embeddings: false } }, // ibm-granite/granite-4.2-30b@9e668ce
    desc: 'Dense · 29.3B · 64레이어 · GQA(32/8, head_dim 128) · 최대 128K · Apache 2.0',
  },

  // ==========================================================================
  //  GLM-5.3 (zai-org) — 2026-09-05 사설 준비(트래픽 실험 gate 이전, 배포 전). HF revision aca966e4e02791568aa6a4ced368624b3d897f42.
  //  공식 모델카드: "GLM-5.3 uses the same base model as GLM-5.2 — every gain comes from post-training."
  //   https://huggingface.co/zai-org/GLM-5.3/blob/aca966e4e02791568aa6a4ced368624b3d897f42/README.md
  //  config.json은 GLM-5.2(cf457fa734ab149ffef225f80893eb38c6ff5cdc)와 quantization_config(fp8·e4m3·block 128×128)·transformers_version만 다르다:
  //   https://huggingface.co/zai-org/GLM-5.3/blob/aca966e4e02791568aa6a4ced368624b3d897f42/config.json
  //   https://huggingface.co/zai-org/GLM-5.2/blob/cf457fa734ab149ffef225f80893eb38c6ff5cdc/config.json
  //  파라미터: HF API safetensors.parameters(논리 수) BF16 2,103,729,152 + F8_E4M3 751,226,191,872 + F32 19,456 = 753,329,940,480
  //   — GLM-5.2(BF16 753,329,921,024 + F32 19,456)와 total 정확 일치. 카탈로그는 GLM-5.2와 같은 정수 관례 753 (parseHfConfig는
  //   두 config 모두 DSA index_topk로 fail-closed 거부하므로 카탈로그↔즉석 파싱 parity 경로가 없다).
  //   https://huggingface.co/api/models/zai-org/GLM-5.3/revision/aca966e4e02791568aa6a4ced368624b3d897f42
  //  형상: 78 layers · hidden 6144 · 64/64 heads · kv_lora_rank 512 · qk_rope_head_dim 64 · 256 experts(top-8) · max 1,048,576.
  //   kvHeadDim 256 = config v_head_dim/qk_head_dim(qk_nope 192 + rope 64); config head_dim 192는 qk_nope_head_dim이다.
  //   MLA 경로(calcKVCache/calcMaxContext)는 mlaKvLoraRank+mlaRopeDim만 쓰므로 kvHeadDim은 비작동(naiveKVCache 비교값·MCP 원시 노출뿐)
  //   — GLM-5.2 행과 같은 값으로 parity 유지. activeParams 40은 GLM-5.2 행에서 상속(같은 base) — 새 측정 아님.
  //  핀 리비전의 저장 정밀도는 FP8이지만 판정 입력은 사용자가 고르는 양자화라 행은 논리 파라미터 수만 갖는다(Hy3-FP8 관례).
  //  벤치마크 미기입(엔진 원칙). ?m= 인덱스 26 — append-only, 표시 순서는 MODEL_GROUP_ORDER('GLM').
  // ==========================================================================
  { name: 'GLM-5.3', aliases: ['zai-org/GLM-5.3'], group: 'GLM', added: '2026-09-06', tags: ['moe', 'mla'],
    totalParams: 753, activeParams: 40, layerCount: 78, kvHeads: 64, kvHeadDim: 256, attnHeads: 64, hiddenSize: 6144, vocabSize: 154880,
    officialParams: 744, // HF 카드(@aca966e)엔 미기재 · 공식 GitHub 모델 표 "GLM-5.3 | 744B-A40B" — https://github.com/zai-org/GLM-5/blob/83c03d317378f86f0a012f7c4cd48b6243c7e69b/README.md · AWS Bedrock 모델 카드 "744B total parameters" — https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-zai-glm-5-3.html (저장 텐서 753B는 MTP 층 포함)
    numExperts: 256, expertsPerToken: 8, mlaKvLoraRank: 512, mlaRopeDim: 64, indexerKeyDim: 128, indexerLayers: 21, promptBuffer: { baseMiB: 216, bytesPerCell: 3072 },
    experts: { count: 256, used: 8, width: 2048, first: 3, others: 18183904512 }, maxContext: 1048576, benchmarks: null,
    ggufFileSource: { parameters: { BF16: 2103729152, F8_E4M3: 751226191872, F32: 19456 }, config: { num_hidden_layers: 78, hidden_size: 6144, intermediate_size: 12288, moe_intermediate_size: 2048, n_routed_experts: 256, num_attention_heads: 64, num_key_value_heads: 64, head_dim: 192, vocab_size: 154880, tie_word_embeddings: false } }, // zai-org/GLM-5.3@ba32f8c
    desc: 'MoE · MLA · 753B / ~40B active · 256 experts(top-8) · 압축 KV · 최대 1M (4bit도 512GB급만 fit) · GLM-5.2와 같은 base(post-training만 차이)' },

  // ==========================================================================
  //  MiniCPM5-2B (openbmb) — 2026-09-14 Day-0. 기존 MiniCPM5-1B와 같은 표준 llama GQA 경로(신규 수학 없음).
  //  ⚠️ 배열 끝 append 고정(?m= 링크 보존). 1차 출처(전부 pinned revision 12a3808a956f869c767195e9266b59c4d21d92e2):
  //   config.json  https://huggingface.co/openbmb/MiniCPM5-2B/blob/12a3808a956f869c767195e9266b59c4d21d92e2/config.json
  //   index        https://huggingface.co/openbmb/MiniCPM5-2B/blob/12a3808a956f869c767195e9266b59c4d21d92e2/model.safetensors.index.json
  //   HF API       https://huggingface.co/api/models/openbmb/MiniCPM5-2B
  //  3중 교차검증(바이트 정확 일치, 2,516,756,480): ① HF API safetensors BF16 == index total_size 5,033,512,960 ÷ 2
  //   ② config 치수 손계산 == 2,516,756,480: 42 × [q 2048×2048 + k 2048×256 + v 2048×256 + o 2048×2048
  //      + MLP 3×2048×6144 + norm 2×2048] + embed 130560×2048 + lm_head 130560×2048(untied) + 최종 norm 2048
  //   ③ 단일 shard(model-00000-of-00001.safetensors) 파일 하나라 index total_size가 곧 실파일 바이트다.
  //  maxContext = config max_position_embeddings 131072(rope_scaling null — 확장 없음). 라이선스 Apache-2.0(HF cardData).
  //  벤치 미기입: 모델카드 표에 GPQA Diamond·MMLU-Pro·SWE-Bench Verified 귀속 표기가 없다(엔진 원칙).
  // ==========================================================================
  { name: 'MiniCPM5-2B', aliases: ['openbmb/MiniCPM5-2B'], group: 'MiniCPM', added: '2026-09-14', tags: ['dense'],
    totalParams: 2.517, activeParams: 2.517, layerCount: 42, kvHeads: 2, kvHeadDim: 128, attnHeads: 16, hiddenSize: 2048,
    officialParams: 2.517, // 모델카드 "Number of Parameters: 2,516,756,480" — https://huggingface.co/openbmb/MiniCPM5-2B/blob/12a3808a956f869c767195e9266b59c4d21d92e2/README.md (= 위 3중 교차검증 값)
    maxContext: 131072, benchmarks: null,
    ggufFileSource: { parameters: { BF16: 2516756480 }, config: { num_hidden_layers: 42, hidden_size: 2048, intermediate_size: 6144, num_attention_heads: 16, num_key_value_heads: 2, head_dim: 128, vocab_size: 130560, tie_word_embeddings: false } }, // openbmb/MiniCPM5-2B@f974000
    desc: 'Dense · 2.5B · 42레이어 · GQA(16/2) · on-device/edge · 최대 128K · Apache 2.0' },

  // ==========================================================================
  //  Claude Opus 5 — Cloud (2026-07-24 공개). 2026-09-14 추가.
  //  ⚠️ 배열 끝 append 고정(?m= 링크 보존). 벤치 기준점(OPUS·opusPct)은 **4.7 그대로 둔다** —
  //     Opus 5 공식 발표는 GPQA Diamond·MMLU-Pro·SWE-bench Verified 중 **어느 것도 공표하지 않는다**
  //     (Frontier-Bench v0.1 · CursorBench 3.2 · ARC-AGI 3 · OSWorld 2.0 · GDPval-AA v2 · HLE 등 에이전틱 평가만).
  //     https://www.anthropic.com/news/claude-opus-5
  //     엔진 원칙상 그 세 가지 외의 벤치는 기입하지 않으므로 benchmarks = null 이다. 카탈로그에 최신 모델이
  //     보이되 비교 숫자는 지어내지 않는 상태 — "틀린 숫자 > 없는 숫자" 규칙 그대로.
  //  maxContext 1,000,000 = 공식 모델 사양(컨텍스트 1M). 구조 필드는 비공개라 전부 null(메모리 시뮬 제외).
  // ==========================================================================
  {
    name: 'Claude Opus 5',
    group: 'Claude (Cloud)',
    added: '2026-09-14',
    tags: ['cloud', 'dense'],
    totalParams: null,
    activeParams: null,
    layerCount: null,
    kvHeads: null,
    kvHeadDim: null,
    attnHeads: null,
    hiddenSize: null,
    maxContext: 1000000,
    isCloud: true,
    benchmarks: null,
    contextLimit: '1M',
    desc: 'Cloud 모델 — 최신 Claude (공식 GPQA/MMLU-Pro/SWE-V 미공표라 비교 수치 없음)',
  },

  // ==========================================================================
  //  Nex-N2.5 (nex-agi) — 2026-09-14 Day-0. model_type qwen3_5_moe(Gated DeltaNet 3 : Gated Attention 1).
  //  현 엔진의 linearAttn + fullAttnLayers 경로로 그대로 계산된다(신규 수학 불필요).
  //  ⚠️ 배열 끝 append 고정(?m= 링크 보존).
  //  ⚠️ totalParams 는 비전 타워(vision_config depth 27)를 **포함한 체크포인트 전체**다 — Qwen 3.8 27B 행의
  //     확정 관례(2026-08-24)와 같다. 텍스트 전용 가중치만 재려면 별도 근거가 필요하므로 하지 않는다.
  //  ⚠️ activeParams = null: 모델카드가 활성 파라미터를 공표하지 않는다(Hy3 "Activated: 21B", Laguna
  //     "3B activated" 같은 표기가 없음). 산술 추정치를 카드값처럼 적지 않는다.
  //  라이선스 Apache-2.0(HF cardData). 형제 Nex-N2.5-Max 는 model_type deepseek_v4(compressed_sparse_attention
  //  + index_topk) 라 미모델링 — 추가하지 않는다.
  // ==========================================================================
  {
    // 35,107,181,936 = HF API safetensors BF16 == index total_size 70,214,363,872 ÷ 2 (바이트 정확 일치)
    // https://huggingface.co/nex-agi/Nex-N2.5-mini/blob/87420286149d9cce9bd46cd335ef9bda33c37c1b/config.json
    name: 'Nex-N2.5-mini', aliases: ['nex-agi/Nex-N2.5-mini'],
    group: 'Nex',
    added: '2026-09-14',
    tags: ['moe', 'vlm'],
    totalParams: 35.107,
    officialParams: null, // 모델카드(@8742028) 총 파라미터 미공표(공식 X 글 "Mini (35B)"는 단일 출처·미검증) — 표시는 totalParams(실측)
    activeParams: null, // 모델카드 미공표
    layerCount: 40,
    fullAttnLayers: 10, // layer_types: full_attention 10 / linear_attention 30
    kvHeads: 2,
    kvHeadDim: 256,
    attnHeads: 16,
    hiddenSize: 2048,
    linearAttn: { layers: 30, numKHeads: 16, numVHeads: 32, headKDim: 128, headVDim: 128, convKernel: 4 }, // config linear_* 필드
    numExperts: 256,
    expertsPerToken: 8,
    experts: { count: 256, used: 8, width: 512, others: 1939796608 }, maxContext: 262144,
    benchmarks: null, // 카드 벤치표에 GPQA Diamond·MMLU-Pro·SWE-Bench Verified 귀속 표기 없음
    ggufFileSource: { parameters: { BF16: 35107181936 }, config: { num_hidden_layers: 40, hidden_size: 2048, moe_intermediate_size: 512, num_experts: 256, num_attention_heads: 16, num_key_value_heads: 2, head_dim: 256, vocab_size: 248320, tie_word_embeddings: false } }, // nex-agi/Nex-N2.5-mini@8742028
    desc: 'MoE · 35.1B(비전 인코더 포함) · 256 experts(top-8) · 풀어텐션 10/40(DeltaNet 30) · 최대 256K · Apache 2.0',
  },
  {
    // 396,802,360,816 = HF API safetensors 논리 파라미터 합(BF16 10,255,304,176 + F8_E4M3 386,547,056,640).
    // 핀 리비전은 FP8 블록 양자화 배포본이지만 판정 입력은 사용자가 고르는 양자화라 행은 논리 수만 갖는다
    // (GLM-5.3 · Hy3-FP8 관례). F8 텐서 수는 config 손계산과 정확 일치: 60 × 512 × 3 × 4096 × 1024.
    // index total_size 407,104,850,912 B 와의 차이는 FP8 블록 스케일 텐서(파라미터 아님)로 설명된다.
    // https://huggingface.co/nex-agi/Nex-N2.5-Pro/blob/0f389abfca976dcbab5c7638268d01cfe8ace4fe/config.json
    name: 'Nex-N2.5-Pro', aliases: ['nex-agi/Nex-N2.5-Pro'],
    group: 'Nex',
    added: '2026-09-14',
    tags: ['moe', 'vlm'],
    totalParams: 396.802,
    officialParams: null, // 모델카드(@0f389ab) 총 파라미터 미공표(공식 X 글 "Pro (397B)"는 단일 출처·미검증) — 표시는 totalParams(실측)
    activeParams: null, // 모델카드 미공표
    layerCount: 60,
    fullAttnLayers: 15, // layer_types: full_attention 15 / linear_attention 45
    kvHeads: 2,
    kvHeadDim: 256,
    attnHeads: 32,
    hiddenSize: 4096,
    linearAttn: { layers: 45, numKHeads: 16, numVHeads: 64, headKDim: 128, headVDim: 128, convKernel: 4 },
    numExperts: 512,
    expertsPerToken: 10,
    experts: { count: 512, used: 10, width: 1024, others: 8782174976 }, maxContext: 262144,
    benchmarks: null,
    ggufFileSource: { parameters: { BF16: 10255304176, F8_E4M3: 386547056640 }, config: { num_hidden_layers: 60, hidden_size: 4096, moe_intermediate_size: 1024, num_experts: 512, num_attention_heads: 32, num_key_value_heads: 2, head_dim: 256, vocab_size: 248320, tie_word_embeddings: false } }, // nex-agi/Nex-N2.5-Pro@99842a1
    desc: 'MoE · 396.8B(FP8 배포·논리 파라미터) · 512 experts(top-10) · 풀어텐션 15/60(DeltaNet 45) · 최대 256K · Apache 2.0',
  },

  // ==========================================================================
  //  DeepSeek-V4 계열 (deepseek-ai, MIT) — 2026-10-18 추가(2.21.0). 8월 #40·#101에서 fail-closed로 닫았던 압축·희소 어텐션을
  //  compressedKv로 모델링한다(compressedKvBytes 주석 = 공식 추론 코드의 버퍼 목록). ⚠️ 배열 끝 append 고정(?m= 링크 보존).
  //  형상은 pinned config를 parseHfConfig가 읽은 값과 같다 — test/deepseek-v4.test.mjs가 카탈로그 행 == 즉석 파싱을 고정한다.
  //  totalParams = HF API safetensors.parameters(dtype별 논리 수) 합 — FP4 전문가(I8로 보고, 논리 수 = 손계산과 정확 일치)·FP8·BF16·F32.
  //   모델카드의 284B·1.6T·552B는 MTP·DSpark·Engram·비전 타워를 뺀 표기라 이보다 작다. 행은 체크포인트 전체(Nex·Qwen 3.8 관례).
  //  activeParams = 모델카드 표기(V4-Flash 13B · V4-Pro 49B · V4.1 decode 16B, prefill 8B) — 속도 근사용, 판정 비관여.
  //  벤치 미기입: GPQA Diamond·MMLU-Pro·SWE-bench Verified가 추론 모드별로만 공표돼 체크포인트 하나에 귀속되지 않는다(1017은 미공표).
  // ==========================================================================
  {
    // 763,205,315,794 = BF16 1,976,441,856 + F32 42,307,282 + F8_E4M3 204,015,223,296 + I8(FP4 전문가) 557,171,343,360.
    //   I8 = (40층 × 384 + DSpark 3층 × 128) 전문가 × 3 × 5120 × 2304 — 정확 일치. F8에 Engram 표 196.6B(384,006,168 + 384,016,682 행 × 256) 포함.
    // https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4.1-Flash-1017/revision/1bae0e1088993b9b82de08f59de5be5a34e42170
    // https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/config.json
    // KV: 소스 4층(2·8·14 ratio 2, 20 ratio 1)만 캐시 — 512·128 차원 → 토큰당 1,600원소(FP4면 공식 890B/tok과 정확 일치).
    name: 'DeepSeek-V4.1-Flash-1017', group: 'DeepSeek', added: '2026-10-18', tags: ['moe', 'vlm'],
    // 공식 HF ID는 이 고정 리비전 행으로 해석한다(2.21.1) — CLI·REST·MCP·배지가 같은 답을 네트워크 없이 낸다. V4.1-Flash(@314113f)는
    // config.json이 바이트 동일하고 safetensors 논리 수(dtype별)도 같아 메모리 판정이 같다. 파생·미러 레포는 별칭이 아니라 HF 즉석 파싱으로 간다.
    aliases: ['deepseek-ai/DeepSeek-V4.1-Flash-1017', 'deepseek-ai/DeepSeek-V4.1-Flash', 'DeepSeek-V4.1-Flash'],
    separateOutput: true, totalParams: 763.2, activeParams: 16, layerCount: 40, kvHeads: 1, kvHeadDim: 512, attnHeads: 64, hiddenSize: 5120,
    officialParams: 552, // DeepSeek 공식 표기는 백본 552B(Engram 196B 별도 표기, 공식 합계 없음 · 저장 763.2B = 백본+Engram+비전·MTP) — V4.1-Flash 카드 "552B backbone parameters"·표 # Backbone Params 552B — https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md · 1017 카드 = 그 minor update: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/README.md
    numExperts: 384, expertsPerToken: 6, mtpLayerCount: 3, maxContext: 1048576, benchmarks: null,
    compressedKv: {
      family: 'deepseek_v41', windowSize: 128, windowLayers: 43, headDim: 512,
      caches: [
        { ratio: 1, dim: 512, layers: 1 }, { ratio: 1, dim: 128, layers: 1 },
        { ratio: 2, dim: 512, layers: 3 }, { ratio: 2, dim: 128, layers: 3 },
      ],
      stateBytes: 24576, tokenStateBytes: 8, workspaceBytes: 536870912, kvLayers: 4, oGroups: 8, indexHeads: 32,
      vocabSize: 129280, routedExperts: [384, 128], // 본체 384 · DSpark 초안 블록 128
    },
    engramParams: 196.6138496, // (384,006,168 + 384,016,682) 행 × 256 — FP8 저장, ENGRAM_MIN_BPW 하한으로 센다
    // 위 I8 = FP4 전문가 — 출시 크기(4.25 bit) 위로 세지 않는다(FP4_STORAGE_BPW). 바이트 확인: I8 × 4.25/8 + BF16×2 + F32×4 + F8×1
    //   + Engram E8M0 스케일(196.6138496e9 / 32) = 510,278,795,096 B vs 샤드 합 510,296,708,312 B(차 17.9 MB = 헤더·FP8 블록 스케일).
    //   공개 GGUF unsloth/DeepSeek-V4.1-Flash-1017-GGUF@60ad365(2026-10-23 조회): UD-Q4_K_XL 500,707,576,573 · UD-Q8_K_XL 508,376,763,197
    //   (+ DSpark Q8_0 7,976,914,240 · mmproj BF16 972,208,288 별도 파일) — FP4 전문가를 그대로 둔다. UD-IQ1_S 232,979,608,475는 다시 양자화한 빌드.
    //   같은 이름 단계 파일 mrfakename/DeepSeek-V4.1-Flash-1017-GGUF@1df54e7(2026-10-23 조회) Q4_K_M 444,737,572,416 · Q8_0 507,954,227,008도
    //   출시본보다 작다 — 4.25 bit 위 단계는 출시본(fp4ReleaseBytes) 아래로 세지 않는다(fp4ReleaseFloorBytes).
    nativeFp4Params: 557.17134336,
    fp4ReleaseBytes: 510296708312, // 출시 safetensors 샤드 합
    desc: 'MoE · 763.2B(Engram 196.6B·비전·DSpark 포함) / 16B active · 384 experts(top-6) · CSA2 KV 공유(소스 4/40층) · 최대 1M · MIT',
  },
  {
    // 290,944,616,402 = BF16 1,415,259,264 + I64 2,327,040 + F32 36,168,018 + F8_E4M3 6,023,020,544 + I8(FP4 전문가) 283,467,841,536.
    // https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4-Flash/revision/60d8d70770c6776ff598c94bb586a859a38244f1
    // https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json
    // KV: CSA(ratio 4) 21층 512 + 인덱서 128 · HCA(ratio 128) 20층 512 · 앞 2층은 창만 → 토큰당 3,440원소.
    // nativeFp4Params = I8(FP4 전문가). I8 × 4.25/8 + 나머지 dtype 바이트 = 159,609,118,280 B vs 샤드 합 159,617,149,040 B(차 8.0 MB).
    //   공개 GGUF unsloth/DeepSeek-V4-Flash-GGUF@e3aa0d6(2026-10-23 조회): UD-Q4_K_XL 155,095,240,320 · UD-Q8_K_XL 161,869,614,720 B
    //   (bartowski/DeepSeek-V4-Flash-GGUF@f9815d7 MXFP4 156,004,658,464 · bullerwins/DeepSeek-V4-Flash-GGUF@2be25f6 Q8_0 156,378,344,544 — 출시본보다
    //   작다) — 출시본이 하한이다(fp4ReleaseFloorBytes). teamblobfish/DeepSeek-V4-Flash-GGUF@b281094 Q8_0 302,267,624,448은 FP4 전문가를
    //   Q8_0으로 다시 편 빌드라 기준이 아니다(FP4_STORAGE_BPW 주석).
    name: 'DeepSeek-V4-Flash', group: 'DeepSeek', added: '2026-10-18', tags: ['moe'],
    aliases: ['deepseek-ai/DeepSeek-V4-Flash'],
    separateOutput: true, totalParams: 290.9, activeParams: 13, layerCount: 43, kvHeads: 1, kvHeadDim: 512, attnHeads: 64, hiddenSize: 4096,
    officialParams: 284, // 모델카드 "284B parameters (13B activated)" — https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/README.md · V4.1-Flash 카드 표도 284B
    promptBuffer: { minMiB: 346, baseMiB: 154, bytesPerCell: 1288 }, numExperts: 256, expertsPerToken: 6, mtpLayerCount: 1, experts: { count: 256, used: 6, width: 2048, others: 6779646039 }, maxContext: 1048576, benchmarks: null,
    nativeFp4Params: 283.467841536, // 44층(본체 43 + MTP 1) × 256 × 3 × 4096 × 2048
    fp4ReleaseBytes: 159617149040, // 출시 safetensors 샤드 합
    compressedKv: {
      family: 'deepseek_v4', windowSize: 128, windowLayers: 44, headDim: 512,
      caches: [{ ratio: 4, dim: 512, layers: 21 }, { ratio: 4, dim: 128, layers: 21 }, { ratio: 128, dim: 512, layers: 20 }],
      stateBytes: 12206080, tokenStateBytes: 0, workspaceBytes: 536870912, kvLayers: 41, oGroups: 8, indexHeads: 64,
      vocabSize: 129280, routedExperts: [256],
    },
    desc: 'MoE · 290.9B(MTP 포함) / 13B active · 256 experts(top-6) · CSA 21 + HCA 20층(창 128) · 최대 1M · MIT',
  },
  {
    // 1,598,839,674,782 = BF16 2,816,899,328 + I64 2,327,040 + F32 87,776,414 + F8_E4M3 23,169,335,296 + I8(FP4 전문가) 1,572,763,336,704.
    // https://huggingface.co/api/models/deepseek-ai/DeepSeek-V4-Pro/revision/b5968e9190ef611bbf34a7229255be88a0e937c1
    // https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/config.json
    // KV: CSA 30층 + HCA 31층(앞 2층 포함) → 토큰당 4,924원소.
    // nativeFp4Params = I8(FP4 전문가). I8 × 4.25/8 + 나머지 dtype 바이트 = 864,703,378,552 B vs 샤드 합 864,721,029,744 B(차 17.7 MB).
    //   공개 GGUF는 후속 체크포인트 빌드만 있다: unsloth/DeepSeek-V4-Pro-0813-GGUF@6d05361 UD-Q4_K_XL 849,683,927,055 · UD-Q8_K_XL 873,445,601,295 B.
    //   같은 이름 단계 파일(2026-10-23 조회)은 FP4 전문가를 다시 편 빌드뿐이라 기준이 아니다: DevQuasar/deepseek-ai.DeepSeek-V4-Pro-GGUF@eba2672
    //   Q4_K_M 950,879,579,072 · Q5_K_M 1,115,575,760,000 · batiai/DeepSeek-V4-Pro-GGUF@1906527 Q4_K_M 951,215,373,728 ·
    //   teamblobfish/DeepSeek-V4-Pro-GGUF@4c14720 Q8_0 1,671,820,586,208.
    name: 'DeepSeek-V4-Pro', group: 'DeepSeek', added: '2026-10-18', tags: ['moe'],
    aliases: ['deepseek-ai/DeepSeek-V4-Pro'],
    separateOutput: true, totalParams: 1598.8, activeParams: 49, layerCount: 61, kvHeads: 1, kvHeadDim: 512, attnHeads: 128, hiddenSize: 7168,
    officialParams: 1600, // 모델카드 "1.6T parameters (49B activated)" — https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/README.md · V4.1-Flash 카드 표도 1.6T
    promptBuffer: { minMiB: 517, baseMiB: 347, bytesPerCell: 1288 }, numExperts: 384, expertsPerToken: 6, mtpLayerCount: 1, experts: { count: 384, used: 6, width: 3072, others: 24676663651 }, maxContext: 1048576, benchmarks: null,
    nativeFp4Params: 1572.763336704,
    fp4ReleaseBytes: 864721029744, // 출시 safetensors 샤드 합
    compressedKv: {
      family: 'deepseek_v4', windowSize: 128, windowLayers: 62, headDim: 512,
      caches: [{ ratio: 4, dim: 512, layers: 30 }, { ratio: 4, dim: 128, layers: 30 }, { ratio: 128, dim: 512, layers: 31 }],
      stateBytes: 18710528, tokenStateBytes: 0, workspaceBytes: 536870912, kvLayers: 61, oGroups: 16, indexHeads: 64,
      vocabSize: 129280, routedExperts: [384],
    },
    desc: 'MoE · 1.6T(MTP 포함) / 49B active · 384 experts(top-6) · CSA 30 + HCA 31층(창 128) · 최대 1M · MIT',
  },

  // ==========================================================================
  //  Muse Spark Open (Meta Superintelligence Labs, Muse Model License) — 2026-10-15 공개, 2026-10-18 추가(2.21.0).
  //  표준 GQA(128 Q / 16 KV × 64) + 슬라이딩 2048 46층 · 전체 16층(1:3 반복, 전체 층은 NoPE) — 기존 슬라이딩 경로 그대로(신규 수학 없음).
  //   https://github.com/huggingface/transformers/blob/487dcfa6ab1c294ce2695005108fdf19a63363eb/src/transformers/models/muse_spark/modeling_muse_spark.py
  //  원본 meta-models/Muse-Spark-Open-816B-A42B(@0fb02478b02565b2ce7fc57e6051c91172774ac9)는 gated라 config를 직접 못 받는다.
  //  공개 미러 unsloth/Muse-Spark-Open-816B-A42B(@49cade7b0c6ed297f0434229ac67eea5f9ae1220)의 config.json은 HF API가 보고하는
  //  원본의 git blob e6df3a846ebfcb0d55c350c1e79e7886c65b7399와 같은 blob이다(바이트 동일 — README 말고 78개 중 77개 파일 동일).
  //   https://huggingface.co/api/models/meta-models/Muse-Spark-Open-816B-A42B?blobs=true
  //   https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B/blob/49cade7b0c6ed297f0434229ac67eea5f9ae1220/config.json
  //  원본 HF ID는 gated라 CLI의 HF 경로가 401로 끝난다 — 그래서 원본 ID를 별칭으로 둬 이 행으로 해석되게 한다.
  //  totalParams 822.0 = safetensors BF16 821,906,490,368 + F32 130,039,296(비전 50층·오디오 타워 포함) — 카드 816B는 텍스트 본체.
  //  activeParams 42 = 모델카드 "816B total / 42B active". 벤치 미기입: 원본 README가 gated라 미러 사본으로만 확인된다.
  // ==========================================================================
  {
    name: 'Muse Spark Open', group: 'Muse', added: '2026-10-18', tags: ['moe', 'vlm'],
    aliases: ['Muse-Spark-Open-816B-A42B', 'meta-models/Muse-Spark-Open-816B-A42B'],
    totalParams: 822.0, activeParams: 42, layerCount: 62, kvHeads: 16, kvHeadDim: 64, attnHeads: 128, hiddenSize: 8192, vocabSize: 202048,
    officialParams: 816, // 모델카드 "816B total / 42B active"(원본 gated, 미러 사본) — https://huggingface.co/unsloth/Muse-Spark-Open-816B-A42B/blob/49cade7b0c6ed297f0434229ac67eea5f9ae1220/README.md · 공식 레포 ID …-816B-A42B
    numExperts: 256, expertsPerToken: 8, experts: { count: 256, used: 8, width: 2048, others: 19472481536 }, maxContext: 1048576,
    slidingWindow: 2048, slidingPattern: '23:8', globalAttnLayers: 16, // layer_types: sliding 46 : full 16
    benchmarks: null,
    ggufFileSource: { parameters: { BF16: 821906490368, F32: 130039296 }, config: { num_hidden_layers: 62, hidden_size: 8192, intermediate_size: 16384, moe_intermediate_size: 4096, num_local_experts: 256, num_attention_heads: 128, num_key_value_heads: 16, head_dim: 64, vocab_size: 202048, tie_word_embeddings: false } }, // meta-models/Muse-Spark-Open-816B-A42B@a604fa7 — config는 원본과 바이트가 같은 unsloth 미러
    desc: 'MoE · 822B(비전·오디오 포함) / 42B active · 256 experts(top-8) · GQA 128/16 · 슬라이딩 2048(full 16/62) · 최대 1M',
  },
  // ==========================================================================
  //  Spark-X2.6-4B (XHToken) — 2026-10-19 공개, Day-0 #173(지시형)·#172(Base). 신규 수학 없음: Spark-X2.5-4B와 구조가 바이트 단위로 같다.
  //  1차 출처(지시형 pinned 66e3ae7bee54e0a523d692cb8ef841f35409807b · Base pinned e1bd659ae2b1c2263b2fc2544485976c1b516115):
  //   config.json  https://huggingface.co/XHToken/Spark-X2.6-4B/blob/66e3ae7bee54e0a523d692cb8ef841f35409807b/config.json
  //   modeling     https://huggingface.co/XHToken/Spark-X2.6-4B/blob/66e3ae7bee54e0a523d692cb8ef841f35409807b/modeling_spark.py
  //   index        https://huggingface.co/XHToken/Spark-X2.6-4B/blob/66e3ae7bee54e0a523d692cb8ef841f35409807b/model.safetensors.index.json
  //   HF API       https://huggingface.co/api/models/XHToken/Spark-X2.6-4B/revision/66e3ae7bee54e0a523d692cb8ef841f35409807b
  //  X2.5@5e10fcc · X2.6@66e3ae7 · X2.6-Base@e1bd659 세 리비전에서 config.json(sha256 767161ec…)과 modeling_spark.py(sha256 9cf0d1ad…)가
  //  바이트 동일하고, index total_size 8,224,158,720 · total_parameters 4,112,079,360 · HF API safetensors BF16 4,112,079,360도 같다
  //  → 아래 구조 값과 ggufFileSource는 Spark-X2.5-4B 행과 같다(손계산은 그 행 주석). Base는 같은 텐서 목록이라 별칭으로 이 행에 붙인다.
  //  라이선스 Apache-2.0(모델카드). 벤치 미기입(X2.5와 같은 이유).
  // ==========================================================================
  {
    name: 'Spark-X2.6-4B', onlySize: true,
    group: 'Spark',
    added: '2026-10-27',
    tags: ['dense'],
    aliases: ['XHToken/Spark-X2.6-4B', 'Spark-X2.6-4B-Base', 'XHToken/Spark-X2.6-4B-Base'],
    officialParams: null, // The model card gives the 4B class name without a separate parameter count.
    totalParams: 4.112, // 4,112,079,360
    activeParams: 4.112,
    layerCount: 36,
    globalAttnLayers: 9,
    slidingWindow: 512,
    slidingPattern: '3:1',
    kvHeads: 4,
    kvHeadDim: 256,
    attnHeads: 16,
    hiddenSize: 2560,
    maxContext: 1048576,
    benchmarks: null,
    ggufFileSource: { parameters: { BF16: 4112079360 }, config: { num_hidden_layers: 36, hidden_size: 2560, intermediate_size: 10240, num_attention_heads: 16, num_key_value_heads: 4, head_dim: 256, vocab_size: 131072, tie_word_embeddings: true } }, // XHToken/Spark-X2.6-4B@66e3ae7
    desc: 'Dense · 4.1B · 36레이어 · GQA(16/4, head_dim 256) · 슬라이딩512(3:1, full 9/36) · 최대 1M · Apache 2.0',
  },
  // https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B/blob/28902cbfd9f4e0347d6c853aa1301f5d559b2fc0/config.json
  // https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B/blob/28902cbfd9f4e0347d6c853aa1301f5d559b2fc0/README.md
  {
    name: 'Aion-1.0-Instruct-2.3B', group: 'Aion', added: '2026-11-28', tags: ['dense'], aliases: ['microsoft/Aion-1.0-Instruct-2.3B'], officialParams: 2.3,
    totalParams: 2.288831488, activeParams: null, layerCount: 28, kvHeads: 8, kvHeadDim: 128, attnHeads: 24, hiddenSize: 2048,
    maxContext: 32768, globalAttnLayers: 7, slidingWindow: 2048, slidingPattern: '3:1',
    benchmarks: null, desc: 'Dense · 7 full / 21 sliding (2048) · 32K',
    ggufFileSource: { parameters: { BF16: 2288831488 }, config: { num_hidden_layers: 28, hidden_size: 2048, intermediate_size: 8192, num_attention_heads: 24, num_key_value_heads: 8, head_dim: 128, vocab_size: 200029, tie_word_embeddings: true } },
  },
  // https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking/blob/92ddae9fc7665e9f801d141d2e5a6b2caf2460c4/config.json
  // https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking/blob/92ddae9fc7665e9f801d141d2e5a6b2caf2460c4/README.md
  {
    name: 'Mellum2.1-12B-A2.5B-Thinking', group: 'Mellum', added: '2026-11-28', tags: ['moe'], aliases: ['JetBrains/Mellum2.1-12B-A2.5B-Thinking'], officialParams: 12,
    totalParams: 12.149923072, activeParams: 2.5, layerCount: 28, kvHeads: 4, kvHeadDim: 128, attnHeads: 32, hiddenSize: 2304,
    experts: { count: 64, used: 8, width: 896, others: 825302272 }, maxContext: 131072, numExperts: 64, expertsPerToken: 8, globalAttnLayers: 7, slidingWindow: 1024, slidingPattern: '3:1',
    benchmarks: null, desc: 'MoE · 64 experts (top-8) · 7 full / 21 sliding (1024) · 128K',
    ggufFileSource: { parameters: { BF16: 12149923072 }, config: { num_hidden_layers: 28, hidden_size: 2304, intermediate_size: 7168, moe_intermediate_size: 896, num_experts: 64, num_attention_heads: 32, num_key_value_heads: 4, head_dim: 128, vocab_size: 98304, tie_word_embeddings: false } },
  },
  // https://huggingface.co/RecursiveSI/flint/blob/2a247be0c0aec895ccb0ac7ca92229ec6df37288/config.json
  // https://huggingface.co/RecursiveSI/flint/blob/2a247be0c0aec895ccb0ac7ca92229ec6df37288/README.md
  {
    name: 'Flint', group: 'Flint', added: '2026-11-28', tags: ['moe'], aliases: ['RecursiveSI/flint'], officialParams: 39.8,
    totalParams: 39.785287456, activeParams: 2.5, layerCount: 49, kvHeads: 4, kvHeadDim: 128, attnHeads: 32, hiddenSize: 2048,
    experts: { count: 256, used: 6, width: 512, first: 2, others: 1628393248 }, maxContext: 262144, numExperts: 256, expertsPerToken: 6, globalAttnLayers: 14, slidingWindow: 513, slidingPattern: '5:2',
    benchmarks: null, desc: 'MoE · 256 routed experts (top-6) + shared expert · 14 full / 35 sliding (513) · 256K',
    ggufFileSource: { parameters: { BF16: 39785287456 }, config: { num_hidden_layers: 49, hidden_size: 2048, intermediate_size: 6144, moe_intermediate_size: 512, num_experts: 256, num_attention_heads: 32, num_key_value_heads: 4, head_dim: 128, vocab_size: 150144, tie_word_embeddings: false } },
  },
  // https://huggingface.co/sarvamai/sarvam-105b-1711-bf16/blob/a57c9d7a039433d097809c065ab6e71890950fd5/config.json
  // https://huggingface.co/sarvamai/sarvam-105b-1711-bf16/blob/a57c9d7a039433d097809c065ab6e71890950fd5/README.md
  {
    name: 'Sarvam-105B-1711-BF16', group: 'Sarvam', added: '2026-11-28', tags: ['moe'], aliases: ['sarvamai/sarvam-105b-1711-bf16'], officialParams: 105,
    totalParams: 106.031767424, activeParams: 10.3, layerCount: 32, kvHeads: 64, kvHeadDim: 192, attnHeads: 64, hiddenSize: 4096, vocabSize: 262144,
    experts: { count: 128, used: 8, width: 2048, first: 1, others: 5100035968 }, maxContext: 163840, numExperts: 128, expertsPerToken: 8, mlaKvLoraRank: 512, mlaRopeDim: 64,
    ggufFileSource: { parameters: { BF16: 106031763456, F32: 3968 }, config: { num_hidden_layers: 32, hidden_size: 4096, intermediate_size: 16384, moe_intermediate_size: 2048, num_experts: 128, num_attention_heads: 64, head_dim: 576, vocab_size: 262144, tie_word_embeddings: false } }, // sarvamai/sarvam-105b-1711-bf16@1ae81d3
    benchmarks: null, desc: 'MoE · BF16 source with compressed MLA (512+64) · excludes optional DSpark draft · 160K',
  },
  // ==========================================================================
  //  2026-12-29 추가 7종 (2.24.0). 배열 끝 append 고정(?m= 링크 보존), 표시 순서는 MODEL_GROUP_ORDER.
  //  totalParams = HF safetensors 헤더의 dtype별 논리 수 합(비전·MTP 포함) · 리비전 고정. 벤치 미기입(엔진 원칙).
  //  공개 GGUF는 PUBLIC_GGUF, config는 test/fixtures/december-2026-model-configs.json.
  // ==========================================================================
  // Qwen4-35B-A3B — Gated DeltaNet 30층 + Qwen Sparse Attention 10층 + 입력층 n-gram 표(PLE).
  // https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json
  // https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md
  //   ("35B with 3B activated, plus 20B n-gram embedding and 2B MTP")
  // indexerKeyDim: 희소 어텐션이 고를 블록을 찾는 색인 K — 헤드 1개 × 128. llama.cpp는 원본 K와 묶음(4토큰) K를 둘 다 토큰 자리마다 잡는다
  //   (2 × 128 = 256원소/토큰/층). transformers는 묶음 K만 둔다(1/4) → 큰 쪽으로 센다.
  // pleParams: per_layer_token_embd = 128 × 160,003,584(GGUF 헤더) — 층 2에서만 읽는 bigram·trigram 표.
  // recurrentStateBytes: 그 표 뒤 conv(kernel 4)의 과거 3스텝 × ngram 3 × 잔차 가지 4(hc_count) × 2048 × F32 = 294,912 B(llama-hparams.cpp ple_conv_state).
  {
    name: 'Qwen4-35B-A3B', group: 'Qwen4', added: '2026-12-29', tags: ['moe', 'vlm'], aliases: ['Qwen/Qwen4-35B-A3B'], officialParams: 35,
    totalParams: 56.823261843, activeParams: 3, layerCount: 40, fullAttnLayers: 10, kvHeads: 2, kvHeadDim: 256, attnHeads: 16, hiddenSize: 2048,
    linearAttn: { layers: 30, numKHeads: 16, numVHeads: 32, headKDim: 128, headVDim: 128, convKernel: 4 },
    indexerKeyDim: 256, recurrentStateBytes: 294912, pleParams: 20.480458752, pleKind: 'ngram', pleOffloadVerified: true,
    promptBuffer: { baseMiB: 55, bytesPerCell: 1954 }, numExperts: 256, expertsPerToken: 8, mtpLayerCount: 1, experts: { count: 256, used: 8, width: 512, others: 2316792960 }, maxContext: 1048576,
    benchmarks: null, desc: 'MoE · 56.8B(본체 35B + n-gram 표 20.5B·MTP·비전) / 3B active · 풀어텐션 10/40(색인 K 포함) · 최대 1M · Apache 2.0',
    ggufFileSource: { parameters: { BF16: 56823261808, I64: 35 }, config: { num_hidden_layers: 40, hidden_size: 2048, moe_intermediate_size: 512, num_experts: 256, num_attention_heads: 16, num_key_value_heads: 2, head_dim: 256, vocab_size: 248320, tie_word_embeddings: false } },
  },
  // Muse-Glimmer-1.5-30B — 표준 GQA + 슬라이딩 2048(3:1). layer_rope_theta 0 = NoPE(위치 인코딩만), KV 치수 불변.
  // https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/config.json
  // https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/README.md
  {
    name: 'Muse-Glimmer-1.5-30B', group: 'Muse', added: '2026-12-29', tags: ['dense', 'vlm'], aliases: ['meta-models/Muse-Glimmer-1.5-30B'], officialParams: 29.6,
    totalParams: 29.776626688, activeParams: null, layerCount: 52, kvHeads: 2, kvHeadDim: 128, attnHeads: 32, hiddenSize: 6656,
    maxContext: 1048576, globalAttnLayers: 13, slidingWindow: 2048, slidingPattern: '3:1',
    benchmarks: null, desc: 'Dense · 29.8B(비전 포함) · 13 full / 39 sliding(2048) · KV 헤드 2 · 최대 1M · Apache 2.0',
    ggufFileSource: { parameters: { BF16: 29776626688 }, config: { num_hidden_layers: 52, hidden_size: 6656, intermediate_size: 19968, num_attention_heads: 32, num_key_value_heads: 2, head_dim: 128, vocab_size: 202048, tie_word_embeddings: false } },
  },
  // DeepSeek-V4.1-Flash-1214 — config.json이 1017 행과 같고 dtype별 논리 수(BF16·F32·F8_E4M3·I8)도 정확히 같다 → 구조 값은 그 행의 손계산 그대로.
  // https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json
  // https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/README.md
  // 공개 GGUF unsloth/DeepSeek-V4.1-Flash-1214-GGUF@d84dcdef7b153330554f89c54070152486b12b8f: Q8_0 514,520,947,494 B · BF16 698,846,431,494 B
  {
    name: 'DeepSeek-V4.1-Flash-1214', group: 'DeepSeek', added: '2026-12-29', tags: ['moe', 'vlm'], aliases: ['deepseek-ai/DeepSeek-V4.1-Flash-1214'],
    officialParams: 552, // 1017 행과 같은 근거(V4.1-Flash 카드의 백본 552B) — 1214 카드는 수를 다시 적지 않는다
    separateOutput: true, totalParams: 763.2, activeParams: 16, layerCount: 40, kvHeads: 1, kvHeadDim: 512, attnHeads: 64, hiddenSize: 5120,
    numExperts: 384, expertsPerToken: 6, mtpLayerCount: 3, maxContext: 1048576, benchmarks: null,
    compressedKv: {
      family: 'deepseek_v41', windowSize: 128, windowLayers: 43, headDim: 512,
      caches: [
        { ratio: 1, dim: 512, layers: 1 }, { ratio: 1, dim: 128, layers: 1 },
        { ratio: 2, dim: 512, layers: 3 }, { ratio: 2, dim: 128, layers: 3 },
      ],
      stateBytes: 24576, tokenStateBytes: 8, workspaceBytes: 536870912, kvLayers: 4, oGroups: 8, indexHeads: 32,
      vocabSize: 129280, routedExperts: [384, 128],
    },
    engramParams: 196.6138496, nativeFp4Params: 557.17134336,
    fp4ReleaseBytes: 510296712944, // 출시 safetensors 샤드 합
    desc: 'MoE · 763.2B(Engram 196.6B·비전·DSpark 포함) / 16B active · 384 experts(top-6) · CSA2 KV 공유(소스 4/40층) · 최대 1M · MIT',
  },
  // MiniCPM5-15B-A2.5B — 전 층 표준 GQA. use_gated_attention은 어텐션 *출력* 게이트라 KV 불변, 첫 층만 dense.
  // https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/blob/060a32668a2363f99451509bac436c103e7c5268/config.json
  // https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/blob/060a32668a2363f99451509bac436c103e7c5268/README.md
  {
    name: 'MiniCPM5-15B-A2.5B', group: 'MiniCPM', added: '2026-12-29', tags: ['moe'], aliases: ['openbmb/MiniCPM5-15B-A2.5B'], officialParams: 15,
    totalParams: 15.00255664, activeParams: 2.5, layerCount: 28, kvHeads: 2, kvHeadDim: 128, attnHeads: 32, hiddenSize: 2048,
    experts: { count: 160, used: 16, width: 512, first: 1, others: 1145624800 }, maxContext: 524288, numExperts: 160, expertsPerToken: 16,
    benchmarks: null, desc: 'MoE · 15B / 2.5B active · 160 experts(top-16) · KV 헤드 2 · 최대 512K · Apache 2.0',
    ggufFileSource: { parameters: { BF16: 15002552320, F32: 4320 }, config: { num_hidden_layers: 28, hidden_size: 2048, intermediate_size: 8192, moe_intermediate_size: 512, n_routed_experts: 160, num_attention_heads: 32, num_key_value_heads: 2, head_dim: 128, vocab_size: 130560, tie_word_embeddings: false } },
  },
  // Nanbeige4.3-3B — 가중치 22층을 두 번 돈다(num_loops 2). 두 구현 모두 바퀴마다 자기 KV를 둔다 → layerCount = KV를 갖는 층 22 × 2 = 44.
  //   가중치는 22층 그대로다(safetensors 수). 카드는 "3B non-embedding"만 적어 전체 수의 공식 표기가 없다.
  // https://huggingface.co/Nanbeige/Nanbeige4.3-3B/blob/1839e48bbb22c1991b1b7ff53122a26d981fc82d/config.json
  // https://huggingface.co/Nanbeige/Nanbeige4.3-3B/blob/1839e48bbb22c1991b1b7ff53122a26d981fc82d/modeling_nanbeige.py
  {
    name: 'Nanbeige4.3-3B', group: 'Nanbeige', added: '2026-12-29', tags: ['dense'], aliases: ['Nanbeige/Nanbeige4.3-3B'], officialParams: null,
    totalParams: 4.169800704, activeParams: null, layerCount: 44, layerLoops: 2, kvHeads: 8, kvHeadDim: 128, attnHeads: 48, hiddenSize: 3072,
    maxContext: 524288,
    benchmarks: null, desc: 'Dense · 4.2B(임베딩 포함) · 22층 × 2바퀴(KV는 44층분) · 최대 512K · Apache 2.0',
    ggufFileSource: { parameters: { BF16: 4169800704 }, config: { num_hidden_layers: 22, hidden_size: 3072, intermediate_size: 10752, num_attention_heads: 48, num_key_value_heads: 8, head_dim: 128, vocab_size: 166144, tie_word_embeddings: false } },
  },
  // Flint v1.1 — config.json과 텐서 목록이 Flint 행과 같다(새로 학습한 가중치) → 구조 값을 함께 쓴다.
  // https://huggingface.co/RecursiveSI/flint-v1.1/blob/db1fdc0fbffecf3b1df4fa2b0d44b75e5237e469/config.json
  // https://huggingface.co/RecursiveSI/flint-v1.1/blob/db1fdc0fbffecf3b1df4fa2b0d44b75e5237e469/README.md
  {
    name: 'Flint v1.1', group: 'Flint', added: '2026-12-29', tags: ['moe'], aliases: ['RecursiveSI/flint-v1.1'], officialParams: 39.8,
    totalParams: 39.785287456, activeParams: 2.5, layerCount: 49, kvHeads: 4, kvHeadDim: 128, attnHeads: 32, hiddenSize: 2048,
    experts: { count: 256, used: 6, width: 512, first: 2, others: 1628393248 }, maxContext: 262144, numExperts: 256, expertsPerToken: 6, globalAttnLayers: 14, slidingWindow: 513, slidingPattern: '5:2',
    benchmarks: null, desc: 'MoE · 256 routed experts (top-6) + shared expert · 14 full / 35 sliding (513) · 256K',
    ggufFileSource: { parameters: { BF16: 39785287456 }, config: { num_hidden_layers: 49, hidden_size: 2048, intermediate_size: 6144, moe_intermediate_size: 512, num_experts: 256, num_attention_heads: 32, num_key_value_heads: 4, head_dim: 128, vocab_size: 150144, tie_word_embeddings: false } },
  },
  // Nemotron-Cascade-3-30B-A3B — 52블록 = 어텐션 6 + Mamba2 23 + MoE 23(hybrid_override_pattern의 * · M · E).
  // recurrentStateBytes(llama.cpp F32): 23 × ((conv 4 − 1) × (4096 + 2 × 8 × 128) + 128 × 4096) × 4 = 49,930,240 B — 문맥 길이와 무관.
  // https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/config.json
  // https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/README.md
  {
    name: 'Nemotron-Cascade-3-30B-A3B', group: 'Nemotron', added: '2026-12-29', tags: ['moe'],
    aliases: ['nvidia/Nemotron-Labs-Cascade-3-30B-A3B', 'Nemotron-Labs-Cascade-3-30B-A3B'], officialParams: 30,
    totalParams: 31.577940288, activeParams: 3, layerCount: 52, fullAttnLayers: 6, recurrentStateBytes: 49930240,
    kvHeads: 2, kvHeadDim: 128, attnHeads: 32, hiddenSize: 2688, experts: { count: 128, used: 6, width: 1856, parts: 2, at: [1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51], others: 1850810688 }, maxContext: 1048576, numExperts: 128, expertsPerToken: 6,
    benchmarks: null, desc: 'MoE · 31.6B / 3B active · 어텐션 6 + Mamba2 23 + MoE 23블록 · 최대 1M · OpenMDW 1.1',
    ggufFileSource: { parameters: { BF16: 31577937344, F32: 2944 }, config: { num_hidden_layers: 52, hidden_size: 2688, intermediate_size: 1856, moe_intermediate_size: 1856, n_routed_experts: 128, num_attention_heads: 32, num_key_value_heads: 2, head_dim: 128, vocab_size: 131072, tie_word_embeddings: false } },
  },
  // ==========================================================================
  //  2026-12-31 추가 6종 (2.26.0). 배열 끝 append 고정(?m= 링크 보존), 표시 순서는 MODEL_GROUP_ORDER.
  //  totalParams = HF safetensors 헤더의 논리 수 합(비전·초안 블록·표 포함) · 리비전 고정. 벤치 미기입(엔진 원칙).
  //  캐시·계산 버퍼는 공식 llama.cpp b13845가 같은 GGUF 머리글로 스스로 계산한 값과 같다(test/fixtures/llamacpp-memory-2026-12-31.json).
  //  experts.others = 전문가 층을 모두 RAM에 둘 때 카드에 남는 파라미터(본체 − 전문가 − 표 − 토큰 임베딩) · GGUF 머리글의 텐서 합.
  // ==========================================================================
  // GLM-5.4 — GLM-5.3과 같은 78층 + 가운데 28층을 한 번 더 돈다(loop_cycles 2). 두 번째 바퀴는 창(128)만큼만 캐시를 더 둔다.
  //   "an extra loop only costs one sliding window of KV cache rather than a full context cache" — https://docs.z.ai/guides/llm/glm-5.4
  //   https://github.com/ggml-org/llama.cpp/blob/4a1463166047b40dcb533ef91d66d15a485e9f75/src/models/glm-dsa.cpp#L73-L98
  // https://huggingface.co/zai-org/GLM-5.4/blob/e123c583d8cea643b7fec941d9b4b925a4ca4c2b/config.json (indexer_types: full 21 · shared 57)
  // officialParams·활성 = 공식 GitHub 표 "744B-A40B" — https://github.com/zai-org/GLM-5/blob/main/README.md
  {
    name: 'GLM-5.4', group: 'GLM', added: '2026-12-31', tags: ['moe', 'mla'], aliases: ['zai-org/GLM-5.4', 'zai-org/GLM-5.4-BF16'], officialParams: 744,
    totalParams: 753.98586061, activeParams: 40, layerCount: 78, kvHeads: 64, kvHeadDim: 256, attnHeads: 64, hiddenSize: 6144, vocabSize: 154880,
    mlaKvLoraRank: 512, mlaRopeDim: 64, indexerKeyDim: 128, indexerLayers: 21, globalAttnLayers: 78, slidingAttnLayers: 28, slidingWindow: 128,
    promptBuffer: { baseMiB: 266, bytesPerCell: 5248 }, numExperts: 256, expertsPerToken: 8, mtpLayerCount: 1,
    experts: { count: 256, used: 8, width: 2048, first: 3, others: 17649718274 }, maxContext: 1048576, releasedBytes: 780238652828, // 8비트 32개마다 배율 1바이트가 더 있다 — https://huggingface.co/api/models/zai-org/GLM-5.4?blobs=true (2026-12-31)
    ggufFileSource: { parameters: { BF16: 2759649282, F8_E4M3: 751226191872, F32: 19456 }, config: { num_hidden_layers: 78, hidden_size: 6144, intermediate_size: 12288, moe_intermediate_size: 2048, n_routed_experts: 256, num_attention_heads: 64, num_key_value_heads: 64, vocab_size: 154880, tie_word_embeddings: false } }, // zai-org/GLM-5.4@76230be
    benchmarks: null, desc: 'MoE · MLA · 754B / 40B active · 256 experts(top-8) · 78층 중 28층을 두 번 돈다(두 번째는 창 128) · 최대 1M · GLM-5.4 License',
  },
  // Hy4.1-flash — 압축 어텐션 42층: 희소 12층(문맥 전체 + 색인 K) · 창 512짜리 30층. Engram 표 63.4B는 파일에서 필요한 줄만 읽는다.
  // https://huggingface.co/tencent/Hy4.1-flash/blob/e08355106a4203e212bc512c809912a28d2509ff/config.json
  // https://huggingface.co/tencent/Hy4.1-flash/blob/e08355106a4203e212bc512c809912a28d2509ff/README.md ("155.5B main, 63.5B Engram, 12B active")
  // indexerKeyDim 256: llama.cpp는 토큰마다 색인 값 128 + 게이트 128을 둔다(공식 코드는 네 토큰에 128 하나) —
  //   https://github.com/ggml-org/llama.cpp/blob/4a1463166047b40dcb533ef91d66d15a485e9f75/src/llama-kv-cache-dsa.cpp#L47-L56
  // 전문가는 폭을 반으로 줄인 자리에서 계산한다(ffn_routed_down 3,072 → 1,536): 텐서 1,536 × 1,536 × 512 셋 = hiddenSize 3,072 × 폭 768 셋과 같은 수다.
  {
    name: 'Hy4.1-flash', group: 'Hunyuan', added: '2026-12-31', tags: ['moe', 'mla', 'vlm'], aliases: ['tencent/Hy4.1-flash'], officialParams: 155.5,
    sameStructure: ['tencent/Hy4-flash'], // 앞 출시본: config에서 다른 것은 초안 층(dfly_*)뿐이고 총 파라미터는 220.251B(@2c4299ec)
    totalParams: 220.257630765, activeParams: 12, layerCount: 42, kvHeads: 32, kvHeadDim: 256, attnHeads: 32, hiddenSize: 3072, vocabSize: 120832,
    mlaKvLoraRank: 512, mlaRopeDim: 64, indexerKeyDim: 256, indexerLayers: 12, globalAttnLayers: 12, slidingAttnLayers: 30, slidingWindow: 512,
    promptBuffer: { baseMiB: 145, bytesPerCell: 3384 }, pleParams: 63.360615936, pleKind: 'ngram', pleOffloadVerified: true, numExperts: 512, expertsPerToken: 16,
    experts: { count: 512, used: 16, width: 768, first: 1, others: 6627517005 }, maxContext: 1048576,
    benchmarks: null, desc: 'MoE · MLA · 220.3B(본체 155.5B + Engram 표 63.4B·비전·초안) / 12B active · 희소 12층 + 창 512짜리 30층 · 최대 1M · Tencent Hy License',
    ggufFileSource: { parameters: { BF16: 220257630765 }, config: { num_hidden_layers: 42, hidden_size: 3072, intermediate_size: 13824, moe_intermediate_size: 1536, n_routed_experts: 512, num_attention_heads: 32, num_key_value_heads: 32, head_dim: 64, vocab_size: 120832, tie_word_embeddings: false } },
  },
  // Inkling 2 Mini — 가중치는 24층, 가운데 12층을 세 번 돈다 → 캐시를 갖는 층은 48(전체 8 · 창 1,024짜리 40).
  // recurrentStateBytes: 층마다 짧은 합성곱 넷의 지난 3스텝 = 6,656채널 × 3 × F32 × 48 = 3,833,856 B.
  // https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/config.json (loop_config 6·18·3)
  // https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/README.md ("The middle 12 layers run three times with shared weights")
  // https://github.com/ggml-org/llama.cpp/blob/4a1463166047b40dcb533ef91d66d15a485e9f75/src/models/inkling2-loop.cpp#L66
  // releasedBytes: 출시본부터 섞인 정밀도다(전문가 4비트 · 일부 8비트) — 본체 파일 하나, 따로 있는 초안 층 0.64 GB는 뺐다. https://huggingface.co/api/models/thinkingmachines/Inkling-2-Mini?blobs=true (2026-12-31)
  {
    name: 'Inkling 2 Mini', group: 'Inkling', added: '2026-12-31', tags: ['moe', 'vlm'], aliases: ['thinkingmachines/Inkling-2-Mini', 'unsloth/Inkling-2-Mini'], officialParams: 26.4,
    totalParams: 26.38864128, activeParams: 3.4, layerCount: 48, kvHeads: 8, kvHeadDim: 128, attnHeads: 24, hiddenSize: 2304, vocabSize: 201024,
    globalAttnLayers: 8, slidingAttnLayers: 40, slidingWindow: 1024, slidingPattern: '5:1', recurrentStateBytes: 3833856,
    promptBuffer: { minMiB: 792, baseMiB: 157, bytesPerCell: 3072 }, metalBiasTableBytes: 102400, numExperts: 128, expertsPerToken: 8,
    experts: { count: 128, used: 8, width: 1152, at: Array.from({ length: 24 }, (_, i) => i), others: 1146044928 }, maxContext: 1048576, releasedBytes: 19526019168,
    benchmarks: null, desc: 'MoE · 26.4B / 3.4B active · 24층을 48층처럼 돈다(캐시 전체 8 + 창 1,024짜리 40) · 최대 1M · Apache 2.0',
    ggufFileSource: { parameters: { BF16: 26388641280 }, config: { num_hidden_layers: 24, hidden_size: 2304, moe_intermediate_size: 1152, n_routed_experts: 128, num_attention_heads: 24, num_key_value_heads: 8, head_dim: 128, vocab_size: 201024, tie_word_embeddings: false } },
  },
  // NemoChonk Nano 95B — 희소 어텐션 8층(K·V 256 + 색인 K 128) + 선형 어텐션(GDP) 32층. 저장소에 config.json이 없고 params.json만 있다.
  // recurrentStateBytes(llama.cpp F32): 32 × ((conv 4 − 1) × (3,072 + 3 × 4,608) + 128 × 128 × 24) × 4 = 56,819,712 B.
  // https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/params.json
  // https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/README.md (95.2B / 6.7B active)
  // https://github.com/ggml-org/llama.cpp/blob/4a1463166047b40dcb533ef91d66d15a485e9f75/src/models/nemochonk.cpp#L188-L206
  // 전문가는 MXFP4(4.25비트)로 출시됐고 GGUF도 그대로 담는다. 전문가 텐서는 4096 × 768(잠재 폭) 둘 = hiddenSize 3,072 × 1,024 둘과 같은 수다.
  {
    name: 'NemoChonk Nano 95B', group: 'NemoChonk', added: '2026-12-31', tags: ['moe', 'vlm'],
    aliases: ['mistralai/NemoChonk-Nano-95B-A7B-Preview', 'unsloth/NemoChonk-Nano-95B-A7B-Preview'], officialParams: 95.2,
    totalParams: 100.162354911, activeParams: 6.7, layerCount: 40, fullAttnLayers: 8, kvHeads: 1, kvHeadDim: 256, attnHeads: 16, hiddenSize: 3072, vocabSize: 262144,
    indexerKeyDim: 128, recurrentStateBytes: 56819712, promptBuffer: { baseMiB: 60, bytesPerCell: 3072 }, numExperts: 512, expertsPerToken: 10, mtpLayerCount: 1,
    nativeFp4Params: 93.415538688,
    experts: { count: 512, used: 10, width: 1024, parts: 2, at: [3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37], others: 4192819855 }, maxContext: 1048576,
    benchmarks: null, desc: 'MoE · 100.2B(본체 95.2B + 초안·비전) / 6.7B active · 어텐션 8 + 선형 32층 · 전문가 MXFP4 · 최대 1M · Mistral 5 Ecosystem License',
    ggufFileSource: { parameters: { BF16: 6746816223, F8_E8M0: 93415538688 }, config: { num_hidden_layers: 40, hidden_size: 3072, moe_intermediate_size: 1024, n_routed_experts: 512, num_attention_heads: 16, num_key_value_heads: 1, head_dim: 256, vocab_size: 262144, tie_word_embeddings: false } },
  },
  // Qwen3.8-Flash-Next — Qwen4-35B-A3B와 같은 llama.cpp 구조(qwen4exp): 선형 36층 + 희소 어텐션 12층 + 입력층 n-gram 표 51.2B.
  // https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/config.json
  // https://huggingface.co/Qwen/Qwen3.8-Flash-Next/blob/812d96e10a0dd82b69d749e68693698cf6c36daa/README.md
  // recurrentStateBytes: 표 뒤 conv(kernel 4)의 지난 3스텝 × ngram 3 × 잔차 가지 4 × 2,560 × F32 = 368,640 B.
  {
    name: 'Qwen3.8-Flash-Next', group: 'Qwen 3.8', added: '2026-12-31', tags: ['moe', 'vlm'], aliases: ['Qwen/Qwen3.8-Flash-Next'], officialParams: 125,
    totalParams: 179.999981459, activeParams: 6, layerCount: 48, fullAttnLayers: 12, kvHeads: 2, kvHeadDim: 256, attnHeads: 24, hiddenSize: 2560, vocabSize: 248320,
    linearAttn: { layers: 36, numKHeads: 16, numVHeads: 48, headKDim: 128, headVDim: 128, convKernel: 4 },
    indexerKeyDim: 256, recurrentStateBytes: 368640, pleParams: 51.20024576, pleKind: 'ngram', pleOffloadVerified: true, numExperts: 512, expertsPerToken: 10, mtpLayerCount: 1,
    experts: { count: 512, used: 10, width: 640, others: 4311999360 }, maxContext: 262144,
    benchmarks: null, desc: 'MoE · 180B(본체 125B + n-gram 표 51.2B·MTP·비전) / 6B active · 풀어텐션 12/48(색인 K 포함) · 최대 256K · Qwen Community License',
    ggufFileSource: { parameters: { BF16: 179999981424, I64: 35 }, config: { num_hidden_layers: 48, hidden_size: 2560, moe_intermediate_size: 640, num_experts: 512, num_attention_heads: 24, num_key_value_heads: 2, head_dim: 256, vocab_size: 248320, tie_word_embeddings: false } },
  },
  // GLM-5.3-Flash — 압축 어텐션 11층(3번째부터 네 층마다) + 선형 어텐션(KDA) 34층.
  // kvHeads 1 × kvHeadDim 256 × K·V 둘 = 압축된 K 512개와 같은 수(V 캐시는 없다). mlaKvLoraRank를 쓰지 않는 까닭: 그 식은 45층 전부에 캐시를 센다.
  // indexerKeyDim 384 = 색인 K 128 + 게이트 128 + 묶음 K 128 · recurrentStateBytes(F32) 34 × (3 × 3 × 64 × 128 + 128 × 128 × 64) × 4 = 152,633,344 B.
  // https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/config.json
  // https://huggingface.co/zai-org/GLM-5.3-Flash/blob/46a050bec13002ad29ee795c16e61cf4fa3c4a9c/README.md (320B / 18B active)
  // https://github.com/ggml-org/llama.cpp/blob/4a1463166047b40dcb533ef91d66d15a485e9f75/src/models/glm5-next.cpp#L942
  {
    name: 'GLM-5.3-Flash', group: 'GLM', added: '2026-12-31', tags: ['moe', 'vlm'], aliases: ['zai-org/GLM-5.3-Flash'], officialParams: 320,
    totalParams: 321.32303139, activeParams: 18, layerCount: 45, fullAttnLayers: 11, kvHeads: 1, kvHeadDim: 256, attnHeads: 64, hiddenSize: 4096, vocabSize: 154880,
    indexerKeyDim: 384, recurrentStateBytes: 152633344, promptBuffer: { baseMiB: 99, bytesPerCell: 2336 }, numExperts: 288, expertsPerToken: 8, mtpLayerCount: 1,
    experts: { count: 288, used: 8, width: 2048, first: 3, others: 8286616382 }, maxContext: 1048576,
    benchmarks: null, desc: 'MoE · 321.3B(본체 313.3B + 초안·비전) / 18B active · 압축 어텐션 11 + 선형 34층 · 최대 1M · MIT',
    // bartowski/GLM-5.3-Flash-BF16-GGUF@66e5e9f0e337470e8801b99bae6c45779b042cc2 (초안 블록 4.2 GB가 들어 있다)
    ggufFileSource: { parameters: { BF16: 6926096640, F8_E4M3: 314396639232, F32: 295518 }, config: { num_hidden_layers: 45, hidden_size: 4096, moe_intermediate_size: 2048, n_routed_experts: 288, num_attention_heads: 64, vocab_size: 154880, tie_word_embeddings: false } },
  },
];

// ============================================================================
//  공개 GGUF 파일 — 이름만으로 물었을 때 세는 파일과, 같은 단계 이름의 다른 파일 (2026-12-31 조회)
//  같은 Q4_K_M이라도 배포자마다 텐서별 형식이 달라 크기가 다르다(Qwen 3.8 27B: 15.4 ~ 18.1 GiB). 2.25.0까지는 가장 큰 파일로 셌다 —
//  사람들이 받는 파일보다 커서, RTX 4090에서 실제로 도는 문맥을 "안 맞음"이라고 하기도 했다. 2.26.0부터:
//   counted  30일 동안 가장 많이 받은 파일(가중치를 바꾸지 않았고 공식 llama.cpp가 여는 것). 4비트로 출시된 모델은 출시 형식 그대로의 파일
//   largest  그보다 3% 넘게 큰 것 가운데 가장 큰 파일 — 이 파일이면 넘칠 때 '넉넉'을 '빠듯'으로 낮춘다(headroomGB)
//   smallest 1% 넘게 작은 것 가운데 가장 작은 파일(카드에 올라가는 몫으로든 파일 전체로든) — 안 맞을 때 먼저 권한다(suggestFixGpu · suggestFix)
//  값 = [저장소, 파일 바이트(조각이면 합), 입력 단어표, 낱말 표(per_layer_token_embd)] — 뒤의 둘은 카드 밖에 놓이는 몫이고 파일 머리글에서 읽었다.
//  저장소 리비전 · 내려받은 수 · 고른 방법 · 뺀 파일과 그 까닭 = test/fixtures/gguf-public-files-2026-12-31.json.
//  손으로 고치지 않는다: 그 파일을 새로 만들고 node scripts/public-gguf.mjs. 여기 없는 모델 · 단계는 단계 평균 비트로 센다(GPU_QUANTS).
// ============================================================================
const PUBLIC_GGUF = {
  'GLM-4.7-Flash': {
    Q4_K_M: { counted: ['unsloth/GLM-4.7-Flash-GGUF', 18312339808, 178421760], largest: ['ollama.com/library/glm-4.7-flash:latest', 19019269280, 178421760] },
    Q5_K_M: { counted: ['unsloth/GLM-4.7-Flash-GGUF', 21408850272, 218071040] },
    Q6_K: { counted: ['unsloth/GLM-4.7-Flash-GGUF', 24693098848, 260198400] },
    Q8_0: { counted: ['unsloth/GLM-4.7-Flash-GGUF', 31842799968, 337018880] },
    FP16: { counted: ['unsloth/GLM-4.7-Flash-GGUF', 59908837696, 634388480] },
  },
  'GLM-5.2': {
    Q4_K_M: { counted: ['unsloth/GLM-5.2-GGUF', 465825525088, 1011056640] },
    Q5_K_M: { counted: ['unsloth/GLM-5.2-GGUF', 560830479904, 1011056640] },
    Q6_K: { counted: ['unsloth/GLM-5.2-GGUF', 625858969376, 1011056640] },
    Q8_0: { counted: ['unsloth/GLM-5.2-GGUF', 801357672256, 1011056640] },
    FP16: { counted: ['unsloth/GLM-5.2-GGUF', 1507988023008, 1903165440] },
  },
  'gpt-oss-20b': {
    Q4_K_M: { counted: ['ggml-org/gpt-oss-20b-GGUF', 12109566624, 615329280], largest: ['ollama.com/library/gpt-oss:20b', 13793422816, 1158266880], smallest: ['unsloth/gpt-oss-20b-GGUF', 11624759488, 398154240] },
    Q5_K_M: { counted: ['ggml-org/gpt-oss-20b-GGUF', 12109566624, 615329280], largest: ['ollama.com/library/gpt-oss:20b', 13793422816, 1158266880], smallest: ['unsloth/gpt-oss-20b-GGUF', 11717357248, 434350080] },
    Q6_K: { counted: ['ggml-org/gpt-oss-20b-GGUF', 12109566624, 615329280], largest: ['ollama.com/library/gpt-oss:20b', 13793422816, 1158266880] },
    Q8_0: { counted: ['ggml-org/gpt-oss-20b-GGUF', 12109566624, 615329280], largest: ['ollama.com/library/gpt-oss:20b', 13793422816, 1158266880] },
    FP16: { counted: ['unsloth/gpt-oss-20b-GGUF', 13792639168, 1158266880] },
  },
  'gpt-oss-120b': {
    Q4_K_M: { counted: ['ggml-org/gpt-oss-120b-GGUF', 63387346208, 615329280], largest: ['ollama.com/library/gpt-oss:120b', 65369800832, 1158266880] },
    Q5_K_M: { counted: ['ggml-org/gpt-oss-120b-GGUF', 63387346208, 615329280], largest: ['ollama.com/library/gpt-oss:120b', 65369800832, 1158266880] },
    Q6_K: { counted: ['ggml-org/gpt-oss-120b-GGUF', 63387346208, 615329280], largest: ['ollama.com/library/gpt-oss:120b', 65369800832, 1158266880] },
    Q8_0: { counted: ['ggml-org/gpt-oss-120b-GGUF', 63387346208, 615329280], largest: ['ollama.com/library/gpt-oss:120b', 65369800832, 1158266880] },
    FP16: { counted: ['unsloth/gpt-oss-120b-GGUF', 65369017728, 1158266880] },
  },
  'Qwen 3.6 27B': {
    Q4_K_M: { counted: ['unsloth/Qwen3.6-27B-GGUF', 16817244384, 715161600], largest: ['ggml-org/Qwen3.6-27B-GGUF', 19403677888, 715161600], smallest: ['lmstudio-community/Qwen3.6-27B-GGUF', 16547398784, 715161600] },
    Q5_K_M: { counted: ['unsloth/Qwen3.6-27B-GGUF', 19509790944, 874086400], largest: ['bartowski/Qwen_Qwen3.6-27B-GGUF', 20965122560, 874086400], smallest: ['mradermacher/Qwen3.6-27B-i1-GGUF', 19231098848, 874086400] },
    Q6_K: { counted: ['unsloth/Qwen3.6-27B-GGUF', 22523238624, 1042944000], largest: ['bartowski/Qwen_Qwen3.6-27B-GGUF', 23675466240, 1042944000], smallest: ['lmstudio-community/Qwen3.6-27B-GGUF', 22082528384, 1042944000] },
    Q8_0: { counted: ['unsloth/Qwen3.6-27B-GGUF', 28595763424, 1350860800] },
    FP16: { counted: ['unsloth/Qwen3.6-27B-GGUF', 53808281760, 2542796800] },
  },
  'Qwen 3.6 35B-A3B': {
    Q4_K_M: { counted: ['unsloth/Qwen3.6-35B-A3B-MTP-GGUF', 22663387424, 540344320], smallest: ['ggml-org/Qwen3.6-35B-A3B-GGUF', 20542732576, 286064640] },
    Q5_K_M: { counted: ['unsloth/Qwen3.6-35B-A3B-MTP-GGUF', 27087812896, 540344320], smallest: ['mradermacher/Qwen3.6-35B-A3B-GGUF', 24729131488, 349634560] },
    Q6_K: { counted: ['unsloth/Qwen3.6-35B-A3B-MTP-GGUF', 30011242784, 540344320], largest: ['bartowski/Qwen_Qwen3.6-35B-A3B-GGUF', 30947309184, 417177600], smallest: ['lmstudio-community/Qwen3.6-35B-A3B-GGUF', 28514152288, 417177600] },
    Q8_0: { counted: ['unsloth/Qwen3.6-35B-A3B-MTP-GGUF', 37801097504, 540344320], smallest: ['lmstudio-community/Qwen3.6-35B-A3B-GGUF', 36903139168, 540344320] },
    FP16: { counted: ['unsloth/Qwen3.6-35B-A3B-MTP-GGUF', 71065942560, 1017118720], smallest: ['ggml-org/Qwen3.6-35B-A3B-GGUF', 69376637536, 1017118720] },
  },
  'Qwen-AgentWorld-35B-A3B': {
    Q4_K_M: { counted: ['unsloth/Qwen-AgentWorld-35B-A3B-GGUF', 22134529280, 540344320] },
    Q5_K_M: { counted: ['unsloth/Qwen-AgentWorld-35B-A3B-GGUF', 26456194304, 540344320] },
    Q6_K: { counted: ['unsloth/Qwen-AgentWorld-35B-A3B-GGUF', 29308321024, 540344320] },
    Q8_0: { counted: ['unsloth/Qwen-AgentWorld-35B-A3B-GGUF', 36903140608, 540344320] },
    FP16: { counted: ['unsloth/Qwen-AgentWorld-35B-A3B-GGUF', 69376638464, 1017118720] },
  },
  'Gemma 4 e2b': {
    Q4_K_M: { counted: ['unsloth/gemma-4-E2B-it-GGUF', 3106738272, 0, 1614807040], largest: ['ollama.com/library/gemma4:e2b', 3502493472, 0, 1926758400] },
    Q5_K_M: { counted: ['unsloth/gemma-4-E2B-it-GGUF', 3356037216, 0, 1614807040], largest: ['bartowski/google_gemma-4-E2B-it-GGUF', 3658384864, 0, 1926758400], smallest: ['mradermacher/gemma-4-E2B-it-GGUF', 3630286272, 0, 1926758400] },
    Q6_K: { counted: ['unsloth/gemma-4-E2B-it-GGUF', 4501721184, 0, 2495610880], smallest: ['mradermacher/gemma-4-E2B-it-GGUF', 3845344704, 0, 1926758400] },
    Q8_0: { counted: ['unsloth/gemma-4-E2B-it-GGUF', 5048352864, 0, 2495610880], smallest: ['ggml-org/gemma-4-E2B-it-GGUF', 4967491520, 0, 2495610880] },
    FP16: { counted: ['unsloth/gemma-4-E2B-it-GGUF', 9311305568, 0, 4697620480] },
  },
  'Gemma 4 e4b': {
    Q4_K_M: { counted: ['unsloth/gemma-4-E4B-it-GGUF', 4977171584, 0, 1937768448], largest: ['ollama.com/library/gemma4:e4b', 5493439296, 0, 2312110080] },
    Q5_K_M: { counted: ['unsloth/gemma-4-E4B-it-GGUF', 5481798784, 0, 1937768448], largest: ['bartowski/google_gemma-4-E4B-it-GGUF', 5820883424, 0, 2312110080], smallest: ['mradermacher/gemma-4-E4B-it-GGUF', 5762912704, 0, 2312110080] },
    Q6_K: { counted: ['unsloth/gemma-4-E4B-it-GGUF', 7074929792, 0, 2994733056], smallest: ['lmstudio-community/gemma-4-E4B-it-GGUF', 6217260864, 0, 2312110080] },
    Q8_0: { counted: ['unsloth/gemma-4-E4B-it-GGUF', 8192953472, 0, 2994733056], smallest: ['ggml-org/gemma-4-E4B-it-GGUF', 8031237344, 0, 2994733056] },
    FP16: { counted: ['unsloth/gemma-4-E4B-it-GGUF', 15053097856, 0, 5637144576] },
  },
  'Gemma 4 12b': {
    Q4_K_M: { counted: ['unsloth/gemma-4-12b-it-GGUF', 7121861440], largest: ['bartowski/gemma-4-12B-it-GGUF', 7662533088] },
    Q5_K_M: { counted: ['unsloth/gemma-4-12b-it-GGUF', 8413576000], largest: ['bartowski/gemma-4-12B-it-GGUF', 8774965728] },
    Q6_K: { counted: ['unsloth/gemma-4-12b-it-GGUF', 9786022720], largest: ['bartowski/gemma-4-12B-it-GGUF', 10239326688] },
    Q8_0: { counted: ['unsloth/gemma-4-12b-it-GGUF', 12669647680] },
    FP16: { counted: ['unsloth/gemma-4-12b-it-GGUF', 23832066656] },
  },
  'Gemma 4 26b A4B': {
    Q4_K_M: { counted: ['unsloth/gemma-4-26B-A4B-it-GGUF', 16947541728] },
    Q5_K_M: { counted: ['unsloth/gemma-4-26B-A4B-it-GGUF', 21150365408], smallest: ['mradermacher/gemma-4-26B-A4B-it-GGUF', 19132885824] },
    Q6_K: { counted: ['unsloth/gemma-4-26B-A4B-it-GGUF', 23172478688], smallest: ['mradermacher/gemma-4-26B-A4B-it-GGUF', 22638394688] },
    Q8_0: { counted: ['unsloth/gemma-4-26B-A4B-it-GGUF', 26859861728] },
    FP16: { counted: ['unsloth/gemma-4-26B-A4B-it-GGUF', 50505137824] },
  },
  'Gemma 4 31b': {
    Q4_K_M: { counted: ['unsloth/gemma-4-31B-it-GGUF', 18323733440], largest: ['bartowski/google_gemma-4-31B-it-GGUF', 19598489952] },
    Q5_K_M: { counted: ['unsloth/gemma-4-31B-it-GGUF', 21658401728], largest: ['bartowski/google_gemma-4-31B-it-GGUF', 22608877920] },
    Q6_K: { counted: ['unsloth/gemma-4-31B-it-GGUF', 25201486784], largest: ['bartowski/google_gemma-4-31B-it-GGUF', 26726721888] },
    Q8_0: { counted: ['unsloth/gemma-4-31B-it-GGUF', 32635677632] },
    FP16: { counted: ['unsloth/gemma-4-31B-it-GGUF', 61413190528] },
  },
  'Llama-3.2-3B-Instruct': {
    Q4_K_M: { counted: ['bartowski/Llama-3.2-3B-Instruct-GGUF', 2019377696] },
    Q5_K_M: { counted: ['bartowski/Llama-3.2-3B-Instruct-GGUF', 2322154016] },
    Q6_K: { counted: ['bartowski/Llama-3.2-3B-Instruct-GGUF', 2643853856] },
    Q8_0: { counted: ['bartowski/Llama-3.2-3B-Instruct-GGUF', 3421899296] },
    FP16: { counted: ['bartowski/Llama-3.2-3B-Instruct-GGUF', 6433687840] },
  },
  'Llama-3.1-8B-Instruct': {
    Q4_K_M: { counted: ['bartowski/Meta-Llama-3.1-8B-Instruct-GGUF', 4920739232, 295501824] },
    Q5_K_M: { counted: ['bartowski/Meta-Llama-3.1-8B-Instruct-GGUF', 5732992416, 361168896] },
    Q6_K: { counted: ['bartowski/Meta-Llama-3.1-8B-Instruct-GGUF', 6596011424, 430940160] },
    Q8_0: { counted: ['bartowski/Meta-Llama-3.1-8B-Instruct-GGUF', 8540775840, 558170112] },
    FP16: { counted: ['unsloth/Llama-3.1-8B-Instruct-GGUF', 16068895872, 1050673152] },
  },
  'MiniCPM5-1B': {
    Q4_K_M: { counted: ['Xylolabs/MiniCPM5-1B-GGUF', 688061504, 106536960], smallest: ['mradermacher/MiniCPM5-1B-GGUF', 688067584, 112803840] },
    Q5_K_M: { counted: ['Xylolabs/MiniCPM5-1B-GGUF', 786813760, 137871360] },
    Q6_K: { counted: ['Xylolabs/MiniCPM5-1B-GGUF', 891833408, 164505600] },
    Q8_0: { counted: ['Xylolabs/MiniCPM5-1B-GGUF', 1153137728, 213073920] },
    FP16: { counted: ['NANI-Nithin/MiniCPM5-1B-GGUF', 2166553184, 401080320] },
  },
  'Qwen3-0.6B': {
    Q4_K_M: { counted: ['unsloth/Qwen3-0.6B-GGUF', 396705472], largest: ['ollama.com/library/qwen3:0.6b', 522640096, 87515136] },
    Q5_K_M: { counted: ['unsloth/Qwen3-0.6B-GGUF', 444415680], largest: ['mradermacher/Qwen3-0.6B-i1-GGUF', 551378688, 106962944] },
    Q6_K: { counted: ['unsloth/Qwen3-0.6B-GGUF', 495107776], largest: ['mradermacher/Qwen3-0.6B-i1-GGUF', 622734080, 127626240] },
    Q8_0: { counted: ['unsloth/Qwen3-0.6B-GGUF', 639447744], largest: ['mradermacher/Qwen3-0.6B-GGUF', 804753952, 165306368] },
    FP16: { counted: ['unsloth/Qwen3-0.6B-GGUF', 1198182848], largest: ['mradermacher/Qwen3-0.6B-GGUF', 1509347872, 311164928] },
  },
  'Qwen3-1.7B': {
    Q4_K_M: { counted: ['unsloth/Qwen3-1.7B-GGUF', 1107409472], largest: ['ollama.com/library/qwen3:1.7b', 1359279776, 175030272] },
    Q5_K_M: { counted: ['unsloth/Qwen3-1.7B-GGUF', 1257880128], largest: ['mradermacher/Qwen3-1.7B-i1-GGUF', 1471806208, 213925888] },
    Q6_K: { counted: ['unsloth/Qwen3-1.7B-GGUF', 1417755200], largest: ['mradermacher/Qwen3-1.7B-i1-GGUF', 1673007872, 255252480] },
    Q8_0: { counted: ['unsloth/Qwen3-1.7B-GGUF', 1834426944], largest: ['mradermacher/Qwen3-1.7B-GGUF', 2165039648, 330612736] },
    FP16: { counted: ['unsloth/Qwen3-1.7B-GGUF', 3447349568], largest: ['mradermacher/Qwen3-1.7B-GGUF', 4069679648, 622329856] },
  },
  'Llama-3.2-1B-Instruct': {
    Q4_K_M: { counted: ['bartowski/Llama-3.2-1B-Instruct-GGUF', 807694464] },
    Q5_K_M: { counted: ['bartowski/Llama-3.2-1B-Instruct-GGUF', 911503488] },
    Q6_K: { counted: ['bartowski/Llama-3.2-1B-Instruct-GGUF', 1021800576] },
    Q8_0: { counted: ['bartowski/Llama-3.2-1B-Instruct-GGUF', 1321083008] },
    FP16: { counted: ['bartowski/Llama-3.2-1B-Instruct-GGUF', 2479595360] },
  },
  'Gemma-3-1B-it': {
    Q4_K_M: { counted: ['ggml-org/gemma-3-1b-it-GGUF', 806058240] },
    Q5_K_M: { counted: ['unsloth/gemma-3-1b-it-GGUF', 851345696] },
    Q6_K: { counted: ['lmstudio-community/gemma-3-1b-it-GGUF', 1011738624] },
    Q8_0: { counted: ['ggml-org/gemma-3-1b-it-GGUF', 1069306368] },
    FP16: { counted: ['ggml-org/gemma-3-1b-it-GGUF', 2006573568] },
  },
  'Hy3': {
    Q4_K_M: { counted: ['vultr/Hy3-GGUF', 196340492544, 278396928], smallest: ['bartowski/Hy3-GGUF', 182158227360, 278396928] },
    Q5_K_M: { counted: ['vultr/Hy3-GGUF', 230253537504, 340262912], smallest: ['bartowski/Hy3-GGUF', 212837857344, 340262912] },
    Q6_K: { counted: ['bartowski/Hy3-GGUF', 257246623936, 405995520] },
    Q8_0: { counted: ['bartowski/Hy3-GGUF', 317652367776, 525860864] },
  },
  'Qwen 3.8 27B': {
    Q4_K_M: { counted: ['unsloth/Qwen3.8-27B-GGUF', 16564259744, 715161600], largest: ['ggml-org/Qwen3.8-27B-GGUF', 19403678976, 715161600] },
    Q5_K_M: { counted: ['unsloth/Qwen3.8-27B-GGUF', 19870878624, 715161600], largest: ['bartowski/Qwen3.8-27B-GGUF', 20923877088, 874086400] },
    Q6_K: { counted: ['unsloth/Qwen3.8-27B-GGUF', 21980441504, 1042944000], largest: ['bartowski/Qwen3.8-27B-GGUF', 23860565728, 1042944000] },
    Q8_0: { counted: ['unsloth/Qwen3.8-27B-GGUF', 29047086048, 1350860800], smallest: ['ggml-org/Qwen3.8-27B-GGUF', 28595758336, 1350860800] },
    FP16: { counted: ['unsloth/Qwen3.8-27B-GGUF', 54657735616, 2542796800], smallest: ['ggml-org/Qwen3.8-27B-GGUF', 53808276736, 2542796800] },
  },
  'Qwen 3.8 2.4T-A95B': {
    Q4_K_M: { counted: ['DevQuasar/Qwen.Qwen3.8-2.4T-A95B-GGUF', 1481448502048, 1144258560] },
    Q8_0: { counted: ['unsloth/Qwen3.8-2.4T-A95B-GGUF', 2600249563264, 2161377280] },
    FP16: { counted: ['unsloth/Qwen3.8-2.4T-A95B-GGUF', 4893172677568, 4068474880] },
  },
  'Laguna XS 2.1': {
    Q4_K_M: { counted: ['poolside/Laguna-XS-2.1-GGUF', 20274300032, 115605504], smallest: ['ggml-org/Laguna-XS-2.1-GGUF', 19563570240, 115605504] },
    Q5_K_M: { counted: ['bartowski/Laguna-XS-2.1-GGUF', 24005035392, 141295616] },
    Q6_K: { counted: ['bartowski/Laguna-XS-2.1-GGUF', 29036854144, 168591360], smallest: ['lmstudio-community/Laguna-XS-2.1-GGUF', 27502729760, 168591360] },
    Q8_0: { counted: ['bartowski/Laguna-XS-2.1-GGUF', 35597116800, 218365952] },
    FP16: { counted: ['poolside/Laguna-XS-2.1-GGUF', 66930226304, 411041792] },
  },
  'Laguna S 2.1': {
    Q4_K_M: { counted: ['bartowski/Laguna-S-2.1-GGUF', 71759147168, 173408256], largest: ['poolside/Laguna-S-2.1-GGUF', 96031829760, 327548928], smallest: ['ggml-org/Laguna-S-2.1-GGUF', 67661639264, 173408256] },
    Q5_K_M: { counted: ['bartowski/Laguna-S-2.1-GGUF', 83984761120, 211943424], largest: ['unsloth/Laguna-S-2.1-GGUF', 87859229344, 327548928] },
    Q6_K: { counted: ['bartowski/Laguna-S-2.1-GGUF', 101678758400, 252887040], smallest: ['lmstudio-community/Laguna-S-2.1-GGUF', 96559847584, 252887040] },
    Q8_0: { counted: ['bartowski/Laguna-S-2.1-GGUF', 125022859392, 327548928] },
    FP16: { counted: ['bartowski/Laguna-S-2.1-GGUF', 235202259456, 616562688] },
  },
  'Spark-X2.5-4B': {
    Q4_K_M: { counted: ['abenzerps/Spark-X2.5-4B-GGUF', 2600223552] },
    Q5_K_M: { counted: ['abenzerps/Spark-X2.5-4B-GGUF', 2977895232] },
    Q6_K: { counted: ['abenzerps/Spark-X2.5-4B-GGUF', 3379171392] },
    Q8_0: { counted: ['abenzerps/Spark-X2.5-4B-GGUF', 4375020352] },
    FP16: { counted: ['eaddario/Spark-X2.5-4B-GGUF', 8229920032] },
  },
  'Granite-4.2-30B': {
    Q4_K_M: { counted: ['ibm-granite/granite-4.2-30b-GGUF', 17721455328, 231211008] },
    Q5_K_M: { counted: ['ibm-granite/granite-4.2-30b-GGUF', 20775957216, 282591232] },
    Q6_K: { counted: ['ibm-granite/granite-4.2-30b-GGUF', 24021365472, 337182720] },
    Q8_0: { counted: ['ibm-granite/granite-4.2-30b-GGUF', 31111705312, 436731904] },
    FP16: { counted: ['ibm-granite/granite-4.2-30b-GGUF', 58558182336, 822083584] },
  },
  'GLM-5.3': {
    Q4_K_M: { counted: ['DevQuasar/zai-org.GLM-5.3-GGUF', 454552370496, 535265280] },
    Q5_K_M: { counted: ['DevQuasar/zai-org.GLM-5.3-GGUF', 533973057824, 654213120] },
    Q6_K: { counted: ['DevQuasar/zai-org.GLM-5.3-GGUF', 618479852832, 780595200] },
    Q8_0: { counted: ['unsloth/GLM-5.3-GGUF', 801357677216, 1011056640] },
    FP16: { counted: ['unsloth/GLM-5.3-GGUF', 1507988027936, 1903165440] },
  },
  'MiniCPM5-2B': {
    Q4_K_M: { counted: ['Xylolabs/MiniCPM5-2B-GGUF', 1561284512, 150405120], largest: ['bartowski/MiniCPM5-2B-GGUF', 1615826144, 150405120] },
    Q5_K_M: { counted: ['Xylolabs/MiniCPM5-2B-GGUF', 1808043936, 183828480], largest: ['bartowski/MiniCPM5-2B-GGUF', 1920175328, 183828480] },
    Q6_K: { counted: ['Xylolabs/MiniCPM5-2B-GGUF', 2070183840, 219340800] },
    Q8_0: { counted: ['Xylolabs/MiniCPM5-2B-GGUF', 2679709600, 284098560] },
    FP16: { counted: ['bartowski/MiniCPM5-2B-GGUF', 5039008704, 534773760] },
  },
  'Nex-N2.5-mini': {
    Q4_K_M: { counted: ['mradermacher/Nex-N2.5-mini-i1-GGUF', 21166758304, 286064640], largest: ['bartowski/nex-agi_Nex-N2.5-mini-GGUF', 22318512256, 540344320] },
    Q5_K_M: { counted: ['mradermacher/Nex-N2.5-mini-i1-GGUF', 24729131424, 349634560], largest: ['bartowski/nex-agi_Nex-N2.5-mini-GGUF', 26984675456, 540344320] },
    Q6_K: { counted: ['mradermacher/Nex-N2.5-mini-i1-GGUF', 28514152864, 417177600], largest: ['bartowski/nex-agi_Nex-N2.5-mini-GGUF', 29373331584, 540344320] },
    Q8_0: { counted: ['bartowski/nex-agi_Nex-N2.5-mini-GGUF', 36914690176, 540344320] },
    FP16: { counted: ['bartowski/nex-agi_Nex-N2.5-mini-GGUF', 69376636960, 1017118720] },
  },
  'Nex-N2.5-Pro': {
    Q4_K_M: { counted: ['bartowski/Nex-N2.5-Pro-GGUF', 250834941920, 1080688640] },
    Q5_K_M: { counted: ['bartowski/Nex-N2.5-Pro-GGUF', 305612552288, 1080688640] },
    Q6_K: { counted: ['bartowski/Nex-N2.5-Pro-GGUF', 349803739360, 1080688640] },
    Q8_0: { counted: ['bartowski/Nex-N2.5-Pro-GGUF', 421576669344, 1080688640] },
  },
  'Muse Spark Open': {
    Q4_K_M: { counted: ['Interchained/Muse-Spark-Open-816B-A42B-GGUF', 499590707040, 931037184] },
    Q5_K_M: { counted: ['Interchained/Muse-Spark-Open-816B-A42B-GGUF', 584688219840, 1137934336] },
    Q6_K: { counted: ['xCloudinfo/Muse-Spark-Open-816B-A42B-xCloud-GGUF', 675104356704, 1357762560] },
    Q8_0: { counted: ['xCloudinfo/Muse-Spark-Open-816B-A42B-xCloud-GGUF', 871648221920, 1758625792] },
    FP16: { counted: ['Interchained/Muse-Spark-Open-816B-A42B-GGUF', 1640264558624, 3310354432] },
  },
  'Spark-X2.6-4B': {
    Q4_K_M: { counted: ['XHToken/Spark-X2.6-4B-GGUF', 3543441312, 671088640], smallest: ['mradermacher/Spark-X2.6-4B-GGUF', 2600225568] },
    Q5_K_M: { counted: ['Xylolabs/Spark-X2.6-4B-GGUF', 2977896960], largest: ['bartowski/Spark-X2.6-4B-GGUF', 3164766848] },
    Q6_K: { counted: ['Xylolabs/Spark-X2.6-4B-GGUF', 3379173120], largest: ['bartowski/Spark-X2.6-4B-GGUF', 3611148928] },
    Q8_0: { counted: ['XHToken/Spark-X2.6-4B-GGUF', 4375021824] },
    FP16: { counted: ['bartowski/Spark-X2.6-4B-GGUF', 8229921120] },
  },
  'Aion-1.0-Instruct-2.3B': {
    Q4_K_M: { counted: ['Xylolabs/Aion-1.0-Instruct-2.3B-GGUF', 1573133888], smallest: ['mradermacher/Aion-1.0-Instruct-2.3B-GGUF', 1469901152] },
    Q5_K_M: { counted: ['Xylolabs/Aion-1.0-Instruct-2.3B-GGUF', 1766478112], smallest: ['mradermacher/Aion-1.0-Instruct-2.3B-GGUF', 1671752032] },
    Q6_K: { counted: ['Xylolabs/Aion-1.0-Instruct-2.3B-GGUF', 2028425504], smallest: ['mradermacher/Aion-1.0-Instruct-2.3B-GGUF', 1886218592] },
    Q8_0: { counted: ['Xylolabs/Aion-1.0-Instruct-2.3B-GGUF', 2440508736] },
    FP16: { counted: ['AtomicChat/Aion-1.0-Instruct-2.3B-GGUF', 4586171872] },
  },
  'Mellum2.1-12B-A2.5B-Thinking': {
    Q4_K_M: { counted: ['JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF', 8071295264, 127401984], largest: ['bartowski/Mellum2.1-12B-A2.5B-Thinking-GGUF', 8819358432, 240648192] },
    Q5_K_M: { counted: ['bartowski/Mellum2.1-12B-A2.5B-Thinking-GGUF', 9969220320, 240648192] },
    Q6_K: { counted: ['JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF', 10879834400, 185794560], largest: ['bartowski/Mellum2.1-12B-A2.5B-Thinking-GGUF', 11453512416, 240648192] },
    Q8_0: { counted: ['JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF', 12925417760, 240648192] },
    FP16: { counted: ['JetBrains/Mellum2.1-12B-A2.5B-Thinking-GGUF', 24311970080, 452984832] },
  },
  'Flint': {
    Q4_K_M: { counted: ['lmstudio-community/flint-GGUF', 24166841184, 172965888], largest: ['bartowski/RecursiveSI_flint-GGUF', 25346651360, 326713344], smallest: ['ggml-org/Flint-GGUF', 23387911136, 326713344] },
    Q5_K_M: { counted: ['bartowski/RecursiveSI_flint-GGUF', 30809732320, 326713344] },
    Q6_K: { counted: ['lmstudio-community/flint-GGUF', 32720880480, 252241920], largest: ['bartowski/RecursiveSI_flint-GGUF', 35199071456, 326713344] },
    Q8_0: { counted: ['unsloth/flint-GGUF', 42301076928, 326713344] },
    FP16: { counted: ['unsloth/flint-GGUF', 79576479200, 614989824] },
  },
  'Sarvam-105B-1711-BF16': {
    Q4_K_M: { counted: ['Do0rMaMu/sarvam-105b-1711-GGUF', 64210459616, 603979776] },
    Q5_K_M: { counted: ['Do0rMaMu/sarvam-105b-1711-GGUF', 75282373568, 738197504] },
    Q6_K: { counted: ['Do0rMaMu/sarvam-105b-1711-GGUF', 87079312096, 880803840] },
    Q8_0: { counted: ['Do0rMaMu/sarvam-105b-1711-GGUF', 112722369408, 1140850688] },
  },
  'Qwen4-35B-A3B': {
    Q4_K_M: { counted: ['unsloth/Qwen4-35B-A3B-GGUF', 35184587040, 349634560, 11520258048], largest: ['bartowski/Qwen4-35B-A3B-GGUF', 37308182816, 540344320, 14080315392], smallest: ['ggml-org/Qwen4-35B-A3B-GGUF', 32897838496, 540344320, 11520258048] },
    Q5_K_M: { counted: ['unsloth/Qwen4-35B-A3B-GGUF', 42378167072, 349634560, 15360344064], smallest: ['mradermacher/Qwen4-35B-A3B-GGUF', 41019016960, 349634560, 15360344064] },
    Q6_K: { counted: ['unsloth/Qwen4-35B-A3B-GGUF', 50947469600, 417177600, 21760487424], largest: ['bartowski/Qwen4-35B-A3B-GGUF', 53339214112, 540344320, 21760487424] },
    Q8_0: { counted: ['unsloth/Qwen4-35B-A3B-GGUF', 59993231392, 540344320, 21760487424], smallest: ['ggml-org/Qwen4-35B-A3B-GGUF', 49003965856, 540344320, 11520258048] },
    FP16: { counted: ['unsloth/Qwen4-35B-A3B-GGUF', 112810988000, 1017118720, 40960917504] },
  },
  'Muse-Glimmer-1.5-30B': {
    Q4_K_M: { counted: ['AtomicChat/Muse-Glimmer-1.5-30B-GGUF', 16935315776, 756467712], largest: ['ggml-org/Muse-Glimmer-1.5-30B-GGUF', 19246235712, 1428883456], smallest: ['ollama.com/library/muse-glimmer:30b', 16756681056, 756467712] },
    Q5_K_M: { counted: ['unsloth/Muse-Glimmer-1.5-30B-GGUF', 19194299168, 1103182080], largest: ['bartowski/Muse-Glimmer-1.5-30B-GGUF', 20105595520, 924571648] },
    Q6_K: { counted: ['AtomicChat/Muse-Glimmer-1.5-30B-GGUF', 22867239488, 1103182080] },
    Q8_0: { counted: ['unsloth/Muse-Glimmer-1.5-30B-GGUF', 29612982336, 1428883456] },
    FP16: { counted: ['unsloth/Muse-Glimmer-1.5-30B-GGUF', 55725521120, 2689662976] },
  },
  'MiniCPM5-15B-A2.5B': {
    Q4_K_M: { counted: ['openbmb/MiniCPM5-15B-A2.5B-GGUF', 9115883936, 150405120], largest: ['bartowski/MiniCPM5-15B-A2.5B-GGUF', 9775936800, 284098560] },
    Q5_K_M: { counted: ['bartowski/MiniCPM5-15B-A2.5B-GGUF', 11634537760, 284098560], smallest: ['mradermacher/MiniCPM5-15B-A2.5B-GGUF', 10679309792, 183828480] },
    Q6_K: { counted: ['bartowski/MiniCPM5-15B-A2.5B-GGUF', 13330609440, 284098560], smallest: ['mradermacher/MiniCPM5-15B-A2.5B-GGUF', 12340450784, 219340800] },
    Q8_0: { counted: ['openbmb/MiniCPM5-15B-A2.5B-GGUF', 15971711008, 284098560] },
    FP16: { counted: ['openbmb/MiniCPM5-15B-A2.5B-GGUF', 30028199968, 534773760] },
  },
  'Nanbeige4.3-3B': {
    Q4_K_M: { counted: ['Nanbeige/Nanbeige4.3-3B-GGUF', 2793675360, 418682880], smallest: ['mradermacher/Nanbeige4.3-3B-GGUF', 2574808512, 287096832] },
    Q5_K_M: { counted: ['ngquocvinh/Nanbeige4.3-3B-GGUF', 2986996640, 350896128] },
    Q6_K: { counted: ['Nanbeige/Nanbeige4.3-3B-GGUF', 3722832480, 542294016], smallest: ['mradermacher/Nanbeige4.3-3B-GGUF', 3424947648, 418682880] },
    Q8_0: { counted: ['Nanbeige/Nanbeige4.3-3B-GGUF', 4434786912, 542294016] },
    FP16: { counted: ['Nanbeige/Nanbeige4.3-3B-GGUF', 8343845472, 1020788736] },
  },
  'Flint v1.1': {
    Q4_K_M: { counted: ['ggml-org/Flint-v1.1-GGUF', 23387911136, 326713344], largest: ['bartowski/flint-v1.1-GGUF', 25346651424, 326713344] },
    Q5_K_M: { counted: ['bartowski/flint-v1.1-GGUF', 30809732384, 326713344], smallest: ['mradermacher/flint-v1.1-GGUF', 28314254816, 211402752] },
    Q6_K: { counted: ['bartowski/flint-v1.1-GGUF', 35199071520, 326713344], smallest: ['lmstudio-community/flint-v1.1-GGUF', 32720880512, 252241920] },
    Q8_0: { counted: ['ggml-org/Flint-v1.1-GGUF', 42350359520, 326713344] },
    FP16: { counted: ['ggml-org/Flint-v1.1-GGUF', 79625761760, 614989824] },
  },
  'Nemotron-Cascade-3-30B-A3B': {
    Q4_K_M: { counted: ['bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF', 24725747968, 242221056] },
    Q5_K_M: { counted: ['bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF', 26212523776, 264241152] },
    Q6_K: { counted: ['bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF', 33553505536, 374341632] },
    Q8_0: { counted: ['bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF', 33585503488, 374341632] },
    FP16: { counted: ['bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF', 63181512416, 704643072] },
  },
  'GLM-5.4': {
    Q4_K_M: { counted: ['Xylolabs/GLM-5.4-GGUF', 427591451488, 780595200] },
    Q5_K_M: { counted: ['xCloudinfo/GLM-5.4-xCloud-GGUF', 524977304064, 654213120] },
    Q6_K: { counted: ['DevQuasar/zai-org.GLM-5.4-GGUF', 610308763744, 780595200] },
    Q8_0: { counted: ['xCloudinfo/GLM-5.4-xCloud-GGUF', 790197674816, 1011056640] },
  },
  'Hy4.1-flash': {
    Q4_K_M: { counted: ['Xylolabs/Hy4.1-flash-GGUF', 133453292576, 394395648, 35640346464], smallest: ['bartowski/Hy4.1-flash-GGUF', 136305479232, 394395648, 43560423456] },
    Q5_K_M: { counted: ['Xylolabs/Hy4.1-flash-GGUF', 149005771808, 394395648, 35640346464], largest: ['bartowski/Hy4.1-flash-GGUF', 158932292288, 394395648, 47520461952], smallest: ['bartowski/Hy4.1-flash-GGUF', 158932292288, 394395648, 47520461952] },
    Q6_K: { counted: ['Xylolabs/Hy4.1-flash-GGUF', 165530280992, 394395648, 35640346464], largest: ['bartowski/Hy4.1-flash-GGUF', 204467808544, 394395648, 67320654432] },
    Q8_0: { counted: ['Xylolabs/Hy4.1-flash-GGUF', 201514263360, 394395648, 35640346464], largest: ['bartowski/Hy4.1-flash-GGUF', 232819431584, 394395648, 67320654432] },
    FP16: { counted: ['Serveurperso/Hy4.1-flash-GGUF', 438772951168, 742391808, 126721231872] },
  },
  'Inkling 2 Mini': {
    Q4_K_M: { counted: ['unsloth/Inkling-2-Mini-GGUF', 16610544608, 492106752], largest: ['bartowski/Inkling-2-Mini-GGUF', 18658096192, 492106752] },
    Q5_K_M: { counted: ['AtomicChat/Inkling-2-Mini-GGUF', 19813537920, 318422016], largest: ['bartowski/Inkling-2-Mini-GGUF', 21216752704, 492106752] },
    Q6_K: { counted: ['lmstudio-community/Inkling-2-Mini-GGUF', 23489840992, 379935360], largest: ['bartowski/Inkling-2-Mini-GGUF', 24699073600, 492106752] },
    Q8_0: { counted: ['ggml-org/Inkling-2-Mini-GGUF', 27820099264, 492106752] },
    FP16: { counted: ['ggml-org/Inkling-2-Mini-GGUF', 52226509504, 926318592] },
  },
  'NemoChonk Nano 95B': {
    Q4_K_M: { counted: ['ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF', 53382640032, 855638016], largest: ['AtomicChat/NemoChonk-Nano-95B-A7B-GGUF', 59052890624, 452984832] },
    Q5_K_M: { counted: ['ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF', 53382640032, 855638016] },
    Q6_K: { counted: ['ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF', 53382640032, 855638016] },
    Q8_0: { counted: ['ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF', 53382640032, 855638016] },
    FP16: { counted: ['lmstudio-community/NemoChonk-Nano-95B-A7B-Preview-GGUF', 59897403808, 1610612736] },
  },
  'Qwen3.8-Flash-Next': {
    Q4_K_M: { counted: ['bartowski/Qwen3.8-Flash-Next-GGUF', 119599030080, 357580800, 35200168960] },
    Q5_K_M: { counted: ['bartowski/Qwen3.8-Flash-Next-GGUF', 134668639040, 437043200, 38400184320] },
    Q6_K: { counted: ['bartowski/Qwen3.8-Flash-Next-GGUF', 168113805248, 521472000, 54400261120] },
    Q8_0: { counted: ['unsloth/Qwen3.8-Flash-Next-GGUF', 188225033248, 675430400, 54400261120], smallest: ['ggml-org/Qwen3.8-Flash-Next-GGUF', 162624816992, 675430400, 28800138240] },
    FP16: { counted: ['unsloth/Qwen3.8-Flash-Next-GGUF', 354029930496, 1271398400, 102400491520] },
  },
  'GLM-5.3-Flash': {
    Q4_K_M: { counted: ['bartowski/GLM-5.3-Flash-BF16-GGUF', 200828233184, 674037760] },
    Q5_K_M: { counted: ['bartowski/GLM-5.3-Flash-BF16-GGUF', 243691923040, 674037760] },
    Q6_K: { counted: ['bartowski/GLM-5.3-Flash-BF16-GGUF', 281044297408, 674037760] },
    Q8_0: { counted: ['unsloth/GLM-5.3-Flash-GGUF', 340981966208, 674037760] },
    FP16: { counted: ['unsloth/GLM-5.3-Flash-GGUF', 641641064288, 1268776960] },
  },
};
// 전문가 층을 RAM에 나눠 둘 때 쓰는 크기(뜻은 아래 simulateOffload 앞의 설명) — 같은 스크립트가 읽어 둔 머리글(test/fixtures/gguf-expert-layers-2026-12-31.json)에서 만든다.
const PUBLIC_GGUF_RAM_SPLIT = {
  'GLM-4.7-Flash': {
    Q4_K_M: { counted: [1364042080, 165150720, 178421760, [391643136, 4, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 7]], largest: [1448117408, 165150720, 178421760, [391643136, 2, 339738624, 1, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 1, 391643136, 26]] },
    Q5_K_M: { counted: [1501667680, 165150720, 218071040, [441974784, 4, 415236096, 2, 441974784, 1, 415236096, 2, 441974784, 1, 415236096, 2, 441974784, 1, 415236096, 2, 441974784, 1, 415236096, 2, 441974784, 1, 415236096, 2, 441974784, 1, 415236096, 2, 441974784, 1, 415236096, 2, 441974784, 1, 415236096, 2, 441974784, 1, 415236096, 2, 441974784, 1, 415236096, 2, 441974784, 1, 415236096, 2, 441974784, 7]] },
    Q6_K: { counted: [1642101088, 165150720, 260198400, [495452160, 46]] },
    Q8_0: { counted: [1986269536, 213909504, 337018880, [641728512, 46]] },
    FP16: { counted: [3708309824, 402653184, 634388480, [1207959552, 46]] },
  },
  'GLM-5.2': {
    Q4_K_M: { counted: [19807202656, 2642411520, 1011056640, [5838471168, 72, 6266290176, 3]] },
    Q5_K_M: { counted: [20037664288, 3422552064, 1011056640, [7071596544, 72, 7851737088, 3]] },
    Q6_K: { counted: [20037664544, 3422552064, 1011056640, [7927234560, 72, 8707375104, 3]] },
    Q8_0: { counted: [20004745024, 3422552064, 1011056640, [10267656192, 75]] },
    FP16: { counted: [37206042336, 6442450944, 1903165440, [19327352832, 75]] },
  },
  'gpt-oss-20b': {
    Q4_K_M: { counted: [1315349664, 141004800, 615329280, [424120320, 24]], largest: [2456268256, 141004800, 1158266880, [424120320, 24]] },
    Q5_K_M: { counted: [1315349664, 141004800, 615329280, [424120320, 24]], largest: [2456268256, 141004800, 1158266880, [424120320, 24]] },
    Q6_K: { counted: [1315349664, 141004800, 615329280, [424120320, 24]], largest: [2456268256, 141004800, 1158266880, [424120320, 24]] },
    Q8_0: { counted: [1315349664, 141004800, 615329280, [424120320, 24]], largest: [2456268256, 141004800, 1158266880, [424120320, 24]] },
    FP16: { counted: [2455484608, 141004800, 1158266880, [424120320, 24]] },
  },
  'gpt-oss-120b': {
    Q4_K_M: { counted: [1698690848, 564019200, 615329280, [1696481280, 36]], largest: [3138207872, 564019200, 1158266880, [1696481280, 36]] },
    Q5_K_M: { counted: [1698690848, 564019200, 615329280, [1696481280, 36]], largest: [3138207872, 564019200, 1158266880, [1696481280, 36]] },
    Q6_K: { counted: [1698690848, 564019200, 615329280, [1696481280, 36]], largest: [3138207872, 564019200, 1158266880, [1696481280, 36]] },
    Q8_0: { counted: [1698690848, 564019200, 615329280, [1696481280, 36]], largest: [3138207872, 564019200, 1158266880, [1696481280, 36]] },
    FP16: { counted: [3137424768, 564019200, 1158266880, [1696481280, 36]] },
  },
  'Qwen 3.6 35B-A3B': {
    Q4_K_M: { counted: [2067978528, 220200960, 540344320, [486539264, 34, 522190848, 1, 486539264, 3, 522190848, 2]] },
    Q5_K_M: { counted: [2191145248, 285212672, 540344320, [589299712, 34, 654311424, 1, 589299712, 3, 654311424, 2]] },
    Q6_K: { counted: [2191145248, 285212672, 540344320, [660602880, 34, 725614592, 1, 660602880, 3, 725614592, 2]], largest: [1950144128, 285212672, 417177600, [725614592, 5, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 6]] },
    Q8_0: { counted: [2179594528, 285212672, 540344320, [855638016, 40]] },
    FP16: { counted: [4013701664, 536870912, 1017118720, [1610612736, 40]] },
  },
  'Qwen-AgentWorld-35B-A3B': {
    Q4_K_M: { counted: [2025659648, 220200960, 540344320, [486539264, 34, 522190848, 1, 486539264, 3, 522190848, 2]] },
    Q5_K_M: { counted: [2148826368, 285212672, 540344320, [589299712, 34, 654311424, 1, 589299712, 3, 654311424, 2]] },
    Q6_K: { counted: [2148826368, 285212672, 540344320, [660602880, 34, 725614592, 1, 660602880, 3, 725614592, 2]] },
    Q8_0: { counted: [2137275648, 285212672, 540344320, [855638016, 40]] },
    FP16: { counted: [3935010304, 536870912, 1017118720, [1610612736, 40]] },
  },
  'Gemma 4 26b A4B': {
    Q4_K_M: { counted: [2594487008, 285474816, 784334848, [475791872, 29, 555090432, 1]] },
    Q5_K_M: { counted: [2594487008, 348913664, 784334848, [618529280, 30]] },
    Q6_K: { counted: [2594487008, 416317440, 784334848, [685933056, 30]] },
    Q8_0: { counted: [2594487008, 539230208, 784334848, [808845824, 30]] },
    FP16: { counted: [4829151904, 1015021568, 1476395008, [1522532864, 30]] },
  },
  'Hy3': {
    Q4_K_M: { counted: [8837802240, 990904320, 278396928, [2349858816, 9, 2038431744, 2, 2349858816, 1, 2038431744, 2, 2349858816, 1, 2038431744, 2, 2349858816, 1, 2038431744, 2, 2349858816, 1, 2038431744, 2, 2349858816, 1, 2038431744, 2, 2349858816, 1, 2038431744, 2, 2349858816, 1, 2038431744, 2, 2349858816, 1, 2038431744, 2, 2349858816, 1, 2038431744, 2, 2349858816, 1, 2038431744, 2, 2651848704, 1, 2340421632, 2, 2651848704, 1, 2340421632, 2, 2651848704, 1, 2340421632, 2, 2651848704, 1, 2340421632, 2, 2651848704, 1, 2340421632, 2, 2651848704, 1, 2340421632, 2, 2651848704, 1, 2340421632, 2, 2651848704, 1, 2340421632, 2, 2651848704, 1, 2340421632, 2, 2651848704, 2, 2972712960, 8, 2651848704, 1]] },
    Q5_K_M: { counted: [8837802208, 1283457024, 340262912, [2651848704, 9, 2491416576, 2, 2651848704, 1, 2491416576, 2, 2651848704, 1, 2491416576, 2, 2651848704, 1, 2491416576, 2, 2651848704, 1, 2491416576, 2, 2651848704, 1, 2491416576, 2, 2651848704, 1, 2491416576, 2, 2651848704, 1, 2491416576, 2, 2651848704, 1, 2491416576, 2, 2651848704, 1, 2491416576, 1, 2651848704, 1, 2972712960, 1, 2812280832, 2, 2972712960, 1, 2812280832, 2, 2972712960, 1, 2812280832, 2, 2972712960, 1, 2812280832, 2, 2972712960, 1, 2812280832, 2, 2972712960, 1, 2812280832, 2, 2972712960, 1, 2812280832, 2, 2972712960, 1, 2812280832, 2, 2972712960, 1, 2812280832, 2, 2972712960, 1, 2812280832, 2, 2972712960, 2, 3557818368, 8, 2972712960, 1]] },
    Q6_K: { counted: [10586749120, 1283457024, 405995520, [3265265664, 10, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 1, 2972712960, 2, 3265265664, 10]] },
    Q8_0: { counted: [12947192224, 1283457024, 525860864, [3850371072, 79]] },
  },
  'Qwen 3.8 2.4T-A95B': {
    Q4_K_M: { counted: [30350127904, 7046430720, 1144258560, [16710107136, 11, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 2, 16710107136, 1, 14495514624, 1, 16710107136, 11]] },
    Q8_0: { counted: [51709450368, 9126805504, 2161377280, [27380416512, 92]] },
    FP16: { counted: [95920700352, 17179869184, 4068474880, [51539607552, 92]] },
  },
  'Laguna XS 2.1': {
    Q4_K_M: { counted: [1177371776, 220200960, 115605504, [522190848, 4, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 6]] },
    Q5_K_M: { counted: [1594082688, 220200960, 141295616, [589299712, 4, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 6]] },
    Q6_K: { counted: [1869527936, 285212672, 168591360, [725614592, 4, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 1, 660602880, 2, 725614592, 6]] },
    Q8_0: { counted: [2008868224, 285212672, 218365952, [855638016, 39]] },
    FP16: { counted: [3705287808, 536870912, 411041792, [1610612736, 39]] },
  },
  'Laguna S 2.1': {
    Q4_K_M: { counted: [2939662496, 660602880, 173408256, [1566572544, 5, 1358954496, 2, 1566572544, 1, 1358954496, 2, 1566572544, 1, 1358954496, 2, 1566572544, 1, 1358954496, 2, 1566572544, 1, 1358954496, 2, 1566572544, 1, 1358954496, 2, 1566572544, 1, 1358954496, 2, 1566572544, 1, 1358954496, 2, 1566572544, 1, 1358954496, 2, 1566572544, 1, 1358954496, 2, 1566572544, 1, 1358954496, 2, 1566572544, 1, 1358954496, 2, 1566572544, 7]], largest: [4050349824, 1610612736, 327548928, [1358954496, 39, 4831838208, 8]] },
    Q5_K_M: { counted: [3248472352, 660602880, 211943424, [1767899136, 5, 1660944384, 2, 1767899136, 1, 1660944384, 2, 1767899136, 1, 1660944384, 2, 1767899136, 1, 1660944384, 2, 1767899136, 1, 1660944384, 2, 1767899136, 1, 1660944384, 2, 1767899136, 1, 1660944384, 2, 1767899136, 1, 1660944384, 2, 1767899136, 1, 1660944384, 2, 1767899136, 1, 1660944384, 2, 1767899136, 1, 1660944384, 2, 1767899136, 1, 1660944384, 2, 1767899136, 7]], largest: [4050350752, 855638016, 327548928, [1767899136, 45, 1962934272, 2]] },
    Q6_K: { counted: [3795057152, 855638016, 252887040, [2176843776, 5, 1981808640, 2, 2176843776, 1, 1981808640, 2, 2176843776, 1, 1981808640, 2, 2176843776, 1, 1981808640, 2, 2176843776, 1, 1981808640, 2, 2176843776, 1, 1981808640, 2, 2176843776, 1, 1981808640, 2, 2176843776, 1, 1981808640, 2, 2176843776, 1, 1981808640, 2, 2176843776, 1, 1981808640, 2, 2176843776, 1, 1981808640, 2, 2176843776, 1, 1981808640, 2, 2176843776, 7]] },
    Q8_0: { counted: [4050350208, 855638016, 327548928, [2566914048, 47]] },
    FP16: { counted: [7489300992, 1610612736, 616562688, [4831838208, 47]] },
  },
  'GLM-5.3': {
    Q4_K_M: { counted: [10997939520, 2642411520, 535265280, [6266290176, 6, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 1, 5435817984, 2, 6266290176, 10]] },
    Q5_K_M: { counted: [12990267680, 2642411520, 654213120, [7071596544, 6, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 10]] },
    Q6_K: { counted: [15229431072, 2642411520, 780595200, [7927234560, 75]] },
    Q8_0: { counted: [20004749984, 3422552064, 1011056640, [10267656192, 75]] },
    FP16: { counted: [37206047264, 6442450944, 1903165440, [19327352832, 75]] },
  },
  'Nex-N2.5-mini': {
    Q4_K_M: { counted: [1377180064, 220200960, 286064640, [522190848, 5, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 6]], largest: [2148825216, 285212672, 540344320, [591396864, 1, 555745280, 2, 591396864, 1, 555745280, 2, 522190848, 1, 591396864, 1, 522190848, 2, 452984832, 21, 522190848, 1, 452984832, 3, 522190848, 1, 452984832, 3, 790626304, 1]] },
    Q5_K_M: { counted: [1520540064, 220200960, 349634560, [589299712, 5, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 1, 553648128, 2, 589299712, 6]], largest: [2148825216, 285212672, 540344320, [754974720, 5, 689963008, 1, 654311424, 1, 754974720, 1, 654311424, 2, 553648128, 21, 654311424, 1, 553648128, 3, 654311424, 1, 553648128, 3, 855638016, 1]] },
    Q6_K: { counted: [1672860064, 220200960, 417177600, [660602880, 40]], largest: [2148825216, 285212672, 540344320, [725614592, 1, 660602880, 38, 855638016, 1]] },
    Q8_0: { counted: [2148825216, 285212672, 540344320, [855638016, 40]] },
    FP16: { counted: [3935008800, 536870912, 1017118720, [1610612736, 40]] },
  },
  'Nex-N2.5-Pro': {
    Q4_K_M: { counted: [9789732832, 2281701376, 1080688640, [5251268608, 1, 4731174912, 2, 5251268608, 1, 4731174912, 11, 3623878656, 32, 4177526784, 1, 3623878656, 3, 4177526784, 1, 3623878656, 3, 4177526784, 1, 3623878656, 3, 6845104128, 1]] },
    Q5_K_M: { counted: [9789732960, 2281701376, 1080688640, [6039797760, 15, 4429185024, 32, 5234491392, 1, 4429185024, 3, 5234491392, 1, 4429185024, 3, 5234491392, 1, 4429185024, 3, 6845104128, 1]] },
    Q6_K: { counted: [9789733088, 2281701376, 1080688640, [6325010432, 15, 5284823040, 30, 5804916736, 8, 5284823040, 2, 5804916736, 1, 5284823040, 3, 6845104128, 1]] },
    Q8_0: { counted: [9789733024, 2281701376, 1080688640, [6845104128, 60]] },
  },
  'DeepSeek-V4-Pro': {
    Q4_K_M: { counted: [14548282304, 0, 521256960, []] },
  },
  'Muse Spark Open': {
    Q4_K_M: { counted: [16079828832, 3523215360, 931037184, [8355053568, 7, 7247757312, 2, 8355053568, 1, 7247757312, 2, 8355053568, 1, 7247757312, 2, 8355053568, 1, 7247757312, 2, 8355053568, 1, 7247757312, 2, 8355053568, 1, 7247757312, 2, 8355053568, 1, 7247757312, 2, 8355053568, 1, 7247757312, 2, 8355053568, 1, 7247757312, 2, 8355053568, 1, 7247757312, 2, 8355053568, 1, 7247757312, 2, 8355053568, 1, 7247757312, 2, 8355053568, 1, 7247757312, 2, 8355053568, 1, 7247757312, 2, 8355053568, 1, 7247757312, 2, 8355053568, 1, 7247757312, 2, 8355053568, 8]] },
    Q5_K_M: { counted: [17218582208, 3523215360, 1137934336, [9428795392, 7, 8858370048, 2, 9428795392, 1, 8858370048, 2, 9428795392, 1, 8858370048, 2, 9428795392, 1, 8858370048, 2, 9428795392, 1, 8858370048, 2, 9428795392, 1, 8858370048, 2, 9428795392, 1, 8858370048, 2, 9428795392, 1, 8858370048, 2, 9428795392, 1, 8858370048, 2, 9428795392, 1, 8858370048, 2, 9428795392, 1, 8858370048, 2, 9428795392, 1, 8858370048, 2, 9428795392, 1, 8858370048, 2, 9428795392, 1, 8858370048, 2, 9428795392, 1, 8858370048, 2, 9428795392, 1, 8858370048, 2, 9428795392, 8]] },
    Q6_K: { counted: [18428537184, 3523215360, 1357762560, [10569646080, 62]] },
    Q8_0: { counted: [21096684256, 4563402752, 1758625792, [13690208256, 62]] },
    FP16: { counted: [39226370080, 8589934592, 3310354432, [25769803776, 62]] },
  },
  'Mellum2.1-12B-A2.5B-Thinking': {
    Q4_K_M: { counted: [545141024, 140378112, 127401984, [289013760, 3, 239468544, 2, 289013760, 1, 239468544, 2, 289013760, 1, 239468544, 2, 289013760, 1, 239468544, 2, 289013760, 1, 239468544, 2, 289013760, 1, 239468544, 2, 289013760, 1, 239468544, 2, 289013760, 5]], largest: [893008608, 140378112, 240648192, [289013760, 1, 323076096, 2, 273530880, 2, 323076096, 1, 255983616, 1, 239468544, 1, 289013760, 1, 239468544, 2, 289013760, 1, 239468544, 2, 289013760, 1, 239468544, 2, 289013760, 1, 239468544, 2, 289013760, 1, 239468544, 2, 289013760, 4, 389136384, 1]] },
    Q5_K_M: { counted: [893008608, 140378112, 240648192, [322043904, 1, 371589120, 2, 330301440, 2, 371589120, 1, 330301440, 1, 280756224, 1, 322043904, 1, 280756224, 2, 322043904, 1, 280756224, 2, 322043904, 1, 280756224, 2, 322043904, 1, 280756224, 2, 322043904, 1, 280756224, 2, 322043904, 4, 421134336, 1]] },
    Q6_K: { counted: [694163744, 140378112, 185794560, [357138432, 28]], largest: [893008608, 140378112, 240648192, [389136384, 7, 357138432, 14, 389136384, 1, 357138432, 5, 421134336, 1]] },
    Q8_0: { counted: [893008160, 140378112, 240648192, [421134336, 28]] },
    FP16: { counted: [1662728480, 264241152, 452984832, [792723456, 28]] },
  },
  'Flint': {
    Q4_K_M: { counted: [1111849824, 220200960, 172965888, [522190848, 4, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 8]], largest: [1808659680, 285212672, 326713344, [591396864, 10, 452984832, 24, 486539264, 4, 452984832, 8, 855638016, 1]] },
    Q5_K_M: { counted: [1808659680, 285212672, 326713344, [754974720, 10, 553648128, 24, 654311424, 3, 589299712, 1, 553648128, 8, 855638016, 1]] },
    Q6_K: { counted: [1420303200, 220200960, 252241920, [660602880, 47]], largest: [1808659680, 285212672, 326713344, [790626304, 10, 660602880, 24, 725614592, 8, 660602880, 4, 855638016, 1]] },
    Q8_0: { counted: [1759376832, 285212672, 326713344, [855638016, 47]] },
    FP16: { counted: [3262690784, 536870912, 614989824, [1610612736, 47]] },
  },
  'Sarvam-105B-1711-BF16': {
    Q4_K_M: { counted: [3283999712, 880803840, 603979776, [2088763392, 3, 1811939328, 2, 2088763392, 1, 1811939328, 2, 2088763392, 1, 1811939328, 2, 2088763392, 1, 1811939328, 2, 2088763392, 1, 1811939328, 2, 2088763392, 1, 1811939328, 2, 2088763392, 1, 1811939328, 2, 2088763392, 1, 1811939328, 2, 2088763392, 5]] },
    Q5_K_M: { counted: [3752713152, 880803840, 738197504, [2357198848, 3, 2214592512, 2, 2357198848, 1, 2214592512, 2, 2357198848, 1, 2214592512, 2, 2357198848, 1, 2214592512, 2, 2357198848, 1, 2214592512, 2, 2357198848, 1, 2214592512, 2, 2357198848, 1, 2214592512, 2, 2357198848, 1, 2214592512, 2, 2357198848, 5]] },
    Q6_K: { counted: [4283751136, 880803840, 880803840, [2642411520, 31]] },
    Q8_0: { counted: [5482404736, 1140850688, 1140850688, [3422552064, 31]] },
  },
  'Qwen4-35B-A3B': {
    Q4_K_M: { counted: [2611609888, 220200960, 349634560, [469762048, 8, 486539264, 24, 589299712, 8]], largest: [2601001248, 285212672, 540344320, [591396864, 4, 522190848, 3, 591396864, 1, 522190848, 2, 452984832, 21, 522190848, 1, 452984832, 3, 522190848, 1, 452984832, 3, 790626304, 1]] },
    Q5_K_M: { counted: [2435597088, 220200960, 349634560, [589299712, 40]] },
    Q6_K: { counted: [2630902048, 285212672, 417177600, [589299712, 16, 660602880, 24]], largest: [2601001248, 285212672, 540344320, [790626304, 9, 725614592, 1, 660602880, 21, 725614592, 1, 660602880, 3, 725614592, 1, 660602880, 3, 855638016, 1]] },
    Q8_0: { counted: [2611240992, 285212672, 540344320, [855638016, 40]] },
    FP16: { counted: [4797829600, 536870912, 1017118720, [1610612736, 40]] },
  },
  'MiniCPM5-15B-A2.5B': {
    Q4_K_M: { counted: [759060896, 137625600, 150405120, [326369280, 2, 283115520, 2, 326369280, 1, 283115520, 2, 326369280, 1, 283115520, 2, 326369280, 1, 283115520, 2, 326369280, 1, 283115520, 2, 326369280, 1, 283115520, 2, 326369280, 1, 283115520, 2, 326369280, 5]], largest: [1248720160, 178257920, 284098560, [369623040, 2, 347340800, 2, 326369280, 2, 283115520, 20, 494141440, 1]] },
    Q5_K_M: { counted: [1248720160, 178257920, 284098560, [471859200, 2, 431226880, 3, 408944640, 1, 346030080, 20, 534773760, 1]] },
    Q6_K: { counted: [1248720160, 178257920, 284098560, [494141440, 6, 412876800, 14, 453509120, 1, 412876800, 5, 534773760, 1]] },
    Q8_0: { counted: [1248720928, 178257920, 284098560, [534773760, 27]] },
    FP16: { counted: [2314336288, 335544320, 534773760, [1006632960, 27]] },
  },
  'Flint v1.1': {
    Q4_K_M: { counted: [1770910688, 150994944, 326713344, [452984832, 47]], largest: [1808659744, 285212672, 326713344, [591396864, 10, 452984832, 24, 486539264, 4, 452984832, 8, 855638016, 1]] },
    Q5_K_M: { counted: [1808659744, 285212672, 326713344, [754974720, 10, 553648128, 24, 654311424, 3, 589299712, 1, 553648128, 8, 855638016, 1]] },
    Q6_K: { counted: [1808659744, 285212672, 326713344, [790626304, 10, 660602880, 24, 725614592, 8, 660602880, 4, 855638016, 1]] },
    Q8_0: { counted: [1808659424, 285212672, 326713344, [855638016, 47]] },
    FP16: { counted: [3311973344, 536870912, 614989824, [1610612736, 47]] },
  },
  'Nemotron-Cascade-3-30B-A3B': {
    Q4_K_M: { counted: [1654192384, 678494208, 242221056, [1117519872, 2, 878051328, 2, 1117519872, 1, 878051328, 2, 1117519872, 1, 878051328, 2, 1117519872, 1, 878051328, 2, 1117519872, 1, 878051328, 2, 1117519872, 1, 878051328, 2, 1117519872, 4]] },
    Q5_K_M: { counted: [1722048256, 678494208, 264241152, [1157431296, 2, 957874176, 2, 1157431296, 1, 957874176, 2, 1157431296, 1, 957874176, 2, 1157431296, 1, 957874176, 2, 1157431296, 1, 957874176, 2, 1157431296, 1, 957874176, 2, 1157431296, 4]] },
    Q6_K: { counted: [1968430336, 678494208, 374341632, [1356988416, 23]] },
    Q8_0: { counted: [2000428288, 678494208, 374341632, [1356988416, 23]] },
    FP16: { counted: [3727253216, 1277165568, 704643072, [2554331136, 23]] },
  },
  'GLM-5.4': {
    Q4_K_M: { counted: [19124507488, 1811939328, 780595200, [5435817984, 75]] },
    Q5_K_M: { counted: [12777386496, 2642411520, 654213120, [7071596544, 10, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2, 7071596544, 1, 6643777536, 2]] },
    Q6_K: { counted: [14985576544, 2642411520, 780595200, [7927234560, 75]] },
    Q8_0: { counted: [19112403776, 3422552064, 1011056640, [10267656192, 75]] },
  },
  'Hy4.1-flash': {
    Q4_K_M: { counted: [7614307520, 830472192, 394395648, [1925185536, 3, 1962934272, 1, 2113929216, 22, 2189426688, 1, 2491416576, 10, 2113929216, 4]] },
    Q5_K_M: { counted: [7614307520, 990904320, 394395648, [2651848704, 4, 2491416576, 2, 2651848704, 1, 2491416576, 2, 2651848704, 1, 2491416576, 2, 2651848704, 1, 2491416576, 2, 2651848704, 1, 2491416576, 2, 2651848704, 1, 2491416576, 2, 2651848704, 1, 2491416576, 2, 2651848704, 1, 2491416576, 2, 2651848704, 1, 2491416576, 2, 2651848704, 1, 2491416576, 2, 2651848704, 1, 2491416576, 1, 2651848704, 6]], largest: [7265033792, 990904320, 394395648, [2651848704, 7, 2491416576, 33, 2972712960, 1]] },
    Q6_K: { counted: [7614307520, 990904320, 394395648, [2972712960, 41]], largest: [7265156800, 1283457024, 394395648, [3557818368, 10, 2972712960, 20, 3265265664, 3, 2972712960, 7, 3850371072, 1]] },
    Q8_0: { counted: [7614307296, 1283457024, 394395648, [3850371072, 41]], largest: [7239167552, 1283457024, 394395648, [3850371072, 41]] },
    FP16: { counted: [14151277696, 2415919104, 742391808, [7247757312, 41]] },
  },
  'Inkling 2 Mini': {
    Q4_K_M: { counted: [1339787232, 467140608, 492106752, [573309952, 20, 828112896, 4]], largest: [1343619136, 557383680, 492106752, [918355968, 1, 828112896, 2, 700710912, 2, 743178240, 1, 615776256, 2, 743178240, 1, 615776256, 2, 743178240, 1, 615776256, 2, 743178240, 1, 615776256, 2, 743178240, 1, 615776256, 2, 743178240, 4]] },
    Q5_K_M: { counted: [894426240, 467140608, 318422016, [828112896, 6, 721944576, 2, 828112896, 1, 721944576, 2, 828112896, 1, 721944576, 2, 828112896, 1, 721944576, 2, 828112896, 1, 721944576, 2, 828112896, 1, 721944576, 2, 828112896, 1]], largest: [1343619136, 721944576, 492106752, [1082916864, 2, 918355968, 1, 812187648, 2, 828112896, 1, 721944576, 2, 828112896, 1, 721944576, 2, 828112896, 1, 721944576, 2, 828112896, 1, 721944576, 2, 828112896, 1, 721944576, 2, 828112896, 4]] },
    Q6_K: { counted: [1069362400, 557383680, 379935360, [918355968, 24]], largest: [1343619136, 721944576, 492106752, [1082916864, 5, 918355968, 19]] },
    Q8_0: { counted: [1337987776, 721944576, 492106752, [1082916864, 24]] },
    FP16: { counted: [2377829056, 1358954496, 926318592, [2038431744, 24]] },
  },
  'NemoChonk Nano 95B': {
    Q4_K_M: { counted: [4611273120, 855638016, 855638016, [1711276032, 28]], largest: [2882771456, 1321205760, 452984832, [2227175424, 2, 1811939328, 1, 2227175424, 1, 1811939328, 2, 2227175424, 1, 1811939328, 1, 2227175424, 1, 1811939328, 4, 2227175424, 1, 1811939328, 1, 2227175424, 1, 1811939328, 2, 2227175424, 1, 1811939328, 1, 2227175424, 1, 1811939328, 4, 2227175424, 3]] },
    Q5_K_M: { counted: [4611273120, 855638016, 855638016, [1711276032, 28]] },
    Q6_K: { counted: [4611273120, 855638016, 855638016, [1711276032, 28]] },
    Q8_0: { counted: [4611273120, 855638016, 855638016, [1711276032, 28]] },
    FP16: { counted: [8659786144, 855638016, 1610612736, [1711276032, 28]] },
  },
  'Qwen3.8-Flash-Next': {
    Q4_K_M: { counted: [3510643520, 891289600, 357580800, [1835008000, 6, 1520435200, 2, 1835008000, 1, 1520435200, 2, 1835008000, 1, 1520435200, 2, 1835008000, 1, 1520435200, 2, 1835008000, 1, 1520435200, 2, 1835008000, 1, 1520435200, 2, 1835008000, 1, 1520435200, 2, 1835008000, 1, 1520435200, 2, 1835008000, 1, 1520435200, 2, 1835008000, 1, 1520435200, 2, 1835008000, 1, 1520435200, 2, 1835008000, 1, 1520435200, 2, 1835008000, 7]] },
    Q5_K_M: { counted: [3976153920, 891289600, 437043200, [2044723200, 6, 1782579200, 2, 2044723200, 1, 1782579200, 2, 2044723200, 1, 1782579200, 2, 2044723200, 1, 1782579200, 2, 2044723200, 1, 1782579200, 2, 2044723200, 1, 1782579200, 2, 2044723200, 1, 1782579200, 2, 2044723200, 1, 1782579200, 2, 2044723200, 1, 1782579200, 2, 2044723200, 1, 1782579200, 2, 2044723200, 1, 1782579200, 2, 2044723200, 1, 1782579200, 2, 2044723200, 7]] },
    Q6_K: { counted: [4349883328, 891289600, 521472000, [2267545600, 48]] },
    Q8_0: { counted: [4803639328, 891289600, 675430400, [2673868800, 48]] },
    FP16: { counted: [8766130176, 1677721600, 1271398400, [5033164800, 48]] },
  },
  'GLM-5.3-Flash': {
    Q4_K_M: { counted: [9617450464, 1981808640, 674037760, [5322571776, 8, 4076863488, 22, 4699717632, 5, 4378853376, 1, 4699717632, 1, 4378853376, 2, 4076863488, 1, 4699717632, 1, 4076863488, 1]] },
    Q5_K_M: { counted: [9617450592, 2566914048, 674037760, [6794772480, 8, 4982833152, 22, 5888802816, 1, 5303697408, 1, 5888802816, 1, 5303697408, 3, 5888802816, 1, 5303697408, 2, 4982833152, 1, 5888802816, 1, 4982833152, 1]] },
    Q6_K: { counted: [9617450688, 2566914048, 674037760, [7115636736, 8, 5945425920, 22, 6530531328, 2, 7115636736, 1, 6530531328, 9]] },
    Q8_0: { counted: [9176016256, 2566914048, 674037760, [7700742144, 42]] },
    FP16: { counted: [17065158496, 4831838208, 1268776960, [14495514624, 42]] },
  },
};
// 'ollama run <이름>'이 받는 파일(2026-12-31, registry.ollama.ai의 목록과 파일 머리글) — 이름만으로 답할 때의 파일과 다르다. 같은 스크립트가 만든다.
//  tier 이 파일로 답할 단계 · format 우리 단계에 없는 형식의 이름 · file [이름, 파일 바이트, 입력 단어표, 낱말 표] · encoder 따로 받는 이미지 인코더(세지 않는다) · split 위 표와 같은 층별 크기
const OLLAMA_FILES = {
  'Qwen 3.8 27B': { tier: 'Q4_K_M', file: ['ollama.com/library/qwen3.8:27b', 16810714464, 715161600], encoder: 931146016 },
  'Qwen 3.6 27B': { tier: 'Q4_K_M', file: ['ollama.com/library/qwen3.6:27b', 16837919680, 715161600], encoder: 931145568 },
  'Qwen 3.6 35B-A3B': { tier: 'Q4_K_M', file: ['ollama.com/library/qwen3.6:35b', 21718480960, 286064640], encoder: 902821728, split: [1406711872, 220200960, 286064640, [522190848, 5, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 6]] },
  'Qwen4-35B-A3B': { tier: 'Q4_K_M', file: ['ollama.com/library/qwen4:35b-a3b', 36078191648, 286064640, 14080315392], encoder: 902822112, split: [1686107168, 220200960, 286064640, [522190848, 5, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 6]] },
  'Gemma 4 e2b': { tier: 'Q4_K_M', file: ['ollama.com/library/gemma4:e2b', 3502493472, 0, 1926758400], encoder: 986833664, draft: 97817696 },
  'Gemma 4 e4b': { tier: 'Q4_K_M', file: ['ollama.com/library/gemma4:e4b', 5493439296, 0, 2312110080], encoder: 991552256, draft: 98653280 },
  'Gemma 4 12b': { tier: 'Q4_K_M', file: ['ollama.com/library/gemma4:12b', 7381383680], encoder: 175115616, draft: 465109152 },
  'Gemma 4 26b A4B': { tier: 'Q4_K_M', file: ['ollama.com/library/gemma4:26b', 17074419072], encoder: 1194828128, draft: 461766752, split: [2594486656, 348913664, 784334848, [475791872, 9, 539230720, 1, 475791872, 5, 539230720, 1, 475791872, 13, 555090432, 1]] },
  'Gemma 4 31b': { tier: 'Q4_K_M', file: ['ollama.com/library/gemma4:31b', 18670033120], encoder: 1200726368, draft: 514687072 },
  'gpt-oss-20b': { tier: 'Q4_K_M', format: 'MXFP4', file: ['ollama.com/library/gpt-oss:20b', 13793422816, 1158266880], split: [2456268256, 141004800, 1158266880, [424120320, 24]] },
  'gpt-oss-120b': { tier: 'Q4_K_M', format: 'MXFP4', file: ['ollama.com/library/gpt-oss:120b', 65369800832, 1158266880], split: [3138207872, 564019200, 1158266880, [1696481280, 36]] },
  'Llama-3.2-3B-Instruct': { tier: 'Q4_K_M', file: ['ollama.com/library/llama3.2:3b', 2019377376] },
  'Llama-3.2-1B-Instruct': { tier: 'Q8_0', file: ['ollama.com/library/llama3.2:1b', 1321082688] },
  'Llama-3.1-8B-Instruct': { tier: 'Q4_K_M', file: ['ollama.com/library/llama3.1:8b', 4920738944, 295501824] },
  'Qwen3-0.6B': { tier: 'Q4_K_M', file: ['ollama.com/library/qwen3:0.6b', 522640096, 87515136] },
  'Qwen3-1.7B': { tier: 'Q4_K_M', file: ['ollama.com/library/qwen3:1.7b', 1359279776, 175030272] },
  'Gemma-3-1B-it': { tier: 'Q4_K_M', file: ['ollama.com/library/gemma3:1b', 806058400] },
  'GLM-4.7-Flash': { tier: 'Q4_K_M', file: ['ollama.com/library/glm-4.7-flash:latest', 19019269280, 178421760], split: [1448117408, 165150720, 178421760, [391643136, 2, 339738624, 1, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 2, 391643136, 1, 339738624, 1, 391643136, 26]] },
  'Granite-4.2-30B': { tier: 'Q4_K_M', file: ['ollama.com/library/granite4.2:30b', 17721455328, 231211008] },
  'Flint': { tier: 'Q4_K_M', format: 'NVFP4', file: ['ollama.com/library/flint:latest', 22863084160, 614989824], split: [957662848, 150994944, 614989824, [452987904, 47]] },
  'Laguna XS 2.1': { tier: 'Q4_K_M', file: ['ollama.com/library/laguna-xs-2.1:latest', 20274300032, 115605504], split: [1177371776, 220200960, 115605504, [522190848, 4, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 1, 452984832, 2, 522190848, 6]] },
  'Laguna S 2.1': { tier: 'Q4_K_M', file: ['ollama.com/library/laguna-s-2.1:latest', 96031829760, 327548928], split: [4050349824, 1610612736, 327548928, [1358954496, 39, 4831838208, 8]] },
  'Muse-Glimmer-1.5-30B': { tier: 'Q4_K_M', file: ['ollama.com/library/muse-glimmer:30b', 16756681056, 756467712], encoder: 1400328928 },
  'Inkling 2 Mini': { tier: 'Q4_K_M', format: 'IQ4_NL', file: ['ollama.com/library/inkling-2-mini:latest', 17627940768, 492106752], encoder: 641805984, draft: 749371936, split: [1337988000, 721944576, 492106752, [573308928, 20, 1082916864, 4]] },
};
for (const m of MODELS) {
  if (PUBLIC_GGUF[m.name]) m.ggufFiles = PUBLIC_GGUF[m.name];
  if (PUBLIC_GGUF_RAM_SPLIT[m.name]) m.ggufRamSplit = PUBLIC_GGUF_RAM_SPLIT[m.name];
  if (OLLAMA_FILES[m.name]) m.ollama = OLLAMA_FILES[m.name];
}

// 카탈로그 표시 순서(최신·화제순). MODELS 배열은 ?m= 공유링크 때문에 append-only라
// 배열 순서 == 표시 순서가 더 이상 성립하지 않는다. 이 목록이 표시 순서의 단일 출처다.
// 여기 없는 그룹은 뒤에 배열 순서대로 붙는다(신규 그룹 추가를 잊어도 사라지지 않게).
export const MODEL_GROUP_ORDER = [
  'Qwen4', 'NemoChonk', 'Inkling', 'Nemotron', 'Nanbeige', 'Aion', 'Sarvam', 'Flint', 'Mellum', 'DeepSeek', 'Muse', 'Nex', 'Granite', 'Spark', 'Qwen 3.8', 'Laguna', 'GLM', 'gpt-oss', 'Qwen 3.6', 'Qwen3.5',
  'Hunyuan', 'Gemma 4', 'Llama', 'MiniCPM', 'Draft',
];

// 그룹 단위로 묶어 표시 순서대로 반환 — 드롭다운(ControlBar/GpuControlBar) 공용.
export function groupedForDisplay(models) {
  const groups = [];
  for (const m of models) {
    let g = groups.find((x) => x.group === m.group);
    if (!g) { g = { group: m.group, items: [] }; groups.push(g); }
    g.items.push(m);
  }
  const rank = (g) => { const i = MODEL_GROUP_ORDER.indexOf(g); return i === -1 ? MODEL_GROUP_ORDER.length : i; };
  return groups.sort((a, b) => rank(a.group) - rank(b.group) || groups.indexOf(a) - groups.indexOf(b));
}

// 로컬에서 돌릴 수 있는(시뮬 대상) 모델만
export const LOCAL_MODELS = MODELS.filter((m) => !m.isCloud);

// ===== 맥북/맥 RAM 옵션 (통합메모리 GB) =====
// M1–M6 전세대 + Ultra/Studio. fit엔 통합메모리 GB만 영향(대역폭은 chipBandwidth = dormant speed용).
// Track A(Apple newsroom+Wikipedia) ∥ Track B(Codex) 이중검증(2026-07-09, 일치). M4 Ultra는 미출시 — 2026-08-25 기준 최신 Ultra는 M5 Ultra.
// 출처: Apple Newsroom 각 세대 발표 + support.apple.com 스펙 + Wikipedia Apple_M1..M4.
// 2026-08-27 추가(M6 · M5 Ultra) — 2026-08-25 Apple 발표, 출하 2026-09-22. 1차 출처 직접 확인:
//   뉴스룸 https://www.apple.com/newsroom/2026/08/apple-introduces-m6-and-m5-ultra-for-a-big-leap-in-performance-and-ai-compute/
//   기술사양 https://www.apple.com/mac-mini/specs/ · https://www.apple.com/mac-studio/specs/
// ⚠️ 최대 통합메모리는 안 늘었다: M6 32GB = M4·M5와 동일 / M5 Ultra 512GB = M3 Ultra와 동일 → fit 판정 불변, 바뀐 건 대역폭뿐.
export const MACBOOK_RAM_GROUPS = {
  'M6': [16, 24, 32], // Mac mini(2026). 최대 32GB — M4·M5와 동일. 대역폭만 용량 연동(16GB 153 / 24·32GB 170) → chipBandwidth 참조
  'M5': [16, 24, 32], // MacBook Air/Pro 14" (Wikipedia Apple_M5 ∥ Codex 트랙 교차확인 2026-07-09)
  'M5 Pro': [24, 48, 64], // Mac mini 기술사양 재확인 2026-08-27 (24 base / 48 / 64)
  'M5 Max': [36, 48, 64, 128], // Mac Studio 기술사양 재확인 2026-08-27 (36=32코어GPU / 48·64·128=40코어GPU)
  // ⚠️ 512GB 의도적 제외 — 2026-08-27 apple.com/shop/buy-mac/mac-studio 실측: M5 Ultra는 96GB·256GB만 예약 가능하고
  //    512GB는 예약조차 안 됨. Apple 뉴스룸 원문(1차 출처) "Mac Studio with 512GB of unified memory is coming in late October."
  //    가격 미공개. 실제 판매 시작되면 512 추가할 것. ⚠️ Sol 크로스리뷰는 "공식 카탈로그면 512를 남기고 가용성 메타데이터를 붙이라"며 반대함 — 사용자 결정으로 제외 유지.
  //    (512GB 티어 자체는 M3 Ultra로 이미 선택 가능 — fit 수학은 동일)
  'M5 Ultra': [96, 256], // Mac Studio(2026). 128GB 옵션 없음(96 다음이 256) — 예약 가능 구성만 등재
  'M4': [16, 24, 32],
  'M4 Pro': [24, 48, 64],
  'M4 Max': [36, 48, 64, 128],
  'M3': [8, 16, 24],
  'M3 Pro': [18, 36],
  'M3 Max': [36, 48, 64, 96, 128],
  'M3 Ultra': [96, 256, 512], // Mac Studio — 최대 512GB(개인용 최대)
  'M2': [8, 16, 24],
  'M2 Pro': [16, 32],
  'M2 Max': [32, 64, 96],
  'M2 Ultra': [64, 128, 192], // Mac Studio/Pro — 최대 192GB
  'M1': [8, 16],
  'M1 Pro': [16, 32],
  'M1 Max': [32, 64],
  'M1 Ultra': [64, 128],
};

// ===== 정밀도(양자화) 옵션 =====
export const QUANT_OPTIONS = [
  { bits: 4, label: '4bit', sub: 'NVFP4 / Q4 — 가장 작음' },
  { bits: 8, label: '8bit', sub: 'MXFP8 / Q8 — 권장 균형' },
  { bits: 16, label: '16bit', sub: 'BF16 — 원본 정밀도' },
];

// ============================================================================
//  NVIDIA GPU 모드 (로드맵 #7) — 컨슈머 단일 RTX 카드 fit + 온-GPU tok/s
//  ⚠️ 정확도 규율: 모든 수치엔 출처 ≥2 (CLAUDE.md). 데이터 무결성 테스트(engine.gpu.test.js)가
//     출처<2 / CONFLICT 행을 fail시킨다. 아래는 이중트랙(Claude hw-crawler ∥ Codex) 검증 데이터.
// ============================================================================

// GPU 레지스트리 — vramGB(공식), bandwidthGBs(메모리 대역폭, 속도 추정용).
// VRAM은 NVIDIA 공식, 대역폭은 NVIDIA 백서/Wikipedia 스펙표/리뷰 교차검증(전부 ≥2 출처 일치 VERIFIED).
// 출처 = Track A(Claude hw-crawler) 1개 + Track B(Codex 독립) 1개 — 두 독립 트랙이 값 일치 확인(2026-06-04 리콘실, CONFLICT 0).
const NV_BLACKWELL = 'https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf'; // Track B 1차
const WIKI40 = 'https://en.wikipedia.org/wiki/GeForce_RTX_40_series';
const WIKI30 = 'https://en.wikipedia.org/wiki/GeForce_30_series';
// 모든 행 2026-06-04 이중트랙(Claude hw-crawler ∥ Codex 독립) 리콘실 검증, CONFLICT 0.
const GPU_VERIFIED_AT = '2026-06-04';
const GPU_TRACKS = ['claude-hw-crawler', 'codex-independent']; // 독립 검증 트랙 2종
  // 통합 메모리 reserve — 맥 경로(OS 몫 + 런타임 고정 2GB)와 같은 구조를 GB10 실측으로 채운다.
  //   reserve = (128 − OS가 보는 총량) + DGX OS 유휴 사용량 + 런타임 고정분
  // NVIDIA는 GPU 전용 고정 할당이 없다고 명시한다("share the same physical memory space without a fixed carve-out",
  //   https://docs.nvidia.com/dgx/dgx-spark-porting-guide/overview.html) — 맥의 GPU wired limit 같은 상한은 없고, OS가 보는 총량이 곧 CUDA 총량이다.
const GB10_128GB_UNIFIED = Object.freeze({
    environment: 'dgx-os-unified',
    // OS·CUDA가 보는 총량(GiB). /proc/meminfo MemTotal = cuDeviceTotalMem = torch mem_get_info total, DGX OS 7.6 / 커널 6.17 실측:
    //   127,599,376 kB·127,535,276 kB(기기 2대, MemTotal×1024 = cuDeviceTotalMem) — https://github.com/midagedev/bloomery/issues/13 (2026-10-10)
    //   127,600,524 kB — https://raw.githubusercontent.com/vllm-project/vllm-omni/main/recipes/MiniMaxAI/MiniMax-H3-Spark-GB10.md
    //   torch.cuda.mem_get_info total 121.69 GiB — https://forums.developer.nvidia.com/t/driver-issue-with-580-178-04/383859 (2026-09-21)
    //   "121.7 GiB visible to the OS and to CUDA"(GIGABYTE ATOM, DGX OS 7.6.0) — https://www.back2gaming.com/review/gigabyte-ai-top-atom-128gb-dgx-spark/
    // ⚠ 더 낮은 관측: 초기 DGX OS·4K 페이지 커널·일부 OEM 초기 펌웨어는 119.5–119.7 GiB(약 2 GiB 적음 —
    //   https://simonwillison.net/2025/Oct/14/nvidia-dgx-spark/ · https://github.com/emjotde/spark-ram-reclaim). 전제 문구로 고지한다.
    osVisibleGB: 121.69,
    // DGX OS 유휴 시 새 프로세스가 못 쓰는 양(MemTotal − MemAvailable, GiB): 헤드리스 2대 4.8–5.1(bloomery #13) ·
    //   free -h 121Gi total / 117Gi available ≈ 4(https://aaif.io/blog/running-goose-fully-offline-on-a-dgx-spark) ·
    //   GNOME 데스크톱 ~116 available vs 서버 ~118(https://technotim.com/posts/ubuntu-gb10/). 대표값 5.0 — 데스크톱(기본)과 헤드리스 사이.
    osIdleGB: 5.0,
    // 추론 프로세스 고정분(CUDA 컨텍스트 + 프로세스 host 메모리 + 고정 버퍼). 통합 메모리에서는 host 몫도 같은 풀이라
    // 맥 경로의 고정 런타임 2GB(calcRuntimeOverhead fixed)를 그대로 쓴다 — GB10 전용 실측이 아닌 엔진 추정치다.
    //   방향 확인: torch CUDA 컨텍스트가 떠 있는 유휴 상태에서 available 115.52 / 121.69 GiB(차 6.17 GiB, 위 forum 383859) — OS 유휴 ~4–5 GiB보다 1–2 GiB 큼.
    runtimeFixedGB: 2.0,
    sources: {
      osVisibleGB: [
        'https://github.com/midagedev/bloomery/issues/13',
        'https://forums.developer.nvidia.com/t/driver-issue-with-580-178-04/383859',
        'https://www.back2gaming.com/review/gigabyte-ai-top-atom-128gb-dgx-spark/',
      ],
      osIdleGB: [
        'https://github.com/midagedev/bloomery/issues/13',
        'https://aaif.io/blog/running-goose-fully-offline-on-a-dgx-spark',
        'https://technotim.com/posts/ubuntu-gb10/',
      ],
    },
    estimates: { runtimeFixedGB: 'engine runtime constant shared with the Apple unified-memory path; not a GB10 measurement' },
  });

// 2026-12-31 추가 — 스팀 하드웨어 조사(2026-11)에 나오는 카드와 로컬 LLM에 많이 쓰는 작업용·서버 카드.
// 한 줄 = [이름, 계열, GB, GB/s, 메모리 출처, 대역폭 출처, 별칭]. 두 출처의 숫자가 같을 때만 넣었다.
// 'Laptop'은 데스크톱과 다른 칩이고 메모리도 다르다(RTX 4090 24GB ↔ RTX 4090 Laptop 16GB).
const NV_COMPARE = 'https://www.nvidia.com/en-us/geforce/graphics-cards/compare/';
const NV_LAPTOPS = 'https://www.nvidia.com/en-us/geforce/laptops/compare/';
const NV_LAPTOPS_50 = 'https://www.nvidia.com/en-us/geforce/laptops/50-series/';
const AMD_SPECS = 'https://www.amd.com/en/products/specifications/graphics.html';
const WIKI = 'https://en.wikipedia.org/wiki/';
const TC = 'https://technical.city/en/';
const NBC = 'https://www.notebookcheck.net/';
const TOMS = 'https://www.tomshardware.com/';
// 같은 이름으로 더 작은 용량도 팔린 카드 — 용량을 적어야 확정한다: RX 580(4·8GB) https://www.sapphiretech.com/en/consumer/pulse-rx-580-4g-g5
// Tesla P100 PCIe(12·16GB) https://www.nvidia.com/en-au/data-center/tesla-p100/
const ALSO_SOLD_SMALLER = new Set(['RX 580 8GB', 'Tesla P100 16GB']);
const CARDS_2026_12 = [
  ['RTX 4070 SUPER', '40', 12, 504, [NV_COMPARE, WIKI + 'GeForce_RTX_40_series'], [WIKI + 'GeForce_RTX_40_series', NBC + 'NVIDIA-GeForce-RTX-4070-SUPER-Desktop-GPU-Benchmarks-and-Specs.793708.0.html']],
  ['RTX 4060', '40', 8, 272, [NV_COMPARE, TOMS + 'reviews/nvidia-geforce-rtx-4060-review-asus-dual'], [TOMS + 'reviews/nvidia-geforce-rtx-4060-review-asus-dual', WIKI + 'GeForce_RTX_40_series']],
  ['RTX 3080 Ti', '30', 12, 912, [NV_COMPARE, TOMS + 'news/nvidia-geforce-rtx-3080-ti-review'], [TOMS + 'news/nvidia-geforce-rtx-3080-ti-review', WIKI + 'GeForce_RTX_30_series']],
  ['RTX 3070 Ti', '30', 8, 608, [NV_COMPARE, WIKI + 'GeForce_RTX_30_series'], [WIKI + 'GeForce_RTX_30_series', NBC + 'NVIDIA-GeForce-RTX-3070-Ti-GPU-Benchmarks-and-Specs.679246.0.html']],
  ['RTX 3070', '30', 8, 448, [NV_COMPARE, TOMS + 'reviews/nvidia-geforce-rtx-4060-review-asus-dual'], [TOMS + 'reviews/nvidia-geforce-rtx-4060-review-asus-dual', WIKI + 'GeForce_RTX_30_series']],
  ['RTX 3060 Ti', '30', 8, 448, [NV_COMPARE, TOMS + 'reviews/nvidia-geforce-rtx-4060-review-asus-dual'], [TOMS + 'reviews/nvidia-geforce-rtx-4060-review-asus-dual', WIKI + 'GeForce_RTX_30_series']],
  ['RTX 3050 8GB', '30', 8, 224, [NV_COMPARE, TOMS + 'reviews/nvidia-geforce-rtx-4060-review-asus-dual'], [TOMS + 'reviews/nvidia-geforce-rtx-4060-review-asus-dual', WIKI + 'GeForce_RTX_30_series']],
  ['RTX 3050 6GB', '30', 6, 168, [NV_COMPARE, WIKI + 'GeForce_RTX_30_series'], [WIKI + 'GeForce_RTX_30_series', TC + 'gpu/GeForce-RTX-3050-6-GB']],
  ['RTX 2080 SUPER', '20', 8, 496, [NV_COMPARE, TOMS + 'reviews/nvidia-geforce-rtx-2080-super-turing-ray-tracing,6243.html'], [TOMS + 'reviews/nvidia-geforce-rtx-2080-super-turing-ray-tracing,6243.html', WIKI + 'GeForce_RTX_20_series']],
  ['RTX 2080', '20', 8, 448, [NV_COMPARE, WIKI + 'GeForce_RTX_20_series'], [WIKI + 'GeForce_RTX_20_series', TC + 'gpu/GeForce-RTX-2080']],
  ['RTX 2070 SUPER', '20', 8, 448, [NV_COMPARE, TOMS + 'reviews/nvidia-geforce-rtx-2080-super-turing-ray-tracing,6243.html'], [TOMS + 'reviews/nvidia-geforce-rtx-2080-super-turing-ray-tracing,6243.html', WIKI + 'GeForce_RTX_20_series']],
  ['RTX 2070', '20', 8, 448, [NV_COMPARE, WIKI + 'GeForce_RTX_20_series'], [WIKI + 'GeForce_RTX_20_series', TC + 'gpu/GeForce-RTX-2070']],
  ['RTX 2060 SUPER', '20', 8, 448, [NV_COMPARE, TOMS + 'reviews/nvidia-geforce-rtx-2080-super-turing-ray-tracing,6243.html'], [TOMS + 'reviews/nvidia-geforce-rtx-2080-super-turing-ray-tracing,6243.html', WIKI + 'GeForce_RTX_20_series']],
  ['RTX 2060 6GB', '20', 6, 336, [NV_COMPARE, WIKI + 'GeForce_RTX_20_series'], [WIKI + 'GeForce_RTX_20_series', TC + 'gpu/GeForce-RTX-2060']],
  ['RTX 2060 12GB', '20', 12, 336, [NV_COMPARE, WIKI + 'GeForce_RTX_20_series'], [WIKI + 'GeForce_RTX_20_series', TC + 'gpu/GeForce-RTX-2060-12-GB']],
  ['GTX 1660 Ti', 'gtx', 6, 288, [NV_COMPARE, WIKI + 'GeForce_GTX_16_series'], [WIKI + 'GeForce_GTX_16_series', TC + 'gpu/GeForce-GTX-1660-Ti']],
  ['GTX 1660 SUPER', 'gtx', 6, 336, [NV_COMPARE, WIKI + 'GeForce_GTX_16_series'], [WIKI + 'GeForce_GTX_16_series', TC + 'gpu/GeForce-GTX-1660-Super']],
  ['GTX 1660', 'gtx', 6, 192, [NV_COMPARE, WIKI + 'GeForce_GTX_16_series'], [WIKI + 'GeForce_GTX_16_series', TC + 'gpu/GeForce-GTX-1660']],
  ['GTX 1650 SUPER', 'gtx', 4, 192, [NV_COMPARE, WIKI + 'GeForce_GTX_16_series'], [WIKI + 'GeForce_GTX_16_series', TC + 'gpu/GeForce-GTX-1650-SUPER']],
  ['GTX 1650', 'gtx', 4, 128, [NV_COMPARE, WIKI + 'GeForce_GTX_16_series'], [WIKI + 'GeForce_GTX_16_series', TC + 'gpu/GeForce-GTX-1650']],
  ['GTX 1080 Ti', 'gtx', 11, 484, [WIKI + 'GeForce_10_series', TC + 'gpu/GeForce-GTX-1080-Ti'], [WIKI + 'GeForce_10_series', TC + 'gpu/GeForce-GTX-1080-Ti']],
  ['GTX 1080', 'gtx', 8, 320, [WIKI + 'GeForce_10_series', TC + 'gpu/GeForce-GTX-1080'], [WIKI + 'GeForce_10_series', TC + 'gpu/GeForce-GTX-1080']],
  ['GTX 1070 Ti', 'gtx', 8, 256, [WIKI + 'GeForce_10_series', TC + 'gpu/GeForce-GTX-1070-Ti'], [WIKI + 'GeForce_10_series', TC + 'gpu/GeForce-GTX-1070-Ti']],
  ['GTX 1070', 'gtx', 8, 256, [WIKI + 'GeForce_10_series', TC + 'gpu/GeForce-GTX-1070'], [WIKI + 'GeForce_10_series', TC + 'gpu/GeForce-GTX-1070']],
  ['GTX 1060 6GB', 'gtx', 6, 192, [WIKI + 'GeForce_10_series', TC + 'gpu/GeForce-GTX-1060-6-GB'], [WIKI + 'GeForce_10_series', TC + 'gpu/GeForce-GTX-1060-6-GB']],
  ['GTX 1060 3GB', 'gtx', 3, 192, [WIKI + 'GeForce_10_series', TC + 'gpu/GeForce-GTX-1060-3-GB'], [WIKI + 'GeForce_10_series', TC + 'gpu/GeForce-GTX-1060-3-GB']],
  ['GTX 1050 Ti', 'gtx', 4, 112, [WIKI + 'GeForce_10_series', TC + 'gpu/GeForce-GTX-1050-Ti'], [WIKI + 'GeForce_10_series', TC + 'gpu/GeForce-GTX-1050-Ti']],
  ['RTX 5090 Laptop', 'laptop', 24, 896, [NV_LAPTOPS, WIKI + 'GeForce_RTX_50_series'], [NV_LAPTOPS_50, WIKI + 'GeForce_RTX_50_series']],
  ['RTX 5080 Laptop', 'laptop', 16, 896, [NV_LAPTOPS, WIKI + 'GeForce_RTX_50_series'], [NV_LAPTOPS_50, WIKI + 'GeForce_RTX_50_series']],
  ['RTX 5070 Ti Laptop', 'laptop', 12, 672, [NV_LAPTOPS, WIKI + 'GeForce_RTX_50_series'], [NV_LAPTOPS_50, WIKI + 'GeForce_RTX_50_series']],
  ['RTX 5070 Laptop 12GB', 'laptop', 12, 384, [NV_LAPTOPS, TOMS + 'pc-components/gpus/nvidia-quietly-launches-12gb-rtx-5070-laptop-gpu-midrange-mobile-gaming-gets-more-vram-amid-the-rampocalypse'], [NV_LAPTOPS_50, TOMS + 'pc-components/gpus/nvidia-quietly-launches-12gb-rtx-5070-laptop-gpu-midrange-mobile-gaming-gets-more-vram-amid-the-rampocalypse']],
  ['RTX 5070 Laptop 8GB', 'laptop', 8, 384, [NV_LAPTOPS, WIKI + 'GeForce_RTX_50_series'], [NV_LAPTOPS_50, WIKI + 'GeForce_RTX_50_series']],
  ['RTX 5060 Laptop', 'laptop', 8, 384, [NV_LAPTOPS, WIKI + 'GeForce_RTX_50_series'], [NV_LAPTOPS_50, WIKI + 'GeForce_RTX_50_series']],
  ['RTX 5050 Laptop', 'laptop', 8, 384, [NV_LAPTOPS, WIKI + 'GeForce_RTX_50_series'], [NV_LAPTOPS_50, WIKI + 'GeForce_RTX_50_series']],
  ['RTX 4090 Laptop', 'laptop', 16, 576, [NV_LAPTOPS, WIKI + 'GeForce_RTX_40_series'], [WIKI + 'GeForce_RTX_40_series', NBC + 'NVIDIA-GeForce-RTX-4090-Laptop-GPU-Benchmarks-and-Specs.675091.0.html']],
  ['RTX 4080 Laptop', 'laptop', 12, 432, [NV_LAPTOPS, WIKI + 'GeForce_RTX_40_series'], [WIKI + 'GeForce_RTX_40_series', TC + 'gpu/GeForce-RTX-4080-mobile']],
  ['RTX 4070 Laptop', 'laptop', 8, 256, [NV_LAPTOPS, WIKI + 'GeForce_RTX_40_series'], [WIKI + 'GeForce_RTX_40_series', NBC + 'NVIDIA-GeForce-RTX-4070-Laptop-GPU-Benchmarks-and-Specs.675690.0.html']],
  ['RTX 4060 Laptop', 'laptop', 8, 256, [NV_LAPTOPS, WIKI + 'GeForce_RTX_40_series'], [WIKI + 'GeForce_RTX_40_series', NBC + 'NVIDIA-GeForce-RTX-4060-Laptop-GPU-Benchmarks-and-Specs.675692.0.html']],
  ['RTX 4050 Laptop', 'laptop', 6, 192, [NV_LAPTOPS, WIKI + 'GeForce_RTX_40_series'], [WIKI + 'GeForce_RTX_40_series', NBC + 'NVIDIA-GeForce-RTX-4050-Laptop-GPU-Benchmarks-and-Specs.675695.0.html']],
  ['RTX 3080 Ti Laptop', 'laptop', 16, 512, [WIKI + 'GeForce_RTX_30_series', NBC + 'NVIDIA-GeForce-RTX-3080-Ti-Laptop-GPU-GPU-Benchmarks-and-Specs.588451.0.html'], [WIKI + 'GeForce_RTX_30_series', NBC + 'NVIDIA-GeForce-RTX-3080-Ti-Laptop-GPU-GPU-Benchmarks-and-Specs.588451.0.html']],
  ['RTX 3080 Laptop 16GB', 'laptop', 16, 448, [WIKI + 'GeForce_RTX_30_series', NBC + 'NVIDIA-GeForce-RTX-3080-Mobile-GPU-Benchmarks-and-Specs.497450.0.html'], [WIKI + 'GeForce_RTX_30_series', NBC + 'NVIDIA-GeForce-RTX-3080-Mobile-GPU-Benchmarks-and-Specs.497450.0.html']],
  ['RTX 3080 Laptop 8GB', 'laptop', 8, 448, [WIKI + 'GeForce_RTX_30_series', TC + 'gpu/GeForce-RTX-3080-mobile'], [WIKI + 'GeForce_RTX_30_series', TC + 'gpu/GeForce-RTX-3080-mobile']],
  ['RTX 3070 Ti Laptop', 'laptop', 8, 448, [WIKI + 'GeForce_RTX_30_series', NBC + 'NVIDIA-GeForce-RTX-3070-Ti-Laptop-GPU-GPU-Benchmarks-and-Specs.588958.0.html'], [WIKI + 'GeForce_RTX_30_series', NBC + 'NVIDIA-GeForce-RTX-3070-Ti-Laptop-GPU-GPU-Benchmarks-and-Specs.588958.0.html']],
  ['RTX 3070 Laptop', 'laptop', 8, 448, [WIKI + 'GeForce_RTX_30_series', NBC + 'NVIDIA-GeForce-RTX-3070-Mobile-GPU-Benchmarks-and-Specs.497451.0.html'], [WIKI + 'GeForce_RTX_30_series', NBC + 'NVIDIA-GeForce-RTX-3070-Mobile-GPU-Benchmarks-and-Specs.497451.0.html']],
  ['RTX 3060 Laptop', 'laptop', 6, 336, [WIKI + 'GeForce_RTX_30_series', NBC + 'NVIDIA-GeForce-RTX-3060-Mobile-GPU-Benchmarks-and-Specs.497453.0.html'], [WIKI + 'GeForce_RTX_30_series', NBC + 'NVIDIA-GeForce-RTX-3060-Mobile-GPU-Benchmarks-and-Specs.497453.0.html']],
  ['RTX 3050 Ti Laptop', 'laptop', 4, 192, [WIKI + 'GeForce_RTX_30_series', TC + 'gpu/GeForce-RTX-3050-Ti-mobile'], [WIKI + 'GeForce_RTX_30_series', TC + 'gpu/GeForce-RTX-3050-Ti-mobile']],
  ['RTX 3050 Laptop 4GB', 'laptop', 4, 192, [WIKI + 'GeForce_RTX_30_series', NBC + 'NVIDIA-GeForce-RTX-3050-Laptop-GPU-Benchmarks-and-Specs.513790.0.html'], [WIKI + 'GeForce_RTX_30_series', NBC + 'NVIDIA-GeForce-RTX-3050-Laptop-GPU-Benchmarks-and-Specs.513790.0.html']],
  ['RTX 3050 Laptop 6GB', 'laptop', 6, 144, [WIKI + 'GeForce_RTX_30_series', NBC + 'NVIDIA-GeForce-RTX-3050-6GB-Laptop-GPU-GPU-Benchmarks-and-Specs.692276.0.html'], [WIKI + 'GeForce_RTX_30_series', NBC + 'NVIDIA-GeForce-RTX-3050-6GB-Laptop-GPU-GPU-Benchmarks-and-Specs.692276.0.html']],
  ['RTX 2050', 'laptop', 4, 112, [WIKI + 'GeForce_RTX_20_series', NBC + 'NVIDIA-GeForce-RTX-2050-Mobile-GPU-Benchmarks-and-Specs.586930.0.html'], [WIKI + 'GeForce_RTX_20_series', NBC + 'NVIDIA-GeForce-RTX-2050-Mobile-GPU-Benchmarks-and-Specs.586930.0.html'], ['RTX 2050 Laptop']],
  ['RX 9070 GRE', 'amd', 12, 432, [AMD_SPECS, TC + 'gpu/Radeon-RX-9070-GRE'], [AMD_SPECS, TC + 'gpu/Radeon-RX-9070-GRE']],
  ['RX 9060 XT 16GB', 'amd', 16, 320, [AMD_SPECS, TC + 'gpu/Radeon-RX-9060-XT-16-GB'], [AMD_SPECS, WIKI + 'Radeon_RX_9000_series']],
  ['RX 9060 XT 8GB', 'amd', 8, 320, [AMD_SPECS, TC + 'gpu/Radeon-RX-9060-XT-8-GB'], [AMD_SPECS, WIKI + 'Radeon_RX_9000_series']],
  ['RX 7900 GRE', 'amd', 16, 576, [AMD_SPECS, WIKI + 'Radeon_RX_7000_series'], [AMD_SPECS, WIKI + 'Radeon_RX_7000_series']],
  ['RX 7700 XT', 'amd', 12, 432, [AMD_SPECS, WIKI + 'Radeon_RX_7000_series'], [AMD_SPECS, WIKI + 'Radeon_RX_7000_series']],
  ['RX 7600 XT', 'amd', 16, 288, [AMD_SPECS, WIKI + 'Radeon_RX_7000_series'], [AMD_SPECS, WIKI + 'Radeon_RX_7000_series']],
  ['RX 7600', 'amd', 8, 288, [AMD_SPECS, TOMS + 'reviews/nvidia-geforce-rtx-4060-review-asus-dual'], [AMD_SPECS, TOMS + 'reviews/nvidia-geforce-rtx-4060-review-asus-dual']],
  ['RX 6950 XT', 'amd', 16, 576, [AMD_SPECS, WIKI + 'Radeon_RX_6000_series'], [AMD_SPECS, WIKI + 'Radeon_RX_6000_series']],
  ['RX 6900 XT', 'amd', 16, 512, [AMD_SPECS, WIKI + 'Radeon_RX_6000_series'], [AMD_SPECS, WIKI + 'Radeon_RX_6000_series']],
  ['RX 6800 XT', 'amd', 16, 512, [AMD_SPECS, WIKI + 'Radeon_RX_6000_series'], [AMD_SPECS, WIKI + 'Radeon_RX_6000_series']],
  ['RX 6800', 'amd', 16, 512, [AMD_SPECS, WIKI + 'Radeon_RX_6000_series'], [AMD_SPECS, WIKI + 'Radeon_RX_6000_series']],
  ['RX 6750 XT', 'amd', 12, 432, [AMD_SPECS, WIKI + 'Radeon_RX_6000_series'], [AMD_SPECS, WIKI + 'Radeon_RX_6000_series']],
  ['RX 6700 XT', 'amd', 12, 384, [AMD_SPECS, TOMS + 'reviews/nvidia-geforce-rtx-4060-review-asus-dual'], [AMD_SPECS, TOMS + 'reviews/nvidia-geforce-rtx-4060-review-asus-dual']],
  ['RX 6650 XT', 'amd', 8, 280, [AMD_SPECS, WIKI + 'Radeon_RX_6000_series'], [AMD_SPECS, WIKI + 'Radeon_RX_6000_series']],
  ['RX 6600 XT', 'amd', 8, 256, [AMD_SPECS, WIKI + 'Radeon_RX_6000_series'], [AMD_SPECS, WIKI + 'Radeon_RX_6000_series']],
  ['RX 6600', 'amd', 8, 224, [AMD_SPECS, WIKI + 'Radeon_RX_6000_series'], [AMD_SPECS, WIKI + 'Radeon_RX_6000_series']],
  ['RX 5700 XT', 'amd', 8, 448, [AMD_SPECS, WIKI + 'Radeon_RX_5000_series'], [AMD_SPECS, WIKI + 'Radeon_RX_5000_series']],
  ['RX 580 8GB', 'amd', 8, 256, [AMD_SPECS, TC + 'gpu/Radeon-RX-580'], [AMD_SPECS, TC + 'gpu/Radeon-RX-580']],
  ['Radeon AI PRO R9700', 'amd', 32, 640, [WIKI + 'Radeon_Pro', TC + 'gpu/Radeon-AI-PRO-R9700'], [WIKI + 'Radeon_Pro', 'https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html']],
  ['Radeon PRO W7800', 'amd', 32, 576, [WIKI + 'Radeon_Pro', TC + 'gpu/Radeon-PRO-W7800'], [WIKI + 'Radeon_Pro', TC + 'gpu/Radeon-PRO-W7800']],
  ['Radeon PRO W6800', 'amd', 32, 512, [WIKI + 'Radeon_Pro', TC + 'gpu/Radeon-Pro-W6800'], [WIKI + 'Radeon_Pro', TC + 'gpu/Radeon-Pro-W6800']],
  ['Arc B580', 'intel', 12, 456, [WIKI + 'Intel_Arc', TC + 'gpu/Arc-B580'], [WIKI + 'Intel_Arc', TC + 'gpu/Arc-B580']],
  ['Arc B570', 'intel', 10, 380, [WIKI + 'Intel_Arc', TC + 'gpu/Arc-B570'], [WIKI + 'Intel_Arc', TC + 'gpu/Arc-B570']],
  ['Arc A770 16GB', 'intel', 16, 560, [TOMS + 'reviews/intel-arc-a770-limited-edition-review', WIKI + 'Intel_Arc'], [TOMS + 'reviews/intel-arc-a770-limited-edition-review', WIKI + 'Intel_Arc']],
  ['Arc A770 8GB', 'intel', 8, 512, [TOMS + 'reviews/intel-arc-a770-limited-edition-review', WIKI + 'Intel_Arc'], [TOMS + 'reviews/intel-arc-a770-limited-edition-review', WIKI + 'Intel_Arc']],
  ['Arc A750', 'intel', 8, 512, [TOMS + 'reviews/intel-arc-a770-limited-edition-review', WIKI + 'Intel_Arc'], [TOMS + 'reviews/intel-arc-a770-limited-edition-review', WIKI + 'Intel_Arc']],
  ['Arc Pro B70', 'intel', 32, 608, [WIKI + 'Intel_Arc', TC + 'gpu/Arc-Pro-B70'], [WIKI + 'Intel_Arc', TC + 'gpu/Arc-Pro-B70']],
  ['Arc Pro B60', 'intel', 24, 456, [WIKI + 'Intel_Arc', TC + 'gpu/Arc-Pro-B60'], [WIKI + 'Intel_Arc', TC + 'gpu/Arc-Pro-B60']],
  ['Arc Pro B50', 'intel', 16, 224, [WIKI + 'Intel_Arc', TC + 'gpu/Arc-Pro-B50'], [WIKI + 'Intel_Arc', TC + 'gpu/Arc-Pro-B50']],
  ['RTX 5000 Ada', 'workstation', 32, 576, [WIKI + 'Quadro', TC + 'gpu/RTX-5000-Ada-Generation'], [WIKI + 'Quadro', TC + 'gpu/RTX-5000-Ada-Generation']],
  ['RTX 4500 Ada', 'workstation', 24, 432, [WIKI + 'Quadro', TC + 'gpu/RTX-4500-Ada-Generation'], [WIKI + 'Quadro', TC + 'gpu/RTX-4500-Ada-Generation']],
  ['RTX 4000 Ada', 'workstation', 20, 360, [WIKI + 'Quadro', TC + 'gpu/RTX-4000-Ada-Generation'], [WIKI + 'Quadro', TC + 'gpu/RTX-4000-Ada-Generation']],
  ['RTX 4000 SFF Ada', 'workstation', 20, 280, [WIKI + 'Quadro', TC + 'gpu/RTX-4000-SFF-Ada-Generation'], [WIKI + 'Quadro', TC + 'gpu/RTX-4000-SFF-Ada-Generation']],
  ['RTX 2000 Ada', 'workstation', 16, 224, [WIKI + 'Quadro', TC + 'gpu/RTX-2000-Ada-Generation'], [WIKI + 'Quadro', TC + 'gpu/RTX-2000-Ada-Generation']],
  ['RTX A6000', 'workstation', 48, 768, [WIKI + 'Quadro', TC + 'gpu/Quadro-RTX-A6000'], [WIKI + 'Quadro', TC + 'gpu/Quadro-RTX-A6000']],
  ['RTX A5000', 'workstation', 24, 768, [WIKI + 'Quadro', TC + 'gpu/RTX-A5000'], [WIKI + 'Quadro', TC + 'gpu/RTX-A5000']],
  ['RTX A4500', 'workstation', 20, 640, [WIKI + 'Quadro', TC + 'gpu/RTX-A4500'], [WIKI + 'Quadro', TC + 'gpu/RTX-A4500']],
  ['RTX A4000', 'workstation', 16, 448, [WIKI + 'Quadro', TC + 'gpu/RTX-A4000'], [WIKI + 'Quadro', TC + 'gpu/RTX-A4000']],
  ['RTX A2000 12GB', 'workstation', 12, 288, [WIKI + 'Quadro', TC + 'gpu/RTX-A2000-12-GB'], [WIKI + 'Quadro', TC + 'gpu/RTX-A2000-12-GB']],
  ['RTX A2000 6GB', 'workstation', 6, 288, [WIKI + 'Quadro', TC + 'gpu/RTX-A2000'], [WIKI + 'Quadro', TC + 'gpu/RTX-A2000']],
  ['Quadro RTX 8000', 'workstation', 48, 672, [WIKI + 'Quadro', TC + 'gpu/Quadro-RTX-8000'], [WIKI + 'Quadro', TC + 'gpu/Quadro-RTX-8000']],
  ['Quadro RTX 6000', 'workstation', 24, 672, [WIKI + 'Quadro', TC + 'gpu/Quadro-RTX-6000'], [WIKI + 'Quadro', TC + 'gpu/Quadro-RTX-6000']],
  ['L40S', 'datacenter', 48, 864, [WIKI + 'Nvidia_Tesla', TC + 'gpu/L40S'], [WIKI + 'Nvidia_Tesla', TC + 'gpu/L40S']],
  ['L4', 'datacenter', 24, 300, [WIKI + 'Nvidia_Tesla', TC + 'gpu/L4'], [WIKI + 'Nvidia_Tesla', TC + 'gpu/L4']],
  ['A10', 'datacenter', 24, 600, [WIKI + 'Nvidia_Tesla', TC + 'gpu/A10-PCIe'], [WIKI + 'Nvidia_Tesla', TC + 'gpu/A10-PCIe'], ['A10G']],
  ['Tesla P40', 'datacenter', 24, 346, [WIKI + 'Nvidia_Tesla', TC + 'gpu/Tesla-P40'], [WIKI + 'Nvidia_Tesla', TC + 'gpu/Tesla-P40']],
  ['Tesla P100 16GB', 'datacenter', 16, 732, [WIKI + 'Nvidia_Tesla', TC + 'gpu/Tesla-P100-PCIe-16-GB'], [WIKI + 'Nvidia_Tesla', TC + 'gpu/Tesla-P100-PCIe-16-GB']],
  ['Tesla V100 32GB', 'datacenter', 32, 900, [WIKI + 'Nvidia_Tesla', TC + 'gpu/Tesla-V100-PCIe-32-GB'], [WIKI + 'Nvidia_Tesla', TC + 'gpu/Tesla-V100-PCIe-32-GB']],
  ['Tesla V100 16GB', 'datacenter', 16, 900, [WIKI + 'Nvidia_Tesla', TC + 'gpu/Tesla-V100-PCIe-16-GB'], [WIKI + 'Nvidia_Tesla', TC + 'gpu/Tesla-V100-PCIe-16-GB']],
  ['Tesla T4', 'datacenter', 16, 320, [WIKI + 'Nvidia_Tesla', TC + 'gpu/Tesla-T4'], [WIKI + 'Nvidia_Tesla', TC + 'gpu/Tesla-T4']],
].map(([name, series, vramGB, bandwidthGBs, vram, bandwidth, aliases]) => ({
  name, series, vramGB, bandwidthGBs, status: 'VERIFIED', verifiedAt: '2026-12-31', ...(aliases ? { aliases } : {}),
  ...(ALSO_SOLD_SMALLER.has(name) ? { matchRequires: [`${vramGB}gb`] } : {}),
  sources: { vramGB: vram, bandwidthGBs: bandwidth },
}));

const _GPUS = [
  { name: 'RTX 5090', series: '50', vramGB: 32, bandwidthGBs: 1792, status: 'VERIFIED', sources: { vramGB: ['https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/', NV_BLACKWELL], bandwidthGBs: ['https://www.notebookcheck.net/NVIDIA-GeForce-RTX-5090-Benchmarks-and-Specs.935680.0.html', NV_BLACKWELL] } },
  { name: 'RTX 5080', series: '50', vramGB: 16, bandwidthGBs: 960, status: 'VERIFIED', sources: { vramGB: ['https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5080/', 'https://www.techspot.com/specs/gpu/303555-nvidia-geforce-rtx-5080.html'], bandwidthGBs: ['https://www.tomshardware.com/pc-components/gpus/nvidia-rtx-5080-allegedly-adopts-faster-30-gbps-gddr7-modules-delivering-960-gb-s-of-bandwidth-the-remaining-blackwell-lineup-is-expected-to-stick-with-slower-28-gbps-memory', 'https://www.techspot.com/specs/gpu/303555-nvidia-geforce-rtx-5080.html'] } },
  { name: 'RTX 5070 Ti', series: '50', vramGB: 16, bandwidthGBs: 896, status: 'VERIFIED', sources: { vramGB: ['https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/', 'https://www.notebookcheck.net/NVIDIA-GeForce-RTX-5070-Ti-Benchmarks-and-Specs.935685.0.html'], bandwidthGBs: ['https://www.notebookcheck.net/NVIDIA-GeForce-RTX-5070-Ti-Benchmarks-and-Specs.935685.0.html', 'https://www.guru3d.com/story/nvidia-rtx-5070-ti-specs-include-256bit-memory-bus-and-350w-tbp/'] } },
  { name: 'RTX 5070', series: '50', vramGB: 12, bandwidthGBs: 672, status: 'VERIFIED', sources: { vramGB: ['https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5070-family/', 'https://www.pcgamesn.com/nvidia/geforce-rtx-5070-review'], bandwidthGBs: ['https://www.notebookcheck.net/NVIDIA-GeForce-RTX-5070-Benchmarks-and-Specs.935682.0.html', 'https://www.pcgamesn.com/nvidia/geforce-rtx-5070-review'] } },
  { name: 'RTX 4090', series: '40', vramGB: 24, bandwidthGBs: 1008, status: 'VERIFIED', sources: { vramGB: ['https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/', 'https://www.techspot.com/products/graphics-cards/nvidia-geforce-rtx-4090.252744/'], bandwidthGBs: [WIKI40, 'https://www.techspot.com/products/graphics-cards/nvidia-geforce-rtx-4090.252744/'] } },
  { name: 'RTX 4080 SUPER', series: '40', vramGB: 16, bandwidthGBs: 736, status: 'VERIFIED', sources: { vramGB: ['https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4080-family/', 'https://www.techpowerup.com/gpu-specs/geforce-rtx-4080-super.c4182'], bandwidthGBs: ['https://www.notebookcheck.net/NVIDIA-GeForce-RTX-4080-Super-Benchmarks-and-Specs.799497.0.html', 'https://www.techpowerup.com/gpu-specs/geforce-rtx-4080-super.c4182'] } },
  { name: 'RTX 4070 Ti SUPER', series: '40', vramGB: 16, bandwidthGBs: 672, status: 'VERIFIED', sources: { vramGB: ['https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4070-family/', 'https://www.techspot.com/specs/gpu/290250-nvidia-geforce-rtx-4070-ti-super.html'], bandwidthGBs: [WIKI40, 'https://www.tomshardware.com/pc-components/gpus/nvidia-geforce-rtx-4070-ti-super-review'] } },
  { name: 'RTX 4070', series: '40', vramGB: 12, bandwidthGBs: 504, status: 'VERIFIED', sources: { vramGB: ['https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4070-family/', 'https://www.techspot.com/specs/gpu/254404-nvidia-geforce-rtx-4070.html'], bandwidthGBs: [WIKI40, 'https://www.techspot.com/specs/gpu/254404-nvidia-geforce-rtx-4070.html'] } },
  { name: 'RTX 4060 Ti 16GB', series: '40', vramGB: 16, bandwidthGBs: 288, status: 'VERIFIED', sources: { vramGB: [WIKI40, 'https://www.tomshardware.com/reviews/nvidia-geforce-rtx-4060-ti-16gb-review'], bandwidthGBs: [WIKI40, 'https://www.tomshardware.com/reviews/nvidia-geforce-rtx-4060-ti-16gb-review'] } },
  { name: 'RTX 3090', series: '30', vramGB: 24, bandwidthGBs: 936, status: 'VERIFIED', sources: { vramGB: [WIKI30, 'https://www.techspot.com/specs/gpu/224809-nvidia-geforce-rtx-3090.html'], bandwidthGBs: [WIKI30, 'https://www.techspot.com/specs/gpu/224809-nvidia-geforce-rtx-3090.html'] } },
  { name: 'RTX 3090 Ti', series: '30', vramGB: 24, bandwidthGBs: 1008, status: 'VERIFIED', sources: { vramGB: [WIKI30, 'https://www.guru3d.com/review/asus-geforce-rtx-3090-ti-tuf-gaming-review/page-4/'], bandwidthGBs: [WIKI30, 'https://www.guru3d.com/review/msi-geforce-rtx-3090-ti-suprim-x-review/page-4/'] } },
  { name: 'RTX 3080 10GB', series: '30', vramGB: 10, bandwidthGBs: 760, status: 'VERIFIED', sources: { vramGB: [WIKI30, 'https://www.techspot.com/specs/gpu/223293-nvidia-geforce-rtx-3080.html'], bandwidthGBs: [WIKI30, 'https://www.techspot.com/specs/gpu/223293-nvidia-geforce-rtx-3080.html'] } },
  { name: 'RTX 3080 12GB', series: '30', vramGB: 12, bandwidthGBs: 912, status: 'VERIFIED', sources: { vramGB: [WIKI30, 'https://www.notebookcheck.net/NVIDIA-GeForce-RTX-3080-12-GB-GPU-Benchmarks-and-Specs.635433.0.html'], bandwidthGBs: ['https://www.techspot.com/specs/gpu/247309-nvidia-geforce-rtx-3080-12gb.html', 'https://www.notebookcheck.net/NVIDIA-GeForce-RTX-3080-12-GB-GPU-Benchmarks-and-Specs.635433.0.html'] } },
  { name: 'RTX 3060 12GB', series: '30', vramGB: 12, bandwidthGBs: 360, status: 'VERIFIED', sources: { vramGB: [WIKI30, 'https://www.asus.com/motherboards-components/graphics-cards/dual/dual-rtx3060-12g/techspec/'], bandwidthGBs: [WIKI30, 'https://www.techpowerup.com/gpu-specs/geforce-rtx-3060-12-gb.c3682'] } },

  // ===== 확장 (2026-07-09, Track A[claude hw-crawler] ∥ Track B[codex] 블라인드 리콘실, CONFLICT=0) =====
  // NVIDIA consumer 추가
  { name: 'RTX 5060 Ti 16GB', series: '50', vramGB: 16, bandwidthGBs: 448, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/', 'https://www.asus.com/us/motherboards-components/graphics-cards/prime/prime-rtx5060ti-16g/techspec/'], bandwidthGBs: ['https://www.tomshardware.com/pc-components/gpus/nvidia-geforce-rtx-5060-ti-16gb-review', 'https://www.techpowerup.com/gpu-specs/geforce-rtx-5060-ti.c4246'] } },
  { name: 'RTX 4070 Ti', series: '40', vramGB: 12, bandwidthGBs: 504, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.techspot.com/specs/gpu/258458-nvidia-geforce-rtx-4070-ti.html', 'https://www.thefpsreview.com/gpu-family/nvidia-geforce-rtx-4070-ti-gpu-family-specifications/'], bandwidthGBs: ['https://www.pcworld.com/article/1444726/nvidia-geforce-rtx-4070-ti-review.html', 'https://www.thefpsreview.com/gpu-family/nvidia-geforce-rtx-4070-ti-gpu-family-specifications/'] } }, // 504 (NOT Wiki 554.4 아웃라이어): 192b×21Gbps÷8
  { name: 'RTX 4080', series: '40', vramGB: 16, bandwidthGBs: 717, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.custompc.com/nvidia-geforce-rtx-4080-review', 'https://www.notebookcheck.net/NVIDIA-GeForce-RTX-4080-GPU-Benchmarks-and-Specs.674575.0.html'], bandwidthGBs: [WIKI40, 'https://www.custompc.com/nvidia-geforce-rtx-4080-review'] } },
  { name: 'RTX 4060 Ti 8GB', series: '40', vramGB: 8, bandwidthGBs: 288, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.tomshardware.com/reviews/nvidia-geforce-rtx-4060-ti-review', 'https://us.msi.com/Graphics-Card/GeForce-RTX-4060-Ti-GAMING-X-8G/Specification'], bandwidthGBs: ['https://www.tomshardware.com/reviews/nvidia-geforce-rtx-4060-ti-review', 'https://www.techspot.com/specs/gpu/280961-nvidia-geforce-rtx-4060-ti-16gb.html'] } },
  { name: 'RTX 3060 8GB', series: '30', vramGB: 8, bandwidthGBs: 240, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.tomshardware.com/news/nvidia-geforce-rtx-3060-8gb-with-128-bit-memory-bus', 'https://videocardz.com/newz/nvidia-geforce-rtx-3060-with-8gb-memory-released-features-128-bit-memory-bus'], bandwidthGBs: ['https://www.tomshardware.com/news/nvidia-geforce-rtx-3060-8gb-with-128-bit-memory-bus', 'https://www.guru3d.com/story/geforce-rtx-3060-with-8gb-128-bit-memory-bus-memory-released'] } }, // 12GB(360)과 별개 128-bit SKU
  { name: 'RTX 2080 Ti', series: '20', vramGB: 11, bandwidthGBs: 616, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.nvidia.com/en-us/geforce/graphics-cards/rtx-2080-ti/', 'https://www.techpowerup.com/gpu-specs/geforce-rtx-2080-ti.c3305'], bandwidthGBs: ['https://www.techpowerup.com/gpu-specs/geforce-rtx-2080-ti.c3305', 'https://videocardz.net/nvidia-geforce-rtx-2080ti'] } },
  // NVIDIA workstation
  { name: 'RTX 6000 Ada', series: 'workstation', vramGB: 48, bandwidthGBs: 960, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.nvidia.com/en-us/products/workstations/rtx-6000/', 'https://www.leadtek.com/eng/products/workstation_graphics(2)/NVIDIA_RTX_6000_Ada_Generation(40949)/detail'], bandwidthGBs: ['https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/rtx-6000/proviz-print-rtx6000-datasheet-web-2504660.pdf', 'https://www.techpowerup.com/gpu-specs/rtx-6000-ada-generation.c3933'] } },
  // 별칭(2026-10-16): Max-Q Workstation Edition과 Server Edition도 96GB GDDR7 — fit에 쓰는 VRAM이 같다.
  //   Max-Q 96GB·1792GB/s(300W) https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/workstation-datasheet-blackwell-rtx-pro-6000-max-q-nvidia-3519233.pdf · https://lenovopress.lenovo.com/lp2364-thinksystem-nvidia-rtx-pro-6000-blackwell-max-q-workstation-edition-gpu
  //   Server 96GB·1597GB/s     https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/ · https://lenovopress.lenovo.com/lp2263-thinksystem-nvidia-rtx-pro-6000-blackwell-server-edition-pcie-gen5-gpu
  //   ⚠ Server Edition 대역폭(1597)은 이 행(1792, WE)과 다르다 — 대역폭은 fit에 안 쓰는 dormant 값이고 표시는 정본 이름으로만 나간다.
  //   실측 nvidia-smi memory.total 97887 MiB — 세 에디션·ECC 켜짐/꺼짐 모두 같다(GDDR7 ECC는 용량을 깎지 않음):
  //   https://github.com/gpustack/gpustack-operator/pull/755 (Server, ECC ENABLED) · https://github.com/ollama/ollama/issues/14287 · https://github.com/MeiGen-AI/InfiniteTalk/issues/159 (WE, ECC Off)
  { name: 'RTX PRO 6000 Blackwell', series: 'workstation', vramGB: 96, bandwidthGBs: 1792, status: 'VERIFIED', verifiedAt: '2026-07-09',
    aliases: [
      'RTX PRO 6000 Blackwell Workstation Edition', 'RTX PRO 6000 Workstation Edition',
      'RTX PRO 6000 Blackwell Max-Q Workstation Edition', 'RTX PRO 6000 Blackwell Max-Q', 'RTX PRO 6000 Max-Q',
      'RTX PRO 6000 Blackwell Server Edition', 'RTX PRO 6000 Server Edition',
    ], sources: { vramGB: ['https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000/', 'https://www.storagereview.com/review/nvidia-rtx-pro-6000-workstation-gpu-review-blackwell-architecture-and-96-gb-for-pro-workflows'], bandwidthGBs: ['https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/rtx-pro-6000-blackwell-workstation-edition/workstation-blackwell-rtx-pro-6000-workstation-edition-nvidia-us-3519208-web.pdf', 'https://www.techpowerup.com/gpu-specs/rtx-pro-6000-blackwell.c4272'] } }, // Workstation Edition
  // AMD Radeon (GDDR 대역폭 — Infinity Cache effective 제외)
  { name: 'RX 7900 XTX', series: 'amd', vramGB: 24, bandwidthGBs: 960, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xtx.html', 'https://www.techpowerup.com/gpu-specs/radeon-rx-7900-xtx.c3941'], bandwidthGBs: ['https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xtx.html', 'https://www.notebookcheck.net/AMD-Radeon-RX-7900-XTX-GPU-Benchmarks-and-Specs.674159.0.html'] } },
  { name: 'RX 7900 XT', series: 'amd', vramGB: 20, bandwidthGBs: 800, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xt.html', 'https://www.techpowerup.com/gpu-specs/radeon-rx-7900-xt.c3912'], bandwidthGBs: ['https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xt.html', 'https://www.notebookcheck.net/AMD-Radeon-RX-7900-XT-GPU-Benchmarks-and-Specs.674155.0.html'] } },
  { name: 'RX 7800 XT', series: 'amd', vramGB: 16, bandwidthGBs: 624, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7800-xt.html', 'https://www.techpowerup.com/gpu-specs/radeon-rx-7800-xt.c3839'], bandwidthGBs: ['https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7800-xt.html', 'https://videocardz.com/amd/radeon-rx-7000/radeon-rx-7800-xt'] } },
  { name: 'RX 9070 XT', series: 'amd', vramGB: 16, bandwidthGBs: 640, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html', 'https://www.techpowerup.com/gpu-specs/radeon-rx-9070-xt.c4229'], bandwidthGBs: ['https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html', 'https://www.tomshardware.com/pc-components/gpus/amd-radeon-rx-9070-xt-review'] } },
  { name: 'RX 9070', series: 'amd', vramGB: 16, bandwidthGBs: 640, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070.html', 'https://www.techpowerup.com/gpu-specs/radeon-rx-9070.c4227'], bandwidthGBs: ['https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070.html', 'https://www.tomshardware.com/pc-components/gpus/amd-radeon-rx-9070-xt-review'] } },
  { name: 'Radeon PRO W7900', series: 'amd', vramGB: 48, bandwidthGBs: 864, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.amd.com/en/products/graphics/workstations/radeon-pro/w7900.html', 'https://www.techpowerup.com/gpu-specs/radeon-pro-w7900.c4147'], bandwidthGBs: ['https://www.amd.com/content/dam/amd/en/documents/products/graphics/workstation/radeon-pro-w7900-datasheet.pdf', 'https://www.techpowerup.com/gpu-specs/radeon-pro-w7900.c4147'] } },
  // 멀티GPU 프리셋 — vramGB=합산, bandwidthGBs=per-card(합산 금지, PCIe/NVLink 바운드). count/perCardVramGB로 표기.
  { name: '2× RTX 3090', series: 'multi', vramGB: 48, bandwidthGBs: 936, count: 2, perCardVramGB: 24, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: [WIKI30, 'https://www.techspot.com/specs/gpu/224809-nvidia-geforce-rtx-3090.html'], bandwidthGBs: [WIKI30, 'https://www.techspot.com/specs/gpu/224809-nvidia-geforce-rtx-3090.html'] } },
  { name: '2× RTX 4090', series: 'multi', vramGB: 48, bandwidthGBs: 1008, count: 2, perCardVramGB: 24, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/', 'https://www.techspot.com/products/graphics-cards/nvidia-geforce-rtx-4090.252744/'], bandwidthGBs: [WIKI40, 'https://www.techspot.com/products/graphics-cards/nvidia-geforce-rtx-4090.252744/'] } },
  { name: '4× RTX 3090', series: 'multi', vramGB: 96, bandwidthGBs: 936, count: 4, perCardVramGB: 24, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: [WIKI30, 'https://www.techspot.com/specs/gpu/224809-nvidia-geforce-rtx-3090.html'], bandwidthGBs: [WIKI30, 'https://www.techspot.com/specs/gpu/224809-nvidia-geforce-rtx-3090.html'] } },
  // 데이터센터 GPU (A100/H100/H200/B200) — 셀프호스트·클라우드 렌탈 대상. VRAM=fit 핵심, 대역폭=dormant.
  { name: 'A100 40GB', series: 'datacenter', vramGB: 40, bandwidthGBs: 1555, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf', 'https://en.wikipedia.org/wiki/Ampere_(microarchitecture)'], bandwidthGBs: ['https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf', 'https://en.wikipedia.org/wiki/Ampere_(microarchitecture)'] } }, // HBM2 1.55TB/s
  { name: 'A100 80GB', series: 'datacenter', vramGB: 80, bandwidthGBs: 1935, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/a100-80gb-datasheet-update-nvidia-us-1521051-r2-web.pdf', 'https://en.wikipedia.org/wiki/Ampere_(microarchitecture)'], bandwidthGBs: ['https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/a100-80gb-datasheet-update-nvidia-us-1521051-r2-web.pdf', 'https://www.techpowerup.com/gpu-specs/a100-pcie-80-gb.c3821'] } }, // PCIe HBM2e 1.94TB/s
  { name: 'H100 80GB', series: 'datacenter', vramGB: 80, bandwidthGBs: 3350, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.nvidia.com/en-us/data-center/h100/', 'https://en.wikipedia.org/wiki/Hopper_(microarchitecture)'], bandwidthGBs: ['https://www.nvidia.com/en-us/data-center/h100/', 'https://en.wikipedia.org/wiki/Hopper_(microarchitecture)'] } }, // SXM5 HBM3 3.35TB/s
  { name: 'H200 141GB', series: 'datacenter', vramGB: 141, bandwidthGBs: 4800, status: 'VERIFIED', verifiedAt: '2026-07-09', sources: { vramGB: ['https://www.nvidia.com/en-us/data-center/h200/', 'https://en.wikipedia.org/wiki/Hopper_(microarchitecture)'], bandwidthGBs: ['https://www.nvidia.com/en-us/data-center/h200/', 'https://en.wikipedia.org/wiki/Hopper_(microarchitecture)'] } }, // HBM3e 4.8TB/s
  { name: 'B200', series: 'datacenter', vramGB: 180, bandwidthGBs: 7700, status: 'VERIFIED', verifiedAt: '2026-07-11', sources: { vramGB: ['https://www.nvidia.com/en-us/data-center/dgx-b200/', 'https://lenovopress.lenovo.com/lp2226-thinksystem-nvidia-b200-180gb-1000w-gpu'], bandwidthGBs: ['https://lenovopress.lenovo.com/lp2226-thinksystem-nvidia-b200-180gb-1000w-gpu', 'https://www.nvidia.com/en-us/data-center/dgx-b200/'] } }, // Blackwell HBM3e — 출하 구성 180GB/7.7TB/s(DGX 1440GB÷8·Lenovo) 또는 186GB/8TB/s. 192GB는 GTC 발표치로 출하 스펙 아님(2026-07-11 이중검증 정정, 구 192/8000은 거짓-fits 방향 오류)

  // ===== 확장 (2026-10-16, Track A[claude hw-crawler] ∥ Track B[codex] 블라인드 리콘실 — fit 값 CONFLICT 0) =====
  // 기준: 2026-10-16까지 실제 판매된 제품만. RTX 50 SUPER는 미발표·미출시(NVIDIA 50 시리즈 페이지에 없음,
  //   https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/ · https://www.pcgamer.com/hardware/graphics-cards/schrodingers-gpu-set-for-an-early-2027-release-as-the-dead-alive-24-gb-rtx-5080-super-box-is-shaken-once-more/)
  //   → 넣지 않는다. 중국 전용 5090 D / D v2도 제외.
  // NVIDIA GeForce RTX 50 하위 SKU (출시: 5060 Ti 8GB 2025-04-16 · 5060 2025-05-19 · 5050 2025-07)
  { name: 'RTX 5060 Ti 8GB', series: '50', vramGB: 8, bandwidthGBs: 448, status: 'VERIFIED', verifiedAt: '2026-10-16', matchRequires: ['5060', 'ti'], sources: { vramGB: ['https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5060-family/', 'https://www.pcgamer.com/hardware/graphics-cards/nvidia-rtx-5060-ti-8-gb-review-palit-dual/'], bandwidthGBs: ['https://www.nvidia.com/en-us/geforce/graphics-cards/compare/', 'https://www.pcgamer.com/hardware/graphics-cards/nvidia-rtx-5060-ti-8-gb-review-palit-dual/'] } }, // 128-bit GDDR7 28Gbps — 16GB판과 대역폭 동일
  // 'RTX 5060 8GB'(판매점 표기)는 이 카드다 — 'ti' 없이 '5060 8gb'가 5060 Ti 8GB로 끌려가지 않게 Ti 행은 matchRequires ['ti'].
  { name: 'RTX 5060', series: '50', vramGB: 8, bandwidthGBs: 448, status: 'VERIFIED', verifiedAt: '2026-10-16', aliases: ['RTX 5060 8GB'], sources: { vramGB: ['https://www.nvidia.com/en-us/geforce/graphics-cards/compare/', 'https://www.asus.com/motherboards-components/graphics-cards/prime/prime-rtx5060-o8g/techspec/'], bandwidthGBs: ['https://www.nvidia.com/en-us/geforce/graphics-cards/compare/', 'https://www.guru3d.com/review/geforce-rtx-5060-8gb-review/page-2/'] } }, // 데스크톱 128-bit GDDR7 28Gbps
  { name: 'RTX 5050', series: '50', vramGB: 8, bandwidthGBs: 320, status: 'VERIFIED', verifiedAt: '2026-10-16', sources: { vramGB: ['https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5050/', 'https://www.asus.com/motherboards-components/graphics-cards/prime/prime-rtx5050-o8g/techspec/'], bandwidthGBs: ['https://www.nvidia.com/en-us/geforce/graphics-cards/compare/', 'https://www.techspot.com/review/3011-nvidia-geforce-rtx-5050/'] } }, // 데스크톱은 GDDR6 20Gbps 128-bit(노트북 5050은 GDDR7 — 섞지 말 것)
  // NVIDIA RTX PRO Blackwell 워크스테이션 (출시 확인: 5000 72GB GA 2025-12-18 https://blogs.nvidia.com/blog/rtx-pro-5000-72gb-blackwell-gpu/ ·
  //   5000 48GB/4500/4000/4000 SFF/2000 판매 https://premioinc.com/blogs/press-kits/premio-validates-nvidia-rtx-pro-blackwell-gpu-support-for-accelerated-ai-across-its-edge-computing-solutions ·
  //   실물 리뷰 https://www.pugetsystems.com/labs/articles/2025-professional-gpu-content-creation-roundup/). RTX PRO 5500(84GB)은 NVIDIA "Coming Soon" → 제외.
  // GDDR7 "with ECC"는 사이드밴드/온다이라 용량을 깎지 않는다(https://www.leadtek.com/eng/products/workstation_graphics(2)/nvidia_rtx_pro_6000_blackwell_max-q_workstation_edition(51029)/detail
  //   "without any performance penalties or capacity overhead") → 명목 용량 그대로. (GDDR6 세대 RTX 6000 Ada는 ECC를 켜면 1/16 줄어든다 — 별건)
  // 5000은 48GB/72GB 두 행: 이름에 용량을 넣어 'pro 5000' 질의가 A100처럼 모호로 남게 한다(잘못 고르면 판정이 뒤집힘).
  // 신규 PRO 행은 matchRequires ['pro', 번호]: 'RTX 4500'·'RTX 4000'·'RTX 2000'·'RTX 5000'은 Ada(24/20/16/32GB)·Quadro 카드 이름이고,
  // 'pro 48gb'처럼 번호 없는 질의는 같은 용량의 다른 PRO 구성(예: PRO 4000 두 장)과 구분되지 않는다.
  { name: 'RTX PRO 5000 Blackwell 48GB', series: 'workstation', matchRequires: ['pro', '5000'], vramGB: 48, bandwidthGBs: 1344, status: 'VERIFIED', verifiedAt: '2026-10-16', sources: { vramGB: ['https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/professional-desktop-gpus/rtx-pro-5000-blackwell/workstation-datasheet-blackwell-rtx-pro-5000-5488550-nvidia.pdf', 'https://www.leadtek.com/eng/products/workstation_graphics(2)/NVIDIA_RTX_PRO_5000_Blackwell(51030)/detail'], bandwidthGBs: ['https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/professional-desktop-gpus/rtx-pro-5000-blackwell/workstation-datasheet-blackwell-rtx-pro-5000-5488550-nvidia.pdf', 'https://www.leadtek.com/eng/products/workstation_graphics(2)/NVIDIA_RTX_PRO_5000_Blackwell(51030)/detail'] } }, // 384-bit GDDR7 ECC 28Gbps. 초기 보도자료의 "45GB"는 확정 전 오기(실측 48935 MiB)
  { name: 'RTX PRO 5000 Blackwell 72GB', series: 'workstation', matchRequires: ['pro', '5000'], vramGB: 72, bandwidthGBs: 1344, status: 'VERIFIED', verifiedAt: '2026-10-16', sources: { vramGB: ['https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/professional-desktop-gpus/rtx-pro-5000-blackwell/workstation-datasheet-blackwell-rtx-pro-5000-5488550-nvidia.pdf', 'https://www.pny.com/nvidia-rtx-pro-5000-72gb-blackwell'], bandwidthGBs: ['https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/professional-desktop-gpus/rtx-pro-5000-blackwell/workstation-datasheet-blackwell-rtx-pro-5000-5488550-nvidia.pdf', 'https://www.pny.com/nvidia-rtx-pro-5000-72gb-blackwell'] } }, // 48GB와 같은 1344GB/s
  // 4500: Server Edition도 32GB → 별칭(대역폭은 800GB/s로 다름 — https://www.nvidia.com/en-us/data-center/rtx-pro-4500-blackwell-server-edition/ · https://lenovopress.lenovo.com/lp2391-thinksystem-nvidia-rtx-pro-4500-blackwell-server-edition-pcie-gen5-gpu).
  //   ⚠ WE 대역폭 충돌 해소: Lenovo lp2443의 "Up to 800"은 Server 값 오기 — NVIDIA·Leadtek·PNY 모두 896(256-bit × 28Gbps ÷ 8).
  { name: 'RTX PRO 4500 Blackwell', series: 'workstation', matchRequires: ['pro', '4500'], vramGB: 32, bandwidthGBs: 896, status: 'VERIFIED', verifiedAt: '2026-10-16', aliases: ['RTX PRO 4500 Blackwell Server Edition', 'RTX PRO 4500 Server Edition'], sources: { vramGB: ['https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-4500/', 'https://www.leadtek.com/eng/products/workstation_graphics(2)/NVIDIA_RTX_PRO_4500_Blackwell(51031)/detail'], bandwidthGBs: ['https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-4500/', 'https://www.leadtek.com/eng/products/workstation_graphics(2)/NVIDIA_RTX_PRO_4500_Blackwell(51031)/detail'] } },
  // 4000: SFF Edition도 24GB → 별칭(대역폭 432GB/s·70W — https://images.nvidia.com/aem-dam/Solutions/design-visualization/quadro-product-literature/workstation-datasheet-blackwell-rtx-pro-4000-sff-nvidia-us-4016700.pdf · https://www.pny.com/nvidia-rtx-pro-4000-sff-blackwell).
  //   실측 memory.total 24467 MiB(두 에디션) — https://github.com/ggml-org/llama.cpp/issues/30224 · https://computingforgeeks.com/rtx-pro-4000-vs-rtx-pro-5000-blackwell-local-ai-benchmarks/
  { name: 'RTX PRO 4000 Blackwell', series: 'workstation', matchRequires: ['pro', '4000'], vramGB: 24, bandwidthGBs: 672, status: 'VERIFIED', verifiedAt: '2026-10-16', aliases: ['RTX PRO 4000 Blackwell SFF Edition', 'RTX PRO 4000 Blackwell SFF', 'RTX PRO 4000 SFF'], sources: { vramGB: ['https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/professional-desktop-gpus/rtx-pro-4000/workstation-datasheet-rtx-pro-4000-nvidia-us-web.pdf', 'https://www.leadtek.com/eng/products/workstation_graphics(2)/nvidia_rtx_pro_4000_blackwell(51032)/detail'], bandwidthGBs: ['https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/professional-desktop-gpus/rtx-pro-4000/workstation-datasheet-rtx-pro-4000-nvidia-us-web.pdf', 'https://www.leadtek.com/eng/products/workstation_graphics(2)/nvidia_rtx_pro_4000_blackwell(51032)/detail'] } }, // 192-bit GDDR7 ECC 28Gbps
  { name: 'RTX PRO 2000 Blackwell', series: 'workstation', matchRequires: ['pro', '2000'], vramGB: 16, bandwidthGBs: 288, status: 'VERIFIED', verifiedAt: '2026-10-16', sources: { vramGB: ['https://images.nvidia.com/aem-dam/Solutions/design-visualization/quadro-product-literature/workstation-datasheet-blackwell-rtx-pro-2000-nvidia-us-4016661.pdf', 'https://www.pny.com/nvidia-rtx-pro-2000-blackwell'], bandwidthGBs: ['https://images.nvidia.com/aem-dam/Solutions/design-visualization/quadro-product-literature/workstation-datasheet-blackwell-rtx-pro-2000-nvidia-us-4016661.pdf', 'https://www.leadtek.com/eng/products/workstation_graphics(2)/nvidia_rtx_pro_2000_blackwell(51042)/detail'] } }, // 128-bit GDDR7 ECC 18Gbps · 70W
  // NVIDIA GB10 통합 메모리 시스템 — 디스크리트 카드가 아니다(unifiedMemory → gpuDevice가 env 프리셋 대신 이 profile로 reserve를 만든다).
  // 128GB LPDDR5x 256-bit 8533MT/s 273GB/s · 출시 2025-10-15 (https://nvidianews.nvidia.com/news/nvidia-dgx-spark-arrives-for-worlds-ai-developers)
  // ⚠ 이름에 용량을 붙인다: 64GB 구성이 2026-10-02 발표, 2026-10-23 OEM 판매 예정(https://blogs.nvidia.com/blog/local-ai-dgx-spark-64gb-sync/ ·
  //   https://www.tomshardware.com/pc-components/gpus/nvidia-introduces-64gb-dgx-spark-to-throw-local-ai-fans-a-lifeline-amid-the-rampocalypse-new-gb10-config-starts-at-usd4999-for-those-who-can-work-with-less)
  //   — 아직 판매 전이고 64GB 기기 실측이 없어 넣지 않는다. 64GB 행이 들어오면 'dgx spark'·'gx10' 질의는 A100처럼 모호가 된다(의도).
  // 별칭 = 같은 GB10·같은 128GB LPDDR5x·같은 273GB/s로 출시된 파트너 완제품(두 트랙 모두 제조사 사양 + 독립 리뷰로 확인):
  //   ASUS Ascent GX10   https://www.asus.com/networking-iot-servers/desktop-ai-supercomputer/ultra-small-ai-supercomputers/asus-ascent-gx10/techspec/ · https://press.asus.com/news/press-releases/asus-ascent-gx10-ai-supercomputer/
  //   Dell Pro Max GB10  https://www.dell.com/en-us/shop/desktop-computers/dell-pro-max-with-gb10/spd/dell-pro-max-fcm1253-micro/xcto_fcm1253_usx · https://www.storagereview.com/review/dell-pro-max-with-gb10-review
  //   HP ZGX Nano G1n    https://www.hp.com/us-en/workstations/ai-stations.html · https://www.storagereview.com/review/hp-zgx-nano-g1n-ai-station-review-a-secure-sustainable-desk-side-ai-node
  //   Lenovo PGX         https://lenovopress.lenovo.com/lp2321-thinkstation-pgx · https://www.servethehome.com/lenovo-thinkstation-pgx-review-the-nvidia-gb10-128gb-ai-workstation-goes-corporate/
  //   MSI EdgeXpert      https://download-2.msi.com/archive/mnu_exe/ipc/EdgeXpert_DM_dm.pdf · https://linuxgizmos.com/msi-edgexpert-compact-ai-supercomputer-based-on-nvidia-dgx-spark/
  //   Acer Veriton GN100 https://news.acer.com/acer-unveils-the-veriton-gn100-ai-mini-workstation-built-on-the-nvidia-gb10-superchip · https://www.storagereview.com/review/acer-veriton-gn100-review-a-standout-in-the-nvidia-spark-ecosystem
  //   GIGABYTE AI TOP ATOM https://www.gigabyte.com/FileUpload/Global/KeyFeature/4102/innergigabyte/GIGABYTE_AI_TOP_ATOM_Data_sheet.pdf · https://www.storagereview.com/review/gigabyte-ai-top-atom-review
  //   (PNY 'NVIDIA DGX Spark'는 Founders Edition 유통 — 같은 기기)
  {
    name: 'DGX Spark 128GB', series: 'unified', vramGB: 128, bandwidthGBs: 273, status: 'VERIFIED', verifiedAt: '2026-10-16',
    matchRequires: ['spark'], // 'dgx'만으로는 확정하지 않는다(DGX Station·DGX B200 등 다른 DGX가 있다)
    // 별칭은 전부 용량(128GB)을 품는다 — 이름 전체 일치로만 해석되므로, 64GB 기기가 'ASUS Ascent GX10'처럼 용량 없이 적혀도
    // 128GB로 끌려오지 않는다(64GB 구성 판매 2026-10-23). 용량 없는 'DGX Spark'·'spark'는 정본 이름 토큰 규칙으로 해석되고,
    // 64GB 행이 들어오는 순간 A100처럼 자동으로 모호가 된다.
    aliases: [
      'NVIDIA DGX Spark 128GB', 'GB10 128GB', 'NVIDIA GB10 128GB',
      'ASUS Ascent GX10 128GB', 'Ascent GX10 128GB',
      'Dell Pro Max with GB10 128GB', 'Dell Pro Max GB10 128GB',
      'HP ZGX Nano G1n 128GB', 'HP ZGX Nano 128GB',
      'Lenovo ThinkStation PGX 128GB', 'ThinkStation PGX 128GB',
      'MSI EdgeXpert 128GB', 'MSI EdgeXpert MS-C931 128GB',
      'Acer Veriton GN100 128GB',
      'GIGABYTE AI TOP ATOM 128GB',
    ],
    sources: {
      vramGB: ['https://www.nvidia.com/en-us/products/workstations/dgx-spark/', 'https://www.storagereview.com/review/nvidia-dgx-spark-review-the-ai-appliance-bringing-datacenter-capabilities-to-desktops'],
      bandwidthGBs: ['https://docs.nvidia.com/dgx/dgx-spark/hardware.html', 'https://www.storagereview.com/review/nvidia-dgx-spark-review-the-ai-appliance-bringing-datacenter-capabilities-to-desktops'],
    },
    unifiedMemory: GB10_128GB_UNIFIED, // reserve 구성·출처는 위 상수(2×·4× 클러스터 행과 공유)
  },
  // GB10 클러스터(2026-10-16 사용자 승인) — 한 모델이 여러 대의 메모리를 같이 쓰는 경우만. 숫자는 DGX Spark 128GB 행 × 대수이고,
  // 합산이 성립하는 조건은 전제 'gb10-cluster-tensor-parallel'(아래 STRUCTURAL_ASSUMPTIONS)로 판정과 함께 나간다.
  // 연결(NVIDIA 공식): ConnectX-7 QSFP 2포트, 포트당 200Gb/s. 2대 = QSFP 케이블 직결, 3대 = 링, 4대 = 스위치 필수,
  //   4대 지원은 2026-03-16부터(DGX OS 2026년 4월 이후). 4대 초과는 NVIDIA 미검증 → 행 없음(조합도 거부).
  //   https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html ("up to three DGX Spark systems connected directly through cables, and up to four systems when using a switch")
  //   https://developer.nvidia.com/blog/scaling-autonomous-ai-agents-and-workloads-with-nvidia-dgx-spark/ (2026-03-16, "increased to up to four DGX Spark nodes")
  //   https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/playbook-connect-multiple-sparks/README.md · https://www.servethehome.com/big-cluster-little-power-the-8x-nvidia-gb10-cluster-marvell-cisco-ubiquiti-qnap-arm/
  // 3대(링)는 행을 두지 않는다: 텐서 병렬 3은 대부분 모델의 헤드 수로 나눠지지 않아 파이프라인(층) 분할이 되고, 층 분할의 대당 몫은
  //   모델마다 고르지 않다 — 그 계산은 아직 없다(fail closed).
  // NVIDIA 판매 문구 "2대 최대 405B(현재 제품 페이지 400B)·4대 700B"는 가중치만의 파라미터 수다 — 2026-03 데이터시트 각주 "Using FP4 precision models."
  //   (https://webobjects2.cdw.com/is/content/CDW/cdw/on-domain-cdw/brands/nvidia/workstation-datasheet-dgx-spark-update-partner-us-4699700.pdf). NVIDIA 자신의 405B 예시는
  //   INT4 + 컨텍스트 64토큰이고 "insufficient memory headroom for production use"라고 적는다
  //   (https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/vllm/README.md) — 이 행들은 그 문구를 재현하지 않고 실제 컨텍스트로 계산한다.
  {
    name: '2× DGX Spark 128GB', series: 'unified', vramGB: 256, bandwidthGBs: 273, count: 2, perCardVramGB: 128, clusterOf: 'DGX Spark 128GB',
    status: 'VERIFIED', verifiedAt: '2026-10-16', matchRequires: ['spark'], aliases: ['2x DGX Spark 128GB', 'DGX Spark 128GB x2'],
    sources: {
      vramGB: ['https://www.nvidia.com/en-us/products/workstations/dgx-spark/', 'https://www.storagereview.com/review/nvidia-dgx-spark-cluster-review-distributed-inference-on-dell-gigabyte-and-hp'],
      bandwidthGBs: ['https://docs.nvidia.com/dgx/dgx-spark/hardware.html', 'https://www.storagereview.com/review/nvidia-dgx-spark-review-the-ai-appliance-bringing-datacenter-capabilities-to-desktops'],
      interconnect: ['https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html', 'https://build.nvidia.com/spark/connect-two-sparks', 'https://www.lmsys.org/blog/2025-10-13-nvidia-dgx-spark/'],
    },
    unifiedMemory: GB10_128GB_UNIFIED, // 대당 reserve는 같고 대수만큼 생긴다(각 대가 자기 DGX OS·런타임을 돌린다)
  },
  {
    name: '4× DGX Spark 128GB', series: 'unified', vramGB: 512, bandwidthGBs: 273, count: 4, perCardVramGB: 128, clusterOf: 'DGX Spark 128GB',
    status: 'VERIFIED', verifiedAt: '2026-10-16', matchRequires: ['spark'], aliases: ['4x DGX Spark 128GB', 'DGX Spark 128GB x4'],
    sources: {
      vramGB: ['https://www.nvidia.com/en-us/products/workstations/dgx-spark/', 'https://www.servethehome.com/big-cluster-little-power-the-8x-nvidia-gb10-cluster-marvell-cisco-ubiquiti-qnap-arm/'],
      bandwidthGBs: ['https://docs.nvidia.com/dgx/dgx-spark/hardware.html', 'https://www.storagereview.com/review/nvidia-dgx-spark-review-the-ai-appliance-bringing-datacenter-capabilities-to-desktops'],
      interconnect: ['https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html', 'https://developer.nvidia.com/blog/scaling-autonomous-ai-agents-and-workloads-with-nvidia-dgx-spark/', 'https://www.servethehome.com/big-cluster-little-power-the-8x-nvidia-gb10-cluster-marvell-cisco-ubiquiti-qnap-arm/'],
    },
    unifiedMemory: GB10_128GB_UNIFIED,
  },
  ...CARDS_2026_12,
];
// 검증 메타(이중트랙·검증일)를 전 행에 주입 — 데이터 무결성 테스트가 강제.
export const GPUS = _GPUS.map((g) => ({ verifiedAt: GPU_VERIFIED_AT, tracks: GPU_TRACKS, ...g }));

// GGUF Q-tier 유효 bits-per-weight — llama.cpp 공식 README(참조모델 Llama-3.1-8B 실측).
// 출처: https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md
// ⚠️ weight 양자화 전용(파라미터 메모리). KV 캐시는 별도 kvBits(기본 F16=16) — 혼동 시 KV 3.27× 과소.
export const GPU_QUANTS = [
  { tier: 'Q4_K_M', bpw: 4.8944, label: 'Q4_K_M', sub: '4-bit — 가장 인기(가성비)' },
  { tier: 'Q5_K_M', bpw: 5.7036, label: 'Q5_K_M', sub: '5-bit — 품질↑' },
  { tier: 'Q6_K', bpw: 6.5633, label: 'Q6_K', sub: '6-bit — 고품질' },
  { tier: 'Q8_0', bpw: 8.5008, label: 'Q8_0', sub: '8-bit — 거의 무손실' },
  { tier: 'FP16', bpw: 16.0005, label: 'FP16', sub: '원본 정밀도' },
];
export const GGUF_BPW_SOURCE = 'https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md';

// 환경(OS) 프리셋 — usable VRAM 차감용 reserve(OS+디스플레이+CUDA 컨텍스트 통합).
// ⚠️ reserve는 측정 분포의 대표값(추정) — 앵커 케이스로 캘리브레이션 예정(spec §5).
// 단일 셀렉터로 차원 폭발 방지. headless < linux+display < windows+display.
export const ENV_PRESETS = {
  'linux-headless': { key: 'linux-headless', label: ['Linux 헤드리스(세컨드 카드)', 'Linux headless (2nd card)'], reserveGB: 0.6, note: ['CUDA 컨텍스트만, 디스플레이 0', 'CUDA context only, no display'] },
  'linux-display': { key: 'linux-display', label: ['Linux + 디스플레이', 'Linux + display'], reserveGB: 1.2, note: ['컴포지터 경량', 'lightweight compositor'] },
  'windows-display': { key: 'windows-display', label: ['Windows + 디스플레이', 'Windows + display'], reserveGB: 2.0, note: ['WDDM + 디스플레이 (보수적·기본)', 'WDDM + display (conservative, default)'] },
};
export const DEFAULT_ENV = 'windows-display';
export const GPU_HEADROOM_RATIO = 0.05; // GPU는 전용 메모리 — 통합메모리 20%보다 훨씬 작음(전용이라 풀에 가깝게 사용)

// ===== 디바이스 추상화 — simulate/calcMaxContext/estimateSpeed가 받는 공통 descriptor =====
// reserveGB = 이 맥에서 모델이 쓰지 못하는 몫(macReserveGB). _os = 그 가운데 런타임 여유 2.0을 뺀 것(표시 호환).
// chip(선택) = 'M5 Max'처럼 MACBOOK_RAM_GROUPS에 있는 이름 — 모르면 긴 프롬프트에서 메모리를 더 쓰는 쪽(M4까지)으로 센다.
// prefillStep(선택) = MLX가 프롬프트를 한 번에 읽는 토큰 수(mlx-lm --prefill-step-size, 기본 2,048).
export function appleDevice(ram, { chip = null, prefillStep = MLX_PREFILL_STEP } = {}) {
  if (chip != null && !MACBOOK_RAM_GROUPS[chip]) throw new Error(`unknown Apple chip "${chip}" — one of: ${Object.keys(MACBOOK_RAM_GROUPS).join(', ')}`);
  if (!Number.isInteger(prefillStep) || prefillStep < 1) throw new Error('the prompt step must be a whole number of tokens, 1 or more');
  return {
    type: 'apple', memoryGB: ram, reserveGB: macReserveGB(ram), headroomRatio: macHeadroomRatio(ram), _os: Math.max(0, macReserveGB(ram) - 2.0),
    ...(chip ? { chip } : {}), ...(prefillStep !== MLX_PREFILL_STEP ? { prefillStep } : {}),
  };
}
// 'Apple M5 Max' · 'm5 max' → 'M5 Max'. 목록에 없는 등급('M6 Pro')은 같은 세대의 기본 칩으로, 모르는 세대는 null.
export function appleChipName(text) {
  const [, gen, tier = ''] = /^(?:apple\s+)?(m\d+)(?:\s+(pro|max|ultra))?$/i.exec(String(text ?? '').trim()) || [];
  if (!gen) return null;
  const base = gen.toUpperCase();
  const full = tier ? `${base} ${tier[0].toUpperCase()}${tier.slice(1).toLowerCase()}` : base;
  return MACBOOK_RAM_GROUPS[full] ? full : MACBOOK_RAM_GROUPS[base] ? base : null;
}
export function gpuDevice(gpu, envKey = DEFAULT_ENV) {
  if (gpu && gpu.unifiedMemory) return unifiedGpuDevice(gpu); // GB10: env 프리셋(디스크리트 카드용)은 적용하지 않는다
  const env = ENV_PRESETS[envKey] || ENV_PRESETS[DEFAULT_ENV];
  const count = gpu.count || 1; // 멀티GPU: reserve는 카드당 발생(OS/CUDA 컨텍스트 ×count). vramGB는 이미 합산값.
  return { type: 'gpu', gpu, env: env.key, memoryGB: gpu.vramGB, bandwidthGBs: gpu.bandwidthGBs, reserveGB: env.reserveGB * count, headroomRatio: GPU_HEADROOM_RATIO, _os: 0, gpuCount: count };
}

// 통합 메모리 시스템(GB10) 디바이스 — 타입은 'gpu'(CUDA·GGUF 티어 경로 그대로)지만 reserve·headroom은 공유 풀 기준.
//   reserve  = (총 메모리 − OS가 보는 총량) + OS 유휴 사용량 + 런타임 고정분  — 각 항목 근거는 GPUS 행의 unifiedMemory
//   headroom = 맥과 같은 HEADROOM_RATIO(20%) — 같은 풀을 앱·페이지 캐시·스파이크가 나눠 쓰므로 전용 VRAM의 5%가 아니다.
// 고정 런타임 2GB는 reserve에 들어 있으므로 calcRuntimeOverhead는 GPU 규칙대로 fixed=0(이중 차감 없음).
// 클러스터 행(count>1)은 대당 reserve × 대수 — 각 대가 자기 DGX OS·런타임을 돌린다.
export function unifiedReserveGB(gpu) {
  const u = gpu.unifiedMemory;
  const units = gpu.count || 1;
  return ((gpu.perCardVramGB ?? gpu.vramGB) - u.osVisibleGB + u.osIdleGB + u.runtimeFixedGB) * units;
}
function unifiedGpuDevice(gpu) {
  const units = gpu.count || 1;
  return {
    type: 'gpu', gpu, env: gpu.unifiedMemory.environment, memoryGB: gpu.vramGB, bandwidthGBs: gpu.bandwidthGBs,
    reserveGB: unifiedReserveGB(gpu), headroomRatio: HEADROOM_RATIO, _os: 0, gpuCount: units, unifiedMemory: true,
    ...(units > 1 ? { clusterUnits: units } : {}),
  };
}
const UNIFIED_COMBINE_ERROR = (name) => `${name} is a complete unified-memory system — pooling it with other GPUs, or linking a number of units other than 2 or 4 identical ones, is not modeled`;
// 같은 GB10 행 N대(2·4) → 클러스터 행. 그 밖(다른 카드와 섞기·3대·5대 이상·클러스터 행끼리 묶기)은 null.
function unifiedCluster(gpus) {
  const base = gpus[0];
  if (!base || !base.unifiedMemory || base.count) return null;
  if (!gpus.every((g) => g && g.name === base.name && !g.count)) return null;
  return GPUS.find((g) => g.clusterOf === base.name && g.count === gpus.length) || null;
}

// 클러스터에서 KV가 몇 배로 상주하나 — NVIDIA 플레이북 경로(vLLM+Ray·TensorRT-LLM, tensor parallel = 대수) 기준.
// vLLM: "Number of KV heads is less than TP size, so we replicate the KV heads"(llama.py) · MLA 잠재 KV는 TP 순위마다 통째로 복제
// ("replicated in full on every TP rank", https://vllm.ai/blog/2026-08-07-decode-context-parallelism ·
//  https://nvidia.github.io/TensorRT-LLM/features/parallel-strategy.html). 층(파이프라인) 분할이면 복제가 없으니 보수 쪽 근사다.
// 순위당 KV 헤드 = max(1, 헤드 ÷ 대수) → 전체 = max(헤드, 대수). 층 종류별(슬라이딩 로컬·전역)로 따로 적용한다
// (Codex 리뷰: Gemma 4 12b 로컬 8헤드는 나뉘고 전역 1헤드만 복제된다 — 한 배율로 묶으면 4대에서 KV 1.75 vs 실제 0.81 GiB).
// 반환값은 KV 계산(calcKVCache·calcMaxContext)에만 쓰는 모델 사본이다 — 가중치·이름은 그대로.
export function clusterKvModel(model, device) {
  const units = device?.clusterUnits || 1;
  if (units <= 1) return model;
  // DeepSeek-V4 계열: 단일 KV 헤드(MQA)의 창·압축 캐시·인덱서 K를 순위마다 통째로 둔다(참조 코드 wkv·Compressor·Indexer.wk가 비분할 Linear).
  if (model.compressedKv) {
    return { ...model, compressedKv: { ...model.compressedKv, replicas: (model.compressedKv.replicas || 1) * units } };
  }
  if (model.mlaKvLoraRank) {
    return {
      ...model, mlaKvLoraRank: model.mlaKvLoraRank * units, mlaRopeDim: (model.mlaRopeDim || 0) * units,
      ...(model.indexerKeyDim ? { indexerKeyDim: model.indexerKeyDim * units } : {}),
    };
  }
  return {
    ...model,
    kvHeads: Math.max(model.kvHeads, units),
    ...(model.globalKvHeads ? { globalKvHeads: Math.max(model.globalKvHeads, units) } : {}),
    ...(model.indexerKeyDim ? { indexerKeyDim: model.indexerKeyDim * units } : {}), // 색인 K는 헤드 하나(공유) — 나누지 못해 순위마다 통째로 둔다
  };
}
// tensor parallel = 대수가 성립하나 — vLLM/TensorRT-LLM이 거부하는 구성(assert)을 숫자로 내지 않는다(Codex 리뷰: Qwen2.5-0.5B
// 14헤드 × 4대가 'yes'로 나왔다). 어텐션 헤드는 대수로 나눠져야 하고, KV 헤드는 대수로 나눠지거나 대수를 나눠야 하며,
// 선형 어텐션 헤드도 나눠져야 한다. 헤드 수를 모르면 성립한다고 하지 않는다(fail closed).
// https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/llama.py (total_num_heads % tp_size, tp_size % total_num_kv_heads)
export function clusterTensorParallelOk(model, device) {
  const units = device?.clusterUnits || 1;
  if (units <= 1) return true;
  const divides = (n) => Number.isInteger(n) && n > 0 && n % units === 0;
  const kvOk = (kv) => Number.isInteger(kv) && kv > 0 && (kv >= units ? kv % units === 0 : units % kv === 0);
  if (!divides(model.attnHeads)) return false;
  if (!model.mlaKvLoraRank) {
    if (!kvOk(model.kvHeads)) return false;
    if (model.globalKvHeads && !kvOk(model.globalKvHeads)) return false;
  }
  const la = model.linearAttn;
  if (la && la.layers && !(divides(la.numKHeads) && divides(la.numVHeads))) return false;
  // DeepSeek-V4 계열 참조 코드: 출력 그룹(n_groups // world_size)과 인덱서 헤드(index_n_heads // world_size)도 순위로 나눈다.
  // 전문가 수(DSpark 초안 블록 포함)와 어휘 수도 assert로 나눈다(MoE: n_routed_experts % world_size, ParallelEmbedding: vocab_size % world_size).
  const ck = model.compressedKv;
  if (ck && !(divides(ck.oGroups) && divides(ck.indexHeads) && divides(ck.vocabSize) &&
      Array.isArray(ck.routedExperts) && ck.routedExperts.length > 0 && ck.routedExperts.every(divides))) return false;
  return true;
}
const clusterUnitsOf = (device) => device?.clusterUnits || 1;

// 임의 멀티GPU 조합 — 이종 포함 (예: RTX 5090 + RTX 3090 = 56GB 풀). llama.cpp 레이어 분할 기준의 풀링 근사:
// VRAM=합산 · reserve=카드당 env reserve 합(드라이버/CUDA 컨텍스트는 카드마다 발생) · 대역폭=최소 카드(디코드는 느린 구간 바운드 — dormant).
// 한계(Methodology 고지와 동일): 단일 레이어는 한 카드에 들어가야 하며, 분할 오버헤드·PCIe 통신은 미반영(낙관적 근사).
export function combineGpus(gpus, envKey = DEFAULT_ENV) {
  if (!Array.isArray(gpus) || gpus.length === 0) return null;
  if (gpus.length === 1) return gpuDevice(gpus[0], envKey);
  // 통합 메모리 시스템은 카드가 아니라 완제품 컴퓨터다 — 다른 카드와의 풀링이나 여러 대 연결(네트워크 분산 추론)은
  // 레이어 분할 근사로 모델링하지 않는다. 숫자를 지어내지 않고 실패한다(fail closed).
  const unified = gpus.find((g) => g && g.unifiedMemory);
  if (unified) {
    const cluster = unifiedCluster(gpus);
    if (!cluster) throw new Error(UNIFIED_COMBINE_ERROR(unified.name));
    return gpuDevice(cluster);
  }
  const env = ENV_PRESETS[envKey] || ENV_PRESETS[DEFAULT_ENV];
  const combo = {
    name: gpus.map((g) => g.name).join(' + '),
    vramGB: gpus.reduce((s, g) => s + g.vramGB, 0),
    bandwidthGBs: Math.min(...gpus.map((g) => g.bandwidthGBs)),
    series: 'multi',
  };
  const cards = gpus.reduce((s, g) => s + (g.count || 1), 0); // 프리셋(count:2)이 조합에 끼어도 카드 수·reserve 정확히
  const mixedCards = new Set(gpus.map((g) => g.vramGB / (g.count || 1))).size > 1;
  return { type: 'gpu', gpu: combo, env: env.key, memoryGB: combo.vramGB, bandwidthGBs: combo.bandwidthGBs, reserveGB: env.reserveGB * cards, headroomRatio: GPU_HEADROOM_RATIO, _os: 0, gpuCount: cards, ...(mixedCards && { mixedCards }) };
}
// 인자 정규화: device(number=ram→appleDevice / object=그대로), quant(number=weight·kv동일 / {weightBpw,kvBits})
function toDevice(d) { return typeof d === 'number' ? appleDevice(d) : d; }
// 정밀도는 양의 유한한 수(또는 그렇게 읽히는 문자열)만 쓴다 — 0·음수는 음수 메모리로, true는 1비트로 "들어간다"가 되므로 NaN으로 바꿔 판정을 '안 맞음',
// 최대 문맥을 0으로 닫는다.
function precisionOf(v) {
  const n = typeof v === 'string' ? Number(v) : v;
  return typeof n === 'number' && Number.isFinite(n) && n > 0 ? n : NaN;
}
function toQuant(q) {
  const { weightBpw, kvBits } = typeof q === 'object' && q ? q : { weightBpw: q, kvBits: q };
  return { weightBpw: precisionOf(weightBpw), kvBits: precisionOf(kvBits ?? 16) };
}

// ===== macOS 몫(통합 메모리, Apple Silicon) =====
// macOS + 기본 프로세스 + 로컬 LLM 데몬 ≈ 6~7GB. RAM이 적을수록 비중↑.
export function getOsOverhead(ram) {
  if (ram <= 24) return 7;
  if (ram <= 36) return 6.5;
  if (ram <= 48) return 6;
  return 6;
}
// macOS가 그래픽 쪽에 기본으로 내주는 한도(GiB). llama.cpp가 시작할 때 recommendedMaxWorkingSetSize로 찍는 값이다:
//   8 → 5.33 · 16 → 10.67 · 18 → 12 · 24 → 16 · 32 → 21.33 (2/3) | 36 → 27 · 48 → 36 · 64 → 48 · 96 → 72 · 128 → 96 · 192 → 144 · 512 → 384 (3/4)
//   macOS 26부터는 더 내준다(16 → 11.84 · 18 → 13.32 · 24 → 17.76 · 32 → 24.96 · 64 → 51.84 · 128 → 107.52). 8GB만 그대로다. 적은 쪽으로 센다.
//   크기마다 출처 둘 이상(23개 값, 공개 로그 링크): test/fixtures/mac-graphics-limit-2026-12-31.json. 예 —
//   8GB  https://github.com/ggml-org/llama.cpp/issues/12574 · https://github.com/RDC28/vl-gguf-lab/issues/2
//   16GB https://github.com/abetlen/llama-cpp-python/issues/1117 · https://github.com/ggml-org/whisper.cpp/issues/1609
//   64GB https://github.com/ggml-org/llama.cpp/issues/14697 · https://github.com/ggml-org/llama.cpp/issues/9112
export function macGraphicsLimitGB(ram) {
  return ram <= 32 ? ram * 2 / 3 : ram * 3 / 4;
}
// 모델이 쓰지 못하는 몫: 큰 맥은 macOS와 켜 둔 앱 6~6.5GB + 런타임 여유 2GB. 작은 맥에서는 이 합(9GB)이 macOS가 실제로 붙잡는 양보다 커서
//   8GB 맥에는 아무것도 안 들어간다고, 16GB 맥에는 7GB까지만 된다고 답했다(2.25.0까지) → 거기서는 macOS가 그래픽에 내주지 않는 몫만 뺀다.
//   16GB 미만에는 1GB를 더 남긴다: MLX가 우리가 세는 것 말고 0.2~0.9GB를 더 쓰는데, 16GB부터는 macOS 26이 1.2GB 넘게 더 내줘서 그 안에 든다.
//   작은 맥(8·16·18·24GB)의 실행 기록 24건으로 확인: 메모리 부족으로 멈춘 10건 가운데 "들어갑니다"가 되는 것은 없고(모두 2GB 이상 위),
//   돌아간 14건 가운데 안 맞는다고 하는 6건은 macOS 26이 더 내준 몫을 쓴 실행이다: 같은 fixture의 runs.
const MAC_PROGRAM_GB = 1;
function macReserveGB(ram) {
  return Math.min(getOsOverhead(ram) + 2.0, ram - macGraphicsLimitGB(ram) + (ram < 16 ? MAC_PROGRAM_GB : 0));
}
// "들어갑니다"가 남기는 여유: 20%. 140GB가 넘는 맥은 20%를 남겨도 macOS의 기본 한도를 넘을 수 있어(512GB에서 401 > 384) 그 한도 안까지만이다
//   (192GB 21% · 256GB 22% · 512GB 24%).
function macHeadroomRatio(ram) {
  return Math.max(HEADROOM_RATIO, 1 - (macGraphicsLimitGB(ram) - MAC_PROGRAM_GB + macReserveGB(ram)) / ram);
}
// macOS 26부터의 기본 한도(GiB) — 우리가 옛 한도로 세는 크기만(위와 같은 fixture). 8GB는 26에서도 그대로고, 32GB부터는 우리 몫(8~8.5GB)이 따로 있다
const MAC_LIMIT_SINCE_26_GB = Object.freeze({ 16: 11.84, 18: 13.32, 24: 17.76 });
// macOS의 그래픽 한도가 걸리는 답에 붙는 전제: 기본 한도를 넘지만 sysctl로 올리면 되는 답, 그리고 macOS 26이라면 한도 안인 "안 들어감"
function macLimitNotes(device, verdict, ownGB) {
  if (device.type !== 'apple') return [];
  if (verdict !== 'no') return ownGB + MAC_PROGRAM_GB > macGraphicsLimitGB(device.memoryGB) ? [{ ...STRUCTURAL_ASSUMPTIONS.macLimit }] : [];
  return ownGB <= MAC_LIMIT_SINCE_26_GB[device.memoryGB] ? [{ ...STRUCTURAL_ASSUMPTIONS.macLimitSince26 }] : [];
}

// 5:1 인터리브(슬라이딩 윈도우): 로컬 레이어(5/6)는 윈도우만, 글로벌(1/6)은 전체 컨텍스트 KV 유지.
// Explicit layer_types counts win over the ratio fallback — including 0 global layers
// (an all-sliding config) and a sliding count below layerCount (linear layers hold no KV,
// so localLayers is not always layerCount - globalLayers).
export function slidingSplit(model) {
  if (model.globalAttnLayers != null || model.slidingAttnLayers != null) {
    const globalLayers = model.globalAttnLayers ?? Math.max(0, model.layerCount - model.slidingAttnLayers);
    const localLayers = model.slidingAttnLayers ?? Math.max(0, model.layerCount - globalLayers);
    return { globalLayers, localLayers };
  }
  const ratio = model.slidingPattern ? parseInt(model.slidingPattern.split(':')[0]) : 5;
  const globalLayers = Math.max(1, Math.round(model.layerCount / (ratio + 1)));
  return { globalLayers, localLayers: model.layerCount - globalLayers };
}

// DeepSeek-V4 계열 압축·희소 어텐션(V4: CSA+HCA, V4.1: CSA2) — 공식 추론 코드가 실제로 잡는 시퀀스 버퍼만 센다.
// 1차 출처(pinned):
//   V4   https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/inference/model.py
//        Attention.kv_cache = (window_size + max_seq_len // compress_ratio, head_dim) · Indexer.kv_cache(ratio 4만) =
//        (max_seq_len // 4, index_head_dim) · Compressor kv_state/score_state = fp32 (coff·ratio, coff·head_dim), coff = 2 iff ratio 4
//   V4.1 https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/inference/model.py
//        모든 레이어 window_kv_cache (window_size, head_dim) · kv_source_layers만 compress_kv_cache (max_seq_len // ratio, head_dim)
//        와 Indexer.k_cache (max_seq_len // ratio, index_head_dim) — 나머지 레이어는 앞 소스의 캐시를 그대로 읽는다(Reindex/Reuse).
//        engram.py NgramHashState.cache = (max_seq_len,) int64 — 토큰 기록, KV 정밀도와 무관한 토큰당 8B.
//   교차 확인: V4.1 기술 보고서·모델카드의 "global KV 890 bytes per token" = 소스 4층의 주 KV 1280원소 × FP4(E2M1 + 16채널당
//   E4M3 스케일 = 0.5625B) 720 + 인덱서 K 320원소 × MXFP4(0.53125B) 170 — 아래 원소 수와 정확히 같다.
// 참조 코드의 버퍼는 bf16이라 kvBits 16이 그 값 그대로다. 압축 캐시는 ctx/ratio로 센다(floor보다 레이어당 최대 1항목 많다).
// replicas: GB10 클러스터에서 텐서 병렬 순위마다 통째로 복제되는 몫(참조 코드의 wkv·Compressor·Indexer.wk는 분할하지 않는 Linear).
// workspaceBytes: 인덱서 프리필 점수 버퍼. 참조 generate.py는 프롬프트 전체를 한 번에 넣어 (프롬프트 × 인덱서 헤드 × ctx/ratio)
//   텐서를 만든다(131K에서 순위당 128 GiB) — 그 경로는 모델링하지 않는다. vLLM은 질의를 잘라 이 버퍼를 512 MiB로 묶고
//   메모리 프로파일에서 같은 크기를 미리 잡는다(순위마다):
//   https://github.com/vllm-project/vllm/blob/2067297b2f15f0776be6d2a7e1b435bd20af60c1/vllm/envs.py (VLLM_SPARSE_INDEXER_MAX_LOGITS_MB = 512)
//   https://github.com/vllm-project/vllm/blob/2067297b2f15f0776be6d2a7e1b435bd20af60c1/vllm/v1/attention/backends/mla/indexer.py (max_logits_bytes 분할)
//   https://github.com/vllm-project/vllm/blob/2067297b2f15f0776be6d2a7e1b435bd20af60c1/vllm/model_executor/layers/sparse_attn_indexer.py (프로파일 더미 할당)
function compressedKvBytes(ck, bpe) {
  const reps = ck.replicas || 1;
  const perTokenElems = ck.caches.reduce((s, x) => s + (x.layers * x.dim) / x.ratio, 0);
  const perToken = (perTokenElems * bpe + (ck.tokenStateBytes || 0)) * reps;
  const fixed = (ck.windowSize * ck.headDim * ck.windowLayers * bpe + (ck.stateBytes || 0) + (ck.workspaceBytes || 0)) * reps;
  return { perToken, fixed };
}

// KV 캐시 바이트의 단일 진실원. cells = 문맥 칸 수, windowCells = 슬라이딩 층이 잡는 칸 수의 상한, bpe = 캐시 정밀도로 저장하는 원소의 바이트.
// 구조 값(calcKVCache)은 문맥·창 그대로, 그래픽카드 한 장이 실제로 잡는 크기(oneCardKvBytes)는 올림한 칸 수로 같은 함수를 부른다.
function kvCacheBytes(model, cells, windowCells, bpe) {
  // DeepSeek-V4 계열: 슬라이딩 창(고정) + 압축 캐시(ctx/ratio) + 인덱서 K. 균일 KV 공식이 성립하지 않아 MLA보다 먼저 탄다.
  if (model.compressedKv) {
    const { perToken, fixed } = compressedKvBytes(model.compressedKv, bpe);
    return { perToken, totalBytes: perToken * cells + fixed };
  }

  // MLA(Multi-head Latent Attention) — GLM-5.2/GLM-4.7-Flash 등: K/V를 저차원 latent로 압축.
  // 캐시 = 압축 latent(dim=kv_lora_rank) + decoupled RoPE key(dim=qk_rope_head_dim), 전 헤드 공유(×1, K/V 분리 없음).
  // 출처: DeepSeek-V2 논문 arXiv:2405.04434 §2.1 "cache (d_c + d_h^R)·l elements" + 공식 DeepSeek-V3 추론코드
  //       (github.com/deepseek-ai/DeepSeek-V3 inference/model.py: kv_cache[dim=kv_lora_rank] + pe_cache[dim=qk_rope_head_dim]).
  //       absorb 모드(vLLM/SGLang 실사용)가 ×1 — 표준 GQA 대비 ~5× 작음.
  // 색인 K(DeepSeek Sparse Attention): 볼 자리를 스스로 고르는 층(indexerLayers)만 토큰마다 indexerKeyDim개를 더 둔다 — GLM-5.2·5.3·5.4는 78층 가운데 21층.
  //   https://github.com/ggml-org/llama.cpp/blob/4a1463166047b40dcb533ef91d66d15a485e9f75/src/llama-kv-cache-dsa.cpp
  // 창을 쓰는 층(slidingAttnLayers): GLM-5.4의 두 번째 바퀴 28층(창 128) · Hy4.1-flash의 30층(창 512). 색인 K는 없다.
  //   https://github.com/ggml-org/llama.cpp/blob/4a1463166047b40dcb533ef91d66d15a485e9f75/src/llama-kv-cache-dsa-iswa.cpp#L55
  if (model.mlaKvLoraRank) {
    const row = (model.mlaKvLoraRank + (model.mlaRopeDim || 0)) * bpe; // 한 층의 토큰 하나 — K·V를 나누지 않는다
    const { globalLayers, localLayers } = model.slidingWindow > 0 ? slidingSplit(model) : { globalLayers: model.layerCount, localLayers: 0 };
    const perToken = row * globalLayers + (model.indexerKeyDim || 0) * bpe * (model.indexerLayers || 0);
    return { perToken, totalBytes: perToken * cells + (localLayers ? row * localLayers * Math.min(cells, windowCells) : 0) };
  }

  // 레이어·토큰당 바이트. Gemma 4는 슬라이딩 레이어(kvHeads×kvHeadDim)와
  // 글로벌 레이어(globalKvHeads×globalHeadDim)의 헤드 구성이 다름(이종).
  const perLocal = 2 * model.kvHeads * model.kvHeadDim * bpe;
  const perGlobal = 2 * (model.globalKvHeads || model.kvHeads) * (model.globalHeadDim || model.kvHeadDim) * bpe;
  if ((model.slidingWindow || 0) > 0) {
    // 슬라이딩 윈도우(Gemma): 로컬 레이어는 윈도우만큼(head_dim 256), 글로벌 레이어는 전체 ctx(head_dim 512 가능)
    const { globalLayers, localLayers } = slidingSplit(model);
    return {
      perToken: perGlobal * globalLayers, // 윈도우 초과 후 1토큰 추가 비용(글로벌 레이어만 증가)
      totalBytes: perGlobal * globalLayers * cells + perLocal * localLayers * Math.min(cells, windowCells),
    };
  }
  // 하이브리드(Qwen 3.6): linear attention 레이어는 ctx 비례 KV가 없음 → 풀어텐션 레이어만
  const attnLayers = model.fullAttnLayers || model.layerCount;
  // Qwen Sparse Attention(Qwen4): 풀어텐션 레이어마다 K·V 밖에 색인 K(indexerKeyDim, V 없음)를 토큰마다 더 둔다. KV와 같은 정밀도(type_k).
  //   https://github.com/ggml-org/llama.cpp/tree/4ce0974e706b419540b3b3e94d08210963761654/src (llama-memory-hybrid-idx.cpp · models/qwen4exp.cpp indexer_kpool_row = 2: raw | pooled)
  //   https://github.com/huggingface/transformers/blob/4c65d3e7283797846c02152f6fcec1d8bc86823c/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py
  const perLayer = perLocal + (model.indexerKeyDim || 0) * bpe;
  return { perToken: perLayer * attnLayers, totalBytes: perLayer * attnLayers * cells };
}

export function calcKVCache(model, ctx, bits) {
  ctx = Math.max(0, Math.floor(Number(ctx)) || 0); // 음수/NaN 가드
  if (!model.kvHeads || !model.kvHeadDim || !model.layerCount) {
    return { totalGB: 0, perTokenKB: 0, kvPerToken: 0, totalBytes: 0, effectiveCtx: 0 };
  }
  const { perToken, totalBytes } = kvCacheBytes(model, ctx, model.slidingWindow * (model.chatSlots?.count || 1), bits / 8);
  return {
    totalGB: totalBytes / 1024 ** 3,
    perTokenKB: perToken / 1024, // 1토큰 추가 시 증가량(관련 레이어 합산)
    kvPerToken: perToken,
    totalBytes,
    effectiveCtx: ctx,
  };
}

// 하이브리드 선형 어텐션(Gated DeltaNet 등)의 *고정* 순환 상태.
// KV 캐시와 근본적으로 다르다 — KV는 ctx에 비례하지만 이 상태는 시퀀스당 상수다.
// 그래서 KV에 합치지 않고 별도 항목으로 둔다(기존 KV 기준값·컨포먼스 벡터 불변).
// 형태 출처(1차): huggingface/transformers src/transformers/models/qwen3_next/modeling_qwen3_next.py
//   key_dim   = linear_num_key_heads   × linear_key_head_dim
//   value_dim = linear_num_value_heads × linear_value_head_dim
//   conv_dim  = key_dim * 2 + value_dim                              (L529 self.conv_dim)
//   conv_states      : (batch, conv_dim, linear_conv_kernel_dim)     — 활성화 dtype(bf16 2B)
//   recurrent_states : (batch, num_v_heads, head_k_dim, head_v_dim)  (L428/L485 torch.zeros)
//                      config mamba_ssm_dtype=float32 → 4B
// 가중치·KV 양자화와 무관한 런타임 상태 텐서라 고정 비용으로 계상한다(batch=1 로컬 추론 기준).
//
// recurrentStateBytes: DeltaNet 밖의 고정 상태를 손계산한 총 바이트(행 주석에 식) — Mamba2 conv·SSM 상태(Nemotron-H),
// Qwen4 n-gram 표 뒤의 conv 기록. DeltaNet 몫과 마찬가지로 문맥 길이·양자화와 무관하다.
export function calcLinearState(model) {
  const la = model && model.linearAttn;
  const slots = model?.chatSlots?.count || 1; // 순환 상태는 대화 슬롯마다 한 벌이다
  const extraBytes = ((model && model.recurrentStateBytes) || 0) * slots;
  if (!la || !la.layers) {
    return { totalBytes: extraBytes, totalGB: extraBytes / 1024 ** 3, perLayerBytes: 0, convBytes: 0, recurrentBytes: 0 };
  }
  const keyDim = la.numKHeads * la.headKDim;
  const valueDim = la.numVHeads * la.headVDim;
  const convDim = keyDim * 2 + valueDim;
  const convBytes = convDim * la.convKernel * (la.convDtypeBytes || 2);
  const recurrentBytes = la.numVHeads * la.headKDim * la.headVDim * (la.stateDtypeBytes || 4);
  const perLayerBytes = convBytes + recurrentBytes;
  const totalBytes = perLayerBytes * la.layers * slots + extraBytes;
  return { totalBytes, totalGB: totalBytes / 1024 ** 3, perLayerBytes, convBytes, recurrentBytes };
}

// 벤치마크 평균 — 숫자값만(null/미공개 건너뜀)
export function benchAvg(benchmarks) {
  if (!benchmarks) return null;
  const vals = Object.values(benchmarks).filter((v) => typeof v === 'number' && !isNaN(v));
  if (!vals.length) return null;
  return vals.reduce((s, v) => s + v, 0) / vals.length;
}

// 양자화별 메모리 보정 — MLX 공개 산출물 실크기 ÷ (totalParams × bits/8), safetensors 바이트합 기준 (HF API blobs, 2026-07-11 재유도).
// 구값(16bit 0.94~0.95, 8bit 0.9~0.99)은 출처 불명 + 방향 오류(실제는 base보다 큼 → 7~17% 과소, 거짓-fits) → 전면 교체.
// 작은 모델일수록 4bit 배율↑(임베딩 등 비양자 텐서 비중): e2b 1.39 > e4b 1.29 > 26b/31b 1.20. GGUF는 소수 bpw 경로(multiplier 1.0, 이중계상 금지).
// 출처: huggingface.co/mlx-community/gemma-4-{e2b,e4b,26b-a4b,31b}-it-{4bit,8bit,bf16} (+nvfp4 4bit 동률 1.20 확인)
const quantAdjust = {
  'Gemma 4 e2b': { 16: 1.0, 8: 1.15, 4: 1.39 },   // 실측 1.001 / 1.150 / 1.392
  'Gemma 4 e4b': { 16: 1.0, 8: 1.11, 4: 1.29 },   // 실측 0.993 / 1.110 / 1.287
  'Gemma 4 31b': { 16: 1.02, 8: 1.1, 4: 1.2 },    // 실측 1.019 / 1.100 / 1.199
  'Gemma 4 26b A4B': { 16: 1.01, 8: 1.1, 4: 1.2 }, // 실측 1.012 / 1.096 / 1.203
  // 비전 타워를 BF16으로 남긴 MLX 빌드(2026-12-29 HF API blobs): 4bit mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit@1ede117a 19,514,287,992 B
  //   (joaoalvarenga@c715f005 · Duckets@f6a1924d 동일) · 8bit netprojects/…-MLX-8bit@214f0e66 33,440,982,375 B(merge-pt/…-oQ8e@6ea90ab4 +164 B).
  'Muse-Glimmer-1.5-30B': { 16: 1.0, 8: 1.12, 4: 1.31 }, // 실측 1.000 / 1.123 / 1.311
  // MLX 빌드는 묶인 임베딩을 lm_head로 한 번 더 담는다: mlx-community/gemma-3-1b-it-8bit · -qat-4bit 헤더의 텐서 합
  'Gemma-3-1B-it': { 16: 1.0, 8: 1.39, 4: 1.47 },
  // 2026-12-31 추가 모델 — 4비트 빌드가 라우터·선형 어텐션·표·전문가 일부를 더 높은 정밀도로 남긴다(safetensors 합, HF API):
  //   Inkling 2 Mini     4bit mlx-community/Inkling-2-Mini-4bit@9c0e2960 17,308,326,283 B · 8bit lmstudio-community/Inkling-2-Mini-MLX-8bit@691e536a 18,052,035,392 B(전문가는 출시된 4비트 그대로)
  //   NemoChonk Nano 95B 4bit mlx-community/NemoChonk-Nano-95B-A7B-Preview-oQ4e-mtp@61c1d01d 58,436,220,163 B
  //   Qwen3.8-Flash-Next 4bit mlx-community/Qwen3.8-Flash-Next-4bit@07b5dc6c 111,519,423,247 B · 8bit mlx-community/Qwen3.8-Flash-Next-oQ8e-mtp@2a9de025 194,858,557,249 B
  //   GLM-5.3-Flash      4bit mlx-community/GLM-5.3-Flash-4bit@fa04cbc3 203,992,076,296 B · Hy4.1-flash 4bit Xylolabs/Hy4.1-flash-MLX-4bit@1870d8f6 131,751,810,300 B
  'Inkling 2 Mini': { 16: 1.0, 8: 0.69, 4: 1.32 },   // 실측 – / 0.684 / 1.312
  'NemoChonk Nano 95B': { 4: 1.17 },                 // 실측 1.167
  'Qwen3.8-Flash-Next': { 16: 1.0, 8: 1.09, 4: 1.24 }, // 실측 – / 1.083 / 1.239
  'GLM-5.3-Flash': { 4: 1.27 },                      // 실측 1.270
  'Hy4.1-flash': { 4: 1.2 },                         // 실측 1.196
};
// 텐서 목록이 카탈로그 행과 같은 체크포인트(이름만 다른 미러·파인튜닝)는 파서가 적어 둔 그 행의 보정을 쓴다.
// 장비를 주지 않은 호출(calcParamMemory(model, 4))은 종래대로 맥으로 본다.
function quantAdjustOf(model, bits, device) {
  if (buildOf(model, bits) || device?.type === 'gpu') return 1; // 저장소 링크: 실제 파일 크기에는 보정할 것이 없다 · 그래픽카드: MLX 파일이 아니다
  return quantAdjust[model.quantAdjustRow ?? model.name]?.[bits] || 1.0;
}

// Exact Gemma text-family identity:
// https://huggingface.co/google/gemma-4-E2B-it/blob/main/config.json
// Pinned llama.cpp/GGUF placement evidence (primary): per_layer_token_embd is classified as an
// input-layer tensor, and the input layer is always assigned to the CPU device / host buffer list
// regardless of -ngl, so it is never allocated in accelerator memory. The deduction rests on that
// placement alone. The loader's lazy read (TENSOR_READ_LAZY; default auto mode engages it only
// above 4 GiB) also resolves to the CPU buffer type but is a mode-dependent detail, not the
// justification — on-demand file reads are never counted as capacity, and unconditional host-RAM
// residency is not claimed. The host memory this tensor needs is not budgeted by the GPU verdict;
// a runtime that loads PLE onto the accelerator invalidates the deduction.
// https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/llama-model.cpp
// https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/llama-arch.cpp
// https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/models/gemma4.cpp
// https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/llama-model-loader.h
// https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/llama-model-loader.cpp
const PLE_OFFLOAD_FAMILIES = new Set(['gemma4_text']);
// FitLLM이 GGUF per_layer_token_embd 바이트로 재현해 검증한 PLE 텐서 형상 — pinned 공식 text_config 두 개가 전부다.
// 계열 허용만으로는 붙여넣은 config가 hidden_size_per_layer_input을 부풀려 GPU 가중치를 최대 99% 차감하고도
// "verified"를 받았다(2026-09-05 감사 §5.4). PLE 치수 두 개만 대조해도 곱의 세 번째 인자 num_hidden_layers가
// 열려 있어 공식 E2B 체크포인트에 45층을 선언하면 잔여 하한을 통과하고 GPU 가중치 59%를 차감했다(2026-09-05
// 독립 리뷰 P1). 그래서 검증 단위는 스칼라가 아니라 공식 config에 결합된 완전 profile — 층 수·hidden_size·
// intermediate_size·PLE 두 치수 — 이고, 어느 profile과도 완전히 일치하지 않는 조합은 검증되지 않은 것이므로 fail-closed.
// https://huggingface.co/google/gemma-4-E2B-it/blob/3e22461f65e89153144f8adb70e3b8c2cc9845a7/config.json
//   (sha256 1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330 · safetensors BF16 5,123,178,051)
// https://huggingface.co/google/gemma-4-E4B-it/blob/ee0ef6023621cff504d758262d4e04895a5af4a2/config.json
//   (sha256 33b10c02df3c2e8536cf323d29d53262aaa2f4d11dbe19bc729373fbe90295d4 · safetensors BF16 7,996,156,490)
// 텐서 형상 [vocab_size_per_layer_input, num_hidden_layers × hidden_size_per_layer_input]:
// https://github.com/huggingface/transformers/blob/4177486a9f199bd7be520eff14431071d5d41ec5/src/transformers/models/gemma4/configuration_gemma4.py
const PLE_VERIFIED_PROFILES = Object.freeze({
  gemma4_text: Object.freeze([
    // E2B: 35L × 1536 × 6144 · PLE 262144 × (35 × 256) = 2,348,810,240
    Object.freeze({ layerCount: 35, hiddenSize: 1536, intermediateSize: 6144, vocabSizePerLayerInput: 262144, hiddenSizePerLayerInput: 256 }),
    // E4B: 42L × 2560 × 10240 · PLE 262144 × (42 × 256) = 2,818,572,288
    Object.freeze({ layerCount: 42, hiddenSize: 2560, intermediateSize: 10240, vocabSizePerLayerInput: 262144, hiddenSizePerLayerInput: 256 }),
  ]),
});

// MLA cache structure:
// https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py
// https://github.com/ggml-org/llama.cpp/blob/master/src/llama-kv-cache.cpp
// MTP trunk/draft separation:
// https://github.com/ggml-org/llama.cpp/blob/master/src/llama-hparams.cpp
// https://github.com/ggml-org/llama.cpp/blob/master/src/llama-model.cpp
const STRUCTURAL_ASSUMPTIONS = Object.freeze({
  mla: Object.freeze({
    id: 'mla-compressed-latent-cache',
    statement: 'KV memory assumes a compressed-latent MLA artifact or mode; legacy non-MLA GGUF or an explicitly uncompressed mode invalidates this estimate.',
  }),
  ple: Object.freeze({
    id: 'ple-llamacpp-non-gpu-residency',
    statement: 'GPU weight memory excludes the verified Gemma 4 PLE tensors only because the pinned llama.cpp/GGUF path assigns the per_layer_token_embd input-layer tensor to CPU/host buffers instead of accelerator memory; that host memory is not budgeted here, and a runtime that loads PLE onto the accelerator invalidates this estimate.',
  }),
  inputTable: Object.freeze({
    id: 'llamacpp-input-table-in-ram',
    statement: 'The token table (the input embedding) is not counted on the card: llama.cpp and the programs built on it (Ollama, LM Studio) keep it in system RAM however many layers you put on the card. A runtime that loads it on the card, such as vLLM or ExLlama, needs that much more.',
  }),
  pleNgram: Object.freeze({
    id: 'ngram-table-llamacpp-non-gpu-residency',
    statement: 'GPU weight memory excludes the n-gram embedding table only because llama.cpp never puts that tensor (per_layer_token_embd) on a graphics card: a table above 4 GiB is read from the GGUF file while the model runs (--lazy-mode auto), so keep the file on a fast SSD. That storage is not budgeted here, and a runtime that loads the table onto the accelerator invalidates this estimate.',
  }),
  indexKeys: Object.freeze({
    id: 'sparse-attention-index-keys',
    statement: 'KV memory includes the index keys that llama.cpp keeps for every token on the sparse-attention layers that choose what to look at, at the chosen KV precision. Models that pool these keys (Qwen4, Qwen3.8-Flash-Next, GLM-5.3-Flash, Hy4.1-flash) need less in Transformers, which keeps one pooled key per four tokens.',
  }),
  compressedKv: Object.freeze({
    id: 'deepseek-compressed-sparse-kv',
    statement: "KV memory follows the cache buffers of DeepSeek's reference inference code: every layer keeps a sliding-window cache, and only the layers that compress their own KV keep a compressed cache (one entry per compress_ratio tokens) plus indexer keys; layers that reuse an earlier layer's cache add nothing. Elements are counted at the chosen KV precision (16-bit matches the reference code's bf16 buffers; FP8/FP4 block scales are not counted separately), plus the compressors' fp32 state, V4.1's Engram token history and a 512 MiB indexer prefill workspace (vLLM's default bound, VLLM_SPARSE_INDEXER_MAX_LOGITS_MB); on linked GB10 units all of it is counted on every unit. Whole-prompt prefill as in DeepSeek's reference generate.py needs far more workspace and is not modeled, nor is a runtime that caches uncompressed KV. V4.1's Engram tables are counted at no less than their FP8 storage (8.25 bits with scales) whatever the weight quantization; the vision tower and MTP/DSpark draft weights count as resident weights.",
  }),
  nativeFp4: Object.freeze({
    id: 'native-fp4-expert-weights',
    statement: 'This release ships its expert weights in FP4 (4-bit E2M1 values plus one E8M0 scale per 32, 4.25 bits — the MXFP4 layout). At any weight precision above 4.25 bits they are counted at that shipped size, because llama.cpp GGUF builds (native MXFP4 type) and MLX MXFP4 builds keep them as released; only the other weights follow the chosen quantization. Where public GGUF files that keep them are known (gpt-oss, NemoChonk Nano), the weights are the bytes of such a file, named in the answer; where none is known (the DeepSeek-V4 family), they are never counted below the released checkpoint itself. Builds that re-expand the experts to 8 or 16 bits are larger without adding precision and are not what this counts; below 4.25 bits the experts are counted at the chosen precision.',
  }),
  oneChatSlot: Object.freeze({
    id: 'llamacpp-one-chat-slot',
    statement: 'Memory that llama.cpp keeps for each chat (the sliding window, or the recurrent state of a hybrid model) is counted for one chat slot, which is what -np 1 allocates and what Ollama uses by default. llama-server and LM Studio open four slots by default and then keep four of them: about 2.3 GiB more for Gemma 4 31B at 16-bit, about 0.4 GiB more for Qwen 3.6 27B. If memory is short, start llama-server with -np 1 or set Max Concurrent Predictions to 1 in LM Studio.',
  }),
  safetensorsBuild: Object.freeze({
    id: 'safetensors-build-runtime',
    statement: 'Weights are the real size of the safetensors files in this repository. Such a build runs on vLLM, SGLang or Transformers, not on llama.cpp, while the cache and buffers here follow llama.cpp; vLLM also claims most of the card in advance (--gpu-memory-utilization).',
  }),
  fileHeaderUnread: Object.freeze({
    id: 'file-header-unread',
    statement: 'The first bytes of this file could not be read, so its layer structure comes from the base_model label of the repository and was not checked against the file itself.',
  }),
  tableSizeUnread: Object.freeze({
    id: 'table-size-unread',
    statement: "The size of the lookup table could not be read from this file, so the smallest table of this model's public files is assumed to stay off the card. The card may need less than shown.",
  }),
  mlxUnquantizableKv: Object.freeze({
    id: 'mlx-unquantizable-kv-cache',
    statement: "The KV cache is counted at 16-bit, not at the precision you chose: mlx-lm cannot quantize the cache of a model with a sliding window, a compressed cache, or a head width that is not a multiple of 64. Its --kv-bits option stops with an error or leaves the cache at 16-bit.",
  }),
  unquantizableKv: Object.freeze({
    id: 'llamacpp-unquantizable-kv-cache',
    statement: "The KV cache is counted at 16-bit, not at the precision you chose: llama.cpp stores 8-bit and 4-bit caches in blocks of 32 values, this model's attention head width is not a multiple of 32, and llama.cpp refuses to start with such a cache. Leave the cache type at its default (f16).",
  }),
  mlxTable: Object.freeze({
    id: 'mlx-prompt-score-table',
    statement: "While it reads a long prompt, MLX keeps a score table of attention heads × 2,048 prompt tokens × context for this model's attention width, and that memory is counted here (mlx-lm and Ollama's MLX runner read 2,048 tokens at a time). M5 and newer chips need a quarter to half of it with macOS 26.2 and MLX 0.32.5 or later; without a chip name the count is for M1 to M4. On those, mlx-lm's --prefill-step-size 512 cuts it to a quarter; GGUF files in llama.cpp do not need it.",
  }),
  mlxTableAnyChip: Object.freeze({
    id: 'mlx-prompt-score-table',
    statement: "While it reads a long prompt, MLX keeps a score table of attention heads × 2,048 prompt tokens × context, and that memory is counted here. With this model and cache precision it is needed on every Apple chip. mlx-lm's --prefill-step-size 512 cuts it to a third or less, and GGUF files in llama.cpp do not need it.",
  }),
  mlxTableShortSteps: Object.freeze({
    id: 'mlx-short-step-score-table',
    statement: "MLX reads a prompt 2,048 tokens at a time. On this chip, with macOS 26.2 and MLX 0.32.5 or later, it needs a score table only for a step that is too short for its fast path, such as the last one of a prompt; the largest such table is counted here. Older versions need it for every step, which is two to four times as much.",
  }),
  mlxUnmeasured: Object.freeze({
    id: 'mlx-long-prompt-not-measured',
    statement: "On a Mac, the memory MLX needs to read a long prompt is only a flat allowance for this model: its compressed cache has not been measured there yet, so answers at a long context may be too low.",
  }),
  metalBiasTable: Object.freeze({
    id: 'llamacpp-metal-position-table',
    statement: "On a Mac, llama.cpp builds a full table of this model's position scores while it reads the prompt (context × 512 tokens × 200 bytes), and that memory is counted here. Graphics cards no longer need it, and the fix for Mac is still open (llama.cpp pull request 32808). Current MLX code splits the table into small pieces, so an MLX build needs much less at a long context.",
  }),
  macLimit: Object.freeze({
    id: 'macos-graphics-memory-limit',
    statement: "By default macOS lets graphics use two thirds of the memory on Macs up to 32 GB and three quarters on larger ones, somewhat more since macOS 26 (51.8 of 64 GB, 107.5 of 128). This run, together with the program itself, needs more than two thirds or three quarters. If it stops or crawls, raise the limit until the next restart: sudo sysctl iogpu.wired_limit_mb=N, with N in megabytes, larger than the run and smaller than the Mac's memory.",
  }),
  macLimitSince26: Object.freeze({
    id: 'macos-26-graphics-limit',
    statement: "FitLLM counts with the memory that macOS before version 26 lets graphics use. Since macOS 26 it is more by default (11.8 of 16 GB, 13.3 of 18, 17.8 of 24), and this run is inside that. On macOS 26 or later it may run while little else is open: of eight public runs in that range, six worked.",
  }),
  mtp: Object.freeze({
    id: 'mtp-ordinary-generation',
    statement: 'KV memory assumes ordinary non-speculative generation; an MTP draft context is not included.',
  }),
  clusterSplit: Object.freeze({
    id: 'gb10-cluster-tensor-parallel-incompatible',
    statement: "This model's attention or KV head counts do not divide across the units, so vLLM and TensorRT-LLM refuse a tensor-parallel split of this size; no cluster fit is claimed (a layer split, not modeled here, might still run it).",
  }),
  cluster: Object.freeze({
    id: 'gb10-cluster-tensor-parallel',
    statement: 'Several GB10 units add up for one model only under a runtime that splits it across them over ConnectX-7 — vLLM with Ray or TensorRT-LLM, tensor parallel equal to the unit count (NVIDIA supports two units by a direct QSFP cable and four through a RoCE switch, on DGX OS from April 2026). Ollama and LM Studio use one unit. Each unit keeps its own DGX OS and runtime reserve and its own activation buffers, and the KV cache is counted as replicated when the model has fewer KV heads than units or uses an MLA latent cache; a layer (pipeline) split would need less. Network and NCCL buffers and uneven splits are not budgeted.',
  }),
  unified: Object.freeze({
    id: 'gb10-unified-memory-reserve',
    statement: 'GB10 systems share one 128 GB LPDDR5x pool between DGX OS, CPU processes and the GPU. The reserve subtracts the 6.3 GiB the OS cannot see on current DGX OS (121.7 GiB visible; early firmware shows about 2 GiB less), about 5 GiB of idle DGX OS use and a 2 GiB runtime allowance. On one unit the GGUF weights count at their file size with no extra percentage, plus 15% of the KV cache and an activation allowance that grows with context. That is calibrated on public llama.cpp and Ollama allocation logs on GB10 with flash attention on — the default in both (--flash-attn auto) — whose compute buffers were 0.5–1.7 GiB on top of the weights and KV cache (fixtures/measured.json). With flash attention off, llama.cpp holds the full attention scores (context × batch × heads × 4 bytes, about 24 GiB for 48 heads at 262K tokens and batch 512), and vLLM adds CUDA-graph memory and pre-allocates its KV pool; neither is budgeted. Other running apps, the file page cache and llama-server\'s host-side prompt cache (--cache-ram, 8 GiB by default) and context checkpoints are not budgeted, and weights are assumed resident once: a loader that keeps an mmap page-cache copy can need up to the weight size again while loading.',
  }),
});

function guardedPleParamsB(model) {
  return model.pleOffloadVerified === true && model.pleParams && model.pleParams < model.totalParams
    ? model.pleParams
    : 0;
}

// PLE 차감은 "CPU/host 버퍼는 accelerator 메모리가 아니다"가 성립하는 디스크리트 GPU에서만 쓴다.
// 통합 메모리(GB10)에서는 host 버퍼도 같은 풀이라 차감하면 그만큼 거짓 fits가 된다.
function pleDeductionApplies(device) {
  return Boolean(device && device.type === 'gpu' && !device.unifiedMemory);
}

// 대화 슬롯 수가 판정을 바꿀 만한 모델인가 — 네 슬롯(llama-server --parallel auto = 4 · LM Studio 기본 4)은 슬라이딩 창과 순환 상태를 3개씩 더 잡는다
// (전 문맥 캐시는 슬롯끼리 나눠 쓴다: kv_unified). 16비트에서 그 몫이 0.25 GiB(24GB 카드의 1%)를 넘을 때만 전제로 밝힌다
// (gpt-oss 창 128칸은 0.01 GiB라 소음일 뿐이다). 순환 상태 4개 할당 로그 = https://github.com/ggml-org/llama.cpp/issues/19345
//   https://github.com/ggml-org/llama.cpp/blob/46974534e211561782ef15fe145db495d09871de/tools/server/server.cpp (n_parallel = 4, kv_unified = true)
//   https://lmstudio.ai/docs/app/advanced/parallel-requests ("By default, Max Concurrent Predictions is set to 4")
//   https://github.com/ollama/ollama/blob/16d307bab08134bb7c56d7b13aee7c225b4172b7/server/sched.go (numParallel = max(OLLAMA_NUM_PARALLEL, 1))
const SLOT_PREMISE_MIN_GB = 0.25;
function slotCountMatters(model, device) {
  if (!isSingleDiscreteCard(device) || (model.builds && model.builds.kind !== 'gguf')) return false; // 슬롯은 llama.cpp의 것이다
  const windowBytes = model.slidingWindow > 0 && !model.compressedKv && !model.mlaKvLoraRank
    ? 2 * model.kvHeads * model.kvHeadDim * 2 * slidingSplit(model).localLayers * model.slidingWindow
    : 0;
  return (3 * (windowBytes + calcLinearState(model).totalBytes)) / 1024 ** 3 > SLOT_PREMISE_MIN_GB;
}

// 맥에서 MLX로 긴 프롬프트를 읽는 전제 — 점수 표가 1 GiB를 넘을 때만(기본 8K 문맥에서는 거의 모든 모델이 그 아래다).
const MLX_TABLE_PREMISE_MIN_GB = 1;
function mlxPremise(model, device, kvBits, bits, ctx) {
  if (device?.type !== 'apple' || !ctx || isMacGguf(model, bits, device)) return null;
  if (model.compressedKv) return STRUCTURAL_ASSUMPTIONS.mlxUnmeasured;
  const table = (chip) => mlxPromptMemory(model, ctx, kvBits, { ...device, chip }).tableGB;
  const full = table(null);
  if (full <= MLX_TABLE_PREMISE_MIN_GB) return null;
  if (table('M5') > full * 0.9) return STRUCTURAL_ASSUMPTIONS.mlxTableAnyChip;
  return chipGeneration(device.chip) >= 5 ? STRUCTURAL_ASSUMPTIONS.mlxTableShortSteps : STRUCTURAL_ASSUMPTIONS.mlxTable;
}

// kvBits·bits·ctx(선택) = 사용자가 고른 캐시·가중치 정밀도와 문맥 — 그 조건에서만 성립하는 전제를 붙이는 데 쓴다.
export function structuralAssumptions(model, device, kvBits, bits, ctx) {
  const result = [];
  if (model.mlaKvLoraRank) result.push(STRUCTURAL_ASSUMPTIONS.mla);
  if (model.compressedKv) result.push(STRUCTURAL_ASSUMPTIONS.compressedKv);
  if (model.indexerKeyDim) result.push(STRUCTURAL_ASSUMPTIONS.indexKeys);
  if (pleDeductionApplies(device) && guardedPleParamsB(model)) {
    result.push(model.pleKind === 'ngram' ? STRUCTURAL_ASSUMPTIONS.pleNgram : STRUCTURAL_ASSUMPTIONS.ple);
  }
  if (inputTableBytes(model, bits, device) > INPUT_TABLE_PREMISE_MIN_GB * 1024 ** 3) result.push(STRUCTURAL_ASSUMPTIONS.inputTable);
  if (nativeFp4ParamsB(model)) result.push(STRUCTURAL_ASSUMPTIONS.nativeFp4);
  if (model.builds?.kind === 'safetensors') result.push(STRUCTURAL_ASSUMPTIONS.safetensorsBuild);
  if (model.builds?.headUnread) result.push(STRUCTURAL_ASSUMPTIONS.fileHeaderUnread);
  if (pleDeductionApplies(device) && guardedPleParamsB(model) && buildOf(model, bits)?.tableUnread) result.push(STRUCTURAL_ASSUMPTIONS.tableSizeUnread);
  if (cacheStaysF16(model, kvBits, device, bits)) result.push(device.type === 'apple' && !isMacGguf(model, bits, device) ? STRUCTURAL_ASSUMPTIONS.mlxUnquantizableKv : STRUCTURAL_ASSUMPTIONS.unquantizableKv);
  if (model.metalBiasTableBytes && isMacGguf(model, bits, device)) result.push(STRUCTURAL_ASSUMPTIONS.metalBiasTable);
  const mlx = mlxPremise(model, device, cacheBitsOf(model, kvBits ?? 16, device, bits), bits, ctx);
  if (mlx) result.push(mlx);
  if (!model.chatSlots && slotCountMatters(model, device)) result.push(STRUCTURAL_ASSUMPTIONS.oneChatSlot);
  if (model.mtpLayerCount > 0) result.push(STRUCTURAL_ASSUMPTIONS.mtp);
  if (device?.unifiedMemory) result.push(STRUCTURAL_ASSUMPTIONS.unified);
  if (device?.clusterUnits > 1) result.push(STRUCTURAL_ASSUMPTIONS.cluster);
  if (device?.clusterUnits > 1 && !clusterTensorParallelOk(model, device)) result.push(STRUCTURAL_ASSUMPTIONS.clusterSplit);
  return result.map((item) => ({ ...item }));
}

function residentParamsB(model, device) {
  const ple = guardedPleParamsB(model);
  return pleDeductionApplies(device) && ple ? model.totalParams - ple : model.totalParams;
}

// 저장 정밀도 아래로 내려가는 경로가 검증되지 않은 가중치 — 선택한 양자화가 더 낮아도 이 bpw 밑으로 세지 않는다(보수적 하한).
// DeepSeek-V4.1 Engram n-gram 표: 공식 체크포인트·참조 코드 모두 FP8(E4M3) + 32원소당 E8M0 스케일 1B = 8.25 bit로 둔다
// ("the table stays fp8 as stored: rows are dequantized with `scale` on lookup"). 4bit 변환을 검증한 런타임이 없다.
//   https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/inference/model.py (ParallelEngramEmbedding)
const ENGRAM_MIN_BPW = 8 + 8 / 32;
function precisionFloorBytes(model, bits) {
  return model.engramParams ? model.engramParams * 1e9 * Math.max(0, ENGRAM_MIN_BPW - bits) / 8 : 0;
}

// 출시 체크포인트가 FP4로 내놓은 가중치(nativeFp4Params, B) — 반대 방향의 하한이다: 이 텐서는 선택한 정밀도가 더 높아도
// 출시 저장 크기 위로 세지 않는다. 형식은 E2M1 4bit + 32원소당 E8M0 스케일 1B = 4.25 bit(MXFP4 배치) — 바이트로 확인:
//   gpt-oss-120b 114,661,785,600 × 4.25/8 + BF16 2,167,371,072 × 2 = 65,248,815,744 B vs 샤드 합 65,248,893,184 B(차 77 KB = 헤더).
// GGUF는 MXFP4를 자체 타입으로 담고(ggml.h GGML_TYPE_MXFP4), llama-quantize는 이미 양자화된 텐서를 --allow-requantize 없이
// 다시 양자화하지 않는다(llama-quant.cpp "requantizing from type %s is disabled"):
//   https://github.com/ggml-org/llama.cpp/blob/970b51ce7c9ba5fff0726c5e9994f1c2f0e4eedc/ggml/include/ggml.h
//   https://github.com/ggml-org/llama.cpp/blob/970b51ce7c9ba5fff0726c5e9994f1c2f0e4eedc/src/llama-quant.cpp
// 공개 GGUF도 Q4_K_M~F16 어느 단계든 이 텐서를 그대로 둔다(HF 파일 목록 2026-10-23 — 행 주석에 단계별 바이트).
// 그래서 4.25 bit보다 높은 정밀도에서는 이 몫만 4.25 bit로 세고 나머지는 선택한 정밀도 그대로 센다. 8·16bit로 다시 편 빌드
// (lmstudio-community/gpt-oss-120b-MLX-8bit 124,168,924,424 B = 115.6 GiB)는 품질 이득 없이 크기만 키우므로 기준으로 삼지 않는다.
// 4.25 bit 미만은 다시 양자화한 빌드라 선택한 정밀도로 센다(종래와 같음 — DeepSeek-V4 UD-IQ1·Q2·Q3 GGUF가 실제로 그렇다).
// FP8(E4M3)은 이 부류가 아니다: GGUF에 FP8 타입이 없어 Q8_0(8.5 bit)·BF16으로 다시 쓴다 — GLM-5.3 FP8 출시 755,632,050,320 B인데
// unsloth/GLM-5.3-GGUF Q8_0 801,357,677,216 B · BF16 1,507,988,027,936 B(@346b359)라 종래 단계별 계산이 공개 파일과 맞는다.
const FP4_STORAGE_BPW = 4 + 8 / 32;
// 검증된 PLE 차감과는 함께 쓰지 않는다 — 두 몫이 겹치지 않는다는 증거가 없으면 이중 차감으로 가중치가 음수까지 내려간다
// (Codex 검수: E4B 형상 + mxfp4 선언 + U8 7.8B 합성 입력에서 FP16 −1.0 GiB). 카탈로그에 둘 다 가진 행은 없다.
function nativeFp4ParamsB(model) {
  const p = model.nativeFp4Params;
  return p > 0 && p < model.totalParams && !guardedPleParamsB(model) ? p : 0;
}
// 이름만으로 답할 때의 파일(행의 ggufFiles ← PUBLIC_GGUF). 단계 평균 bpw 공식은 실제 파일과 ±15%까지 다르다 — 같은 이름 단계라도 텐서마다
// 형식이 다르고(llama-quantize 기본 규칙 + 배포자 설정), 그 몫이 Llama-3.1-8B(GPU_QUANTS 기준 모델)와 다르기 때문이다. 원인은 네 가지다:
//  ① 배포자 설정 — ggml-org는 Qwen3.6·3.8의 어텐션 텐서를 Q4_K_M에서도 Q8_0으로 두고, bartowski는 어텐션을 Q6_K·Q8_0으로 올린다.
//     poolside는 Laguna-S Q4_K_M에서 전문가 8층을 BF16으로 둔다(89.4 GiB, 다른 배포자 Q5_K_M 78.2보다 크다).
//  ② 행 길이가 K-quant 블록 256의 배수가 아닌 텐서는 더 큰 형식으로 대체된다(Q4_K→Q5_0, Q6_K→Q8_0) — Gemma-4-26B-A4B 전문가
//     down(704), Gemma-3-1B 전체(1152), gpt-oss(2880).
//  ③ 묶인(tied) 임베딩은 출력 자리라 Q6_K 이상으로 저장된다 — 어휘가 큰 소형 모델(Gemma 262K, Llama-3.2 128K)은 그 몫이 크다.
//  ④ 묶인 lm_head를 따로 담은 GGUF — Qwen3-0.6B·1.7B는 공식·unsloth GGUF만 임베딩 1회이고 나머지는 output을 따로 담아 26–33% 크다.
// ①은 아키텍처 config로 예측할 수 없다 — 그래서 실제 파일의 바이트를 센다. 단계는 GPU_QUANTS의 bpw와 정확히 같은 요청에서만 안다(Mac 4·8·16bit는 MLX라 해당 없음).
function publicGgufOf(model, bits) {
  const tier = GPU_QUANTS.find((q) => q.bpw === bits)?.tier;
  return (tier && model.ggufFiles?.[tier]) || null;
}
// 낱말 표(per_layer_token_embd)의 바이트 — 이름으로 물으면 센 파일의 것, 붙여넣은 파일이면 그 파일에서 읽은 것. 못 읽었으면 그 모델의 공개 파일 가운데 가장 작은 표,
// 그것도 모르면 0(전부 카드에 올린 것으로 센다). 같은 단계로 좁히지 않는다: ggml-org의 Qwen4-35B-A3B Q8_0은 표를 4비트로 둔다(10.7 GiB, 다른 배포자는 20.3).
function lookupTableBytes(model, bits) {
  if (!model.builds) return publicGgufOf(model, bits)?.counted[3] || 0;
  const build = buildOf(model, bits);
  if (build?.tableBytes < build?.bytes) return build.tableBytes;
  const tables = Object.values(model.ggufFiles || {}).flatMap((files) => Object.values(files)).map((f) => f[3]).filter(Boolean);
  return tables.length ? Math.min(...tables) : 0;
}
// GPU 밖(호스트 메모리)에 놓이는 낱말 표의 크기 — 파일을 모르는 단계는 단계 평균 bpw 근사.
function pleHostBytes(model, bits, device) {
  const ple = pleDeductionApplies(device) ? guardedPleParamsB(model) : 0;
  return ple ? lookupTableBytes(model, bits) || ple * 1e9 * (bits / 8) : 0;
}
// FP4 할인을 쓰는 단계의 하한 — 위 공식은 비전문가 몫을 단계 평균으로 세서 실제 파일보다 작을 수 있다(gpt-oss 0.1–3.7%:
// hidden 2880이 K-quant 블록 256으로 나눠지지 않아 llama.cpp가 일부 텐서를 Q8_0으로 둔다). 그래서
//  ① 그 단계의 공개 GGUF 크기가 알려져 있으면(ggufFiles) 그 바이트로 세고,
//  ② 모르면 출시 체크포인트 크기(fp4ReleaseBytes)보다 작게 세지 않는다 — 공개 파일 없이는 출시본이 확인된 유일한 바이트다.
//     GGUF F16 단계는 출시본보다 조금 크다: 1차원 텐서·바이어스를 F32로 담는다(gpt-oss F16 GGUF / 출시본 = 1.0018 · 1.0023,
//     행 주석의 바이트). 그래서 F16 단계의 ②에는 0.25%를 더한다.
// FP4 행의 기준 파일은 출시 FP4 텐서를 그대로 둔 빌드다 — 전문가를 8·16bit·K-quant로 다시 편 빌드(DevQuasar·mradermacher gpt-oss,
// teamblobfish·DevQuasar·batiai DeepSeek-V4)는 기준으로 삼지 않는다(nativeFp4 전제 문구).
const GGUF_F16_SMALL_TENSOR_ALLOWANCE = 1.0025;
function fp4ReleaseFloorBytes(model, bits) {
  const release = model.fp4ReleaseBytes;
  if (!(Number.isSafeInteger(release) && release > 0)) return 0;
  const q = GPU_QUANTS.find((x) => x.bpw === bits);
  return q?.tier === 'FP16' ? release * GGUF_F16_SMALL_TENSOR_ALLOWANCE : release;
}
// 입력 단어표(token_embd) — llama.cpp는 입력층을 언제나 CPU에 둔다. 카드에 몇 층을 올리든(-ngl) 이 표는 시스템 메모리에 있다.
//   https://github.com/ggml-org/llama.cpp/blob/8b4b3558f1459c13e4aa38d5c94d306a00dc6acd/src/llama-model.cpp ("there is very little benefit to offloading the input layer")
// 공개 GGUF 50개에서 llama-fit-params(b13845)가 카드에 잡은 가중치와 1 MiB 안에서 같은 규칙이다(test/input-table.test.mjs). 2.25.0까지는 카드에 있다고 셌다.
// 출력층이 따로 있는 모델만 뺀다 — 묶인 모델은 같은 표를 출력층으로 카드에 한 번 더 올린다. 행의 separateOutput 또는 공식 config의
// tie_word_embeddings: false가 근거이고, 모르면 빼지 않는다. vLLM 같은 다른 런타임(safetensors)은 표도 카드에 올린다.
// 이름만으로 답할 때와 목록에 있는 파일을 붙여넣었을 때는 그 파일의 머리글에서 읽은 크기를 쓴다. 처음 보는 파일과 파일을 모르는 단계는 어휘 × 폭 × 공개 파일이 그 단계에서 쓴 가장 작은 형식
// (4비트 단계는 IQ4_XS, 5비트 단계는 Q4_K) — 표를 더 크게 둔 파일에서는 덜 뺀 만큼 높게 답한다.
const INPUT_TABLE_PREMISE_MIN_GB = 0.5; // 이보다 작으면 다른 런타임에서도 판정을 거의 바꾸지 않아 전제로 적지 않는다
const INPUT_TABLE_BITS = { 4: 4.25, 5: 4.5, 6: 6.5625, 8: 8.5, 16: 16 };
const hasSeparateOutput = (model) => model.separateOutput ?? model.ggufFileSource?.config?.tie_word_embeddings === false;
function inputTableBytes(model, bits, device) {
  if (!isSingleDiscreteCard(device) || (model.builds && model.builds.kind !== 'gguf')) return 0;
  const counted = model.builds ? null : publicGgufOf(model, bits)?.counted;
  if (counted) return counted[2] || 0;
  const build = buildOf(model, bits);
  if (build?.inputTableBytes >= 0) return build.inputTableBytes;
  if (!hasSeparateOutput(model)) return 0;
  const tier = build ? Object.keys(model.builds.files).find((t) => model.builds.files[t] === build) : GPU_QUANTS.find((q) => q.bpw === bits)?.tier;
  if (!/^(?:UD-)?(?:I?Q\d|B?F16|FP16)/i.test(tier ?? '')) return 0;
  const source = model.ggufFileSource?.config;
  const cells = (model.vocabSize || source?.vocab_size || model.compressedKv?.vocabSize || 0) * (model.hiddenSize || source?.hidden_size || 0);
  return (cells * (INPUT_TABLE_BITS[tierBits(tier)] || 0)) / 8;
}
// 본체와 함께 장비에 올라가는 파일(이미지 인코더 · 초안 모델) — model.alsoLoaded = [{ what, bytes }]. 명령이 그것까지 올릴 때만 붙는다(ollamaFile · withEncoder).
const alongsideBytes = (model) => (model.alsoLoaded || []).reduce((sum, f) => sum + f.bytes, 0);
export const withEncoder = (model, encoder) => (encoder ? { ...model, alsoLoaded: [{ what: 'image encoder', bytes: encoder.bytes }] } : model);
// 가중치 바이트의 단일 진실원 — calcParamMemory·calcMaxContext가 같은 식을 쓴다(인라인 중복 금지).
const weightBytes = (model, bits, device) => fileWeightBytes(model, bits, device) - inputTableBytes(model, bits, device) + alongsideBytes(model);
function fileWeightBytes(model, bits, device) {
  const build = buildOf(model, bits); // 붙여넣은 저장소의 파일 — 공식 대신 실제 바이트
  if (build) return build.bytes - (hostTableTensor(model, device) ? lookupTableBytes(model, bits) : 0);
  const counted = model.builds ? null : publicGgufOf(model, bits)?.counted;
  if (counted) return counted[1] - (pleDeductionApplies(device) && guardedPleParamsB(model) ? counted[3] || 0 : 0);
  const resident = residentParamsB(model, device);
  const fp4 = bits > FP4_STORAGE_BPW ? Math.min(nativeFp4ParamsB(model), resident) : 0;
  const bytes = fp4
    ? (resident - fp4) * 1e9 * (bits / 8) + fp4 * 1e9 * (FP4_STORAGE_BPW / 8) + precisionFloorBytes(model, bits)
    : resident * 1e9 * (bits / 8) + precisionFloorBytes(model, bits);
  return Math.max(bytes, fp4 ? fp4ReleaseFloorBytes(model, bits) : 0);
}
// 같은 단계 이름의 다른 공개 파일이면 이 장비에서 얼마나 더 드나. moreGB = 우리가 센 것보다 더 드는 몫(덜 들면 음수). 붙여넣은 저장소는 파일이 정해져 있어 null.
function publicFilesOf(model, bits, device) {
  const files = model.builds ? null : publicGgufOf(model, bits);
  if (!files) return null;
  const GB = 1024 ** 3;
  const counted = weightBytes(model, bits, device) - alongsideBytes(model);
  const other = ([repo, bytes, inputTable = 0, lookupTable = 0]) => {
    const onDevice = bytes - (isSingleDiscreteCard(device) ? inputTable : 0) - (pleDeductionApplies(device) && guardedPleParamsB(model) ? lookupTable : 0);
    return { repo, sizeGB: bytes / GB, moreGB: ((onDevice - counted) / GB) * (1 + weightOverheadRatio(device, model, bits)) };
  };
  return {
    tier: GPU_QUANTS.find((q) => q.bpw === bits).tier,
    counted: { repo: files.counted[0], sizeGB: files.counted[1] / GB },
    ...(files.largest ? { largest: other(files.largest) } : {}),
    ...(files.smallest ? { smallest: other(files.smallest) } : {}),
  };
}
// '넉넉'에 남겨 둘 여유 — 장비의 여유 비율과, 같은 이름의 가장 큰 공개 파일이면 더 드는 몫 가운데 큰 쪽
const headroomGB = (device, moreGB) => Math.max(device.memoryGB * device.headroomRatio, moreGB || 0);

export function calcParamMemory(model, bits, device) {
  if (!model.totalParams) return { totalGB: 0, activeGB: null };
  const bpe = bits / 8;
  const baseTotalGB = weightBytes(model, bits, device) / 1024 ** 3;
  const baseActiveGB = model.activeParams ? (model.activeParams * 1e9 * bpe) / 1024 ** 3 : null;
  // quantAdjust는 정수 bits(Apple NVFP4/MXFP8 4/8/16) 보정용. GGUF는 weightBpw가 소수(4.8944 등)라
  // 매치 안 돼 multiplier=1.0 — 이는 *의도*다: GGUF bpw는 블록 스케일 등 실측 오버헤드를 이미 포함하므로
  // Apple 보정을 또 곱하면 이중계상. ⚠️ 단 기준 bpw는 Llama-3.1-8B 실측이라 소형모델은 임베딩 비중↑로
  // 약간 과소추정될 수 있음(v1 근사 — 모델별 .gguf 실크기 보정은 v2, spec §6).
  const multiplier = quantAdjustOf(model, bits, device);
  return { totalGB: baseTotalGB * multiplier, activeGB: baseActiveGB ? baseActiveGB * multiplier : null };
}

// 런타임 오버헤드 — 그래픽카드 한 장은 llama.cpp가 잡는 버퍼(아래 2.25.0), 맥은 MLX가 잡는 것 + 고정 2 GiB(아래 2.26.0), 그 밖은 양자화 메타(12%) + KV 블록 padding(15%) + 활성화 버퍼
// ⚠ 이 상수들을 특정 숫자에 맞추려 하지 말 것. 예전 주석은 'Qwen3.6 35B @130K @8bit →
// 이론 43GB, 실제 ~54GB'라고 적었으나 그 '실제 54GB'를 뒷받침하는 측정 픽스처가 없고
// (system_total_peak 0행), 엔진은 그 시나리오에서 49.94 GiB를 낸다. 2026-09-03 조사: 54는
// 주장이 도입된 커밋 시점 엔진에서도 나오지 않았다(49.88). total-to-run 캘리브레이션은 아직 없다.
//
// 가중치 12% 몫의 예외 — GB10 한 대(llama.cpp·Ollama, GGUF): 0. GGUF tier bpw는 블록 스케일·비양자 텐서를 이미 포함한
// 파일 평균이라 12%를 또 얹으면 이중 계상이다. 공개 실측(fixtures/measured.json GB10 4건, 2026-10-20 검증)이 근거:
//   ASUS Ascent GX10 · Qwen3.6-35B-A3B BF16 — CUDA0 model buffer 66,221.98 MiB + CUDA_Host 970.00 MiB = 파일 65.62 GiB 그대로,
//   가중치 외 계산 버퍼는 0.49 GiB(65K)·0.70 GiB(102K)인데 12% 몫은 7.82 GiB였다(https://github.com/ollama/ollama/issues/16610 첨부 로그).
//   DGX Spark · Gemma 4 31B F16 65K: nvidia-smi 64,107 MiB vs 계산 69.34 GiB(https://forums.developer.nvidia.com/t/366162).
// KV padding 15%·활성화 몫·reserve의 런타임 2 GiB는 그대로 둔다(호스트 쪽 버퍼·CUDA 컨텍스트는 위 로그에 안 잡힌다).
// 근거 범위 = flash attention을 켠 llama.cpp·Ollama(둘 다 기본값 auto: llama.cpp common/common.h flash_attn_type,
//   ollama llm/llama_server.go LlamaServerFlashAttention). flash attention을 끈 경로(KQ 점수 전체 보유)·vLLM은 전제 문구로 밝힌다.
// 여러 장(디스크리트)·GB10 클러스터(vLLM·TensorRT-LLM)는 비교할 실측이 모자라 12%·15%를 유지한다. 맥은 2.26.0부터 MLX가 잡는 것을 센다(아래).
const WEIGHT_OVERHEAD_RATIO = 0.12;
const KV_OVERHEAD_RATIO = 0.15;
const ACTIVATION_GB_PER_TOKEN = 0.00003;
//
// 그래픽카드 한 장(GGUF · llama.cpp 계열) — 2.25.0부터 비율로 얹지 않고 llama.cpp가 실제로 잡는 버퍼를 센다. 2.24.0까지의 12%·15%·토큰당
// 31.5 KiB는 근거가 없었고, RTX 4090에서 19.79 GiB로 돈 Qwen3.8-27B 64K를 27.23 GiB "안 맞음"이라고 답했다.
//  · 가중치 몫 0: GGUF 파일 크기가 블록 스케일·비양자 텐서를 이미 담고 있다.
//  · 계산 버퍼 (어휘 + 폭 × 2) × ubatch 512 × 4 B + 64 MiB: 배치 전체의 출력 점수(F32)와 그 입력 두 장이 버퍼의 최고점이다(llama-context.cpp
//      n_outputs_pp = min(n_tokens, n_outputs_max), 기본값 = 배치 전체). 공개 로그와 소수점까지 맞는다 — Llama 3.1 8B 258.5 MiB = (128,256 + 4,096) × 2 KiB,
//      Qwen3.6-27B 505.0 = (248,320 + 5,120 × 2) × 2 KiB. 64 MiB는 구조별 나머지(최대 18 MiB, #23546)를 덮는 여유다. 로그 15건 = test/gpu-runtime-measured.test.mjs.
//      어휘나 폭을 모르는 구조는 로그의 최댓값 804.02 MiB(https://github.com/ggml-org/llama.cpp/issues/23094)를 올린 0.8 GiB로 센다.
//  · 어텐션 마스크: 문맥 × ubatch 512 × F16 2 B = 토큰당 1 KiB(flash attention 켬). 실측 기울기: Qwen3.6-27B 65 KiB/토큰 = KV 64 + 1.
//      2026-05-29 이전 빌드는 마스크를 F32로 들고 F16 사본을 더 만든다(토큰당 3 KiB, https://github.com/ggml-org/llama.cpp/pull/23764). 없어진 F32 한 장은
//      256K 문맥에서 0.5 GiB지만 버퍼 전체가 그만큼 커지는 것은 아니다 — 256K 로그(#19345)의 버퍼 전체는 804.06 MiB로 우리 값 624.75보다 0.18 GiB 컸다.
//  · KV 덧붙는 몫 = 실제 칸·형식의 차이만: 문맥은 256칸 단위로 올려 잡고(n_ctx = GGML_PAD(n_ctx, 256)), 슬라이딩 층은 창이 아니라 PAD(창 + ubatch, 256)칸을
//      잡으며(Gemma 4 31B 1,536칸 = 1,200 MiB — 아래 증거 묶음의 메모리 부족 로그와 같은 값), 8비트·4비트 캐시는 Q8_0(32원소 34 B)·Q4_0(18 B) 블록이다.
//      https://github.com/ggml-org/llama.cpp/blob/46974534e211561782ef15fe145db495d09871de/src/llama-kv-cache-iswa.cpp (size_swa)
//      https://github.com/ggml-org/llama.cpp/blob/46974534e211561782ef15fe145db495d09871de/src/llama-graph.cpp (kq_mask)
//      https://github.com/ggml-org/llama.cpp/blob/46974534e211561782ef15fe145db495d09871de/src/llama-context.cpp (n_outputs_pp)
//      https://github.com/ggml-org/llama.cpp/blob/46974534e211561782ef15fe145db495d09871de/ggml/src/ggml-common.h (block_q8_0 · block_q4_0)
//      https://github.com/ggml-org/llama.cpp/blob/46974534e211561782ef15fe145db495d09871de/common/common.h (n_ubatch 512 · n_parallel 1 · flash_attn auto)
//  · 실측: RTX 4090 12건(원본 로그로 재계산, fixtures/measured.json) + 공개 실행 271건(test/fixtures/local-llm-advisor-runs-2026-12-30.json).
// 대화 슬롯 하나 기준이다 — 여러 슬롯이면 슬라이딩 창과 순환 상태가 슬롯마다 하나씩 는다(전제 llamacpp-one-chat-slot).
// 비전 모델의 이미지 인코더(mmproj 파일)는 세지 않는다 — llama.cpp는 -hf로 받으면 카드에 함께 올린다(README "One graphics card"·CORRECTIONS.md에 공개).
const LLAMACPP_UBATCH = 512;
const LLAMACPP_PAD = 256;
const LLAMACPP_COMPUTE_MARGIN_GB = 64 / 1024;
const LLAMACPP_COMPUTE_UNKNOWN_GB = 0.8;
const LLAMACPP_MASK_BYTES = 2;
const LLAMACPP_KV_BLOCK = 32;
const LLAMACPP_KV_BLOCK_SCALE = { 8: 34 / 32, 4: 18 / 16 };
const padCells = (n) => Math.ceil(n / LLAMACPP_PAD) * LLAMACPP_PAD;
// 문맥이 배치보다 짧으면 배치도 그만큼 준다: n_ubatch = min(요청한 토큰 수, 512) — 칸은 그 뒤에 256 단위로 올린다(llama-context.cpp, 같은 커밋)
const ubatchOf = (ctx) => Math.min(LLAMACPP_UBATCH, Math.max(1, ctx));
function isSingleDiscreteCard(device) {
  return Boolean(device && device.type === 'gpu' && !device.unifiedMemory && (device.gpuCount || 1) === 1);
}
// 맥에서 GGUF 파일(llama.cpp·Ollama·LM Studio)을 여는가 — 파일 크기와 llama.cpp 버퍼로 센다. 맥의 4·8·16비트와 MLX 저장소는 아래 MLX 식을 탄다.
function isMacGguf(model, bits, device) {
  if (device?.type !== 'apple') return false;
  return model.builds ? model.builds.kind === 'gguf' : GPU_QUANTS.some((q) => q.bpw === bits); // MLX는 정확히 4·8·16, GGUF 단계는 4.8944·…·16.0005
}
const countsLlamaCpp = (model, bits, device) => isSingleDiscreteCard(device) || isMacGguf(model, bits, device);
// 실제로 만들어지는 캐시의 비트 — llama.cpp는 32원소 블록이 헤드 폭을 나누지 못하면 8·4비트 캐시로 시작하기를 거부하므로(llama-context.cpp
// "does not divide n_embd_head_k"), GGUF 경로(한 장·여러 장·GB10 한 대)에서 그런 모델은 16비트로 센다(전제 llamacpp-unquantizable-kv-cache).
// 맥의 mlx-lm(--kv-bits)은 일반 캐시(KVCache)만 양자화한다: 슬라이딩 창은 "RotatingKVCache Quantization NYI"로 멈추고, 압축 어텐션은 멈추거나(GLM-4.7-Flash)
// 아무 말 없이 16비트로 남는다(GLM-5.x·DeepSeek의 CacheList·LayerCache). 전제 mlx-unquantizable-kv-cache
//   https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/models/cache.py
//   https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/generate.py (maybe_quantize_kv_cache)
// 일반 캐시도 64개씩 묶어 줄이므로(kv_group_size 기본값) 헤드 폭이 64의 배수가 아니면 멈춘다: https://github.com/ml-explore/mlx/blob/v0.32.5/mlx/ops.cpp#L5428
const MLX_KV_GROUP = 64;
const mlxCacheStaysF16 = (model) => model.slidingWindow > 0 || Boolean(model.mlaKvLoraRank || model.compressedKv)
  || [model.kvHeadDim, model.globalHeadDim].some((w) => w > 0 && w % MLX_KV_GROUP !== 0);
function cacheStaysF16(model, kvBits, device, bits) {
  if (device?.type === 'apple' && !isMacGguf(model, bits, device)) return kvBits < 16 && mlxCacheStaysF16(model);
  if ((device?.type !== 'gpu' && !isMacGguf(model, bits, device)) || clusterUnitsOf(device) > 1 || !LLAMACPP_KV_BLOCK_SCALE[kvBits]) return false;
  const widths = model.mlaKvLoraRank ? [model.mlaKvLoraRank, model.mlaKvLoraRank + (model.mlaRopeDim || 0)] : [model.kvHeadDim, model.globalHeadDim];
  return widths.some((w) => w > 0 && w % LLAMACPP_KV_BLOCK !== 0);
}
const cacheBitsOf = (model, kvBits, device, bits) => (cacheStaysF16(model, kvBits, device, bits) ? 16 : kvBits);
function computeBufferGB(model, ctx) {
  const source = model.ggufFileSource?.config; // 카탈로그 행은 GGUF 파일이 나온 config에서 읽는다
  const vocab = model.vocabSize || source?.vocab_size || model.compressedKv?.vocabSize;
  const hidden = model.hiddenSize || source?.hidden_size;
  if (!(vocab > 0 && hidden > 0)) return LLAMACPP_COMPUTE_UNKNOWN_GB;
  return ((vocab + 2 * hidden) * ubatchOf(ctx) * 4) / 1024 ** 3 + LLAMACPP_COMPUTE_MARGIN_GB;
}
// 계산 버퍼 + 어텐션 마스크(256 단위로 올린 칸 × 배치)
// 행의 promptBuffer = 위 식보다 많이 잡는 구조(희소 어텐션의 색인 점수 · 같은 층을 여러 번 도는 모델 · 층별 임베딩)의 실측 직선:
//   max(minMiB, baseMiB + 칸 × bytesPerCell). 공식 llama.cpp b13845가 문맥 8K–1M에서 스스로 계산한 버퍼에 맞췄고 여유 64 MiB는 똑같이 얹는다.
//   목록의 나머지 모델은 위 식이 어느 문맥에서도 그 값보다 작지 않다(test/llamacpp-own-numbers.test.mjs, 200여 건).
function oneCardBufferGB(model, ctx) {
  const usual = computeBufferGB(model, ctx) + (padCells(ctx) * ubatchOf(ctx) * LLAMACPP_MASK_BYTES) / 1024 ** 3;
  const line = model.promptBuffer;
  if (!line) return usual;
  const measured = Math.max(line.minMiB || 0, line.baseMiB + (padCells(ctx) * line.bytesPerCell) / 1024 ** 2) / 1024;
  return Math.max(usual, measured + LLAMACPP_COMPUTE_MARGIN_GB);
}
// 맥의 llama.cpp(Metal)는 위치 점수를 어텐션 안에서 더하지 못해 표를 통째로 만든다(Inkling): 칸 × 배치 × 200 B. CUDA·HIP·Vulkan·SYCL은 고쳐졌고
// Metal은 https://github.com/ggml-org/llama.cpp/pull/32808 이 열려 있다(2026-12-31). 실측 = https://github.com/ollama/ollama/issues/19934 (M3 Ultra, 262,144 토큰)
function metalBiasTableGB(model, ctx, device) {
  return device?.type === 'apple' && model.metalBiasTableBytes ? (padCells(ctx) * model.metalBiasTableBytes * ubatchOf(ctx)) / LLAMACPP_UBATCH / 1024 ** 3 : 0;
}
// 슬라이딩 층이 잡는 칸 — model.chatSlots { count, shared } = 대화 슬롯을 여럿 여는 실행(붙여넣은 llama-server 명령). 슬롯은 창을 따로 두고, 칸을 나눠 쓰면(shared) 배치는 하나다.
//   https://github.com/ggml-org/llama.cpp/blob/v1.2.0/src/llama-kv-cache-iswa.cpp#L73
function slotWindowCells(model) {
  const { count = 1, shared = true } = model.chatSlots || {};
  const window = model.slidingWindow || 0;
  return shared ? padCells(window * count + LLAMACPP_UBATCH) : count * padCells(window + LLAMACPP_UBATCH);
}
// 그래픽카드 한 장에서 llama.cpp가 실제로 잡는 KV 바이트 — 문맥은 256칸 단위로, 슬라이딩 층은 창 + 배치를 256칸 단위로 올리고, 캐시 정밀도로
// 저장하는 원소에만 블록 스케일을 센다(DeepSeek의 FP32 상태·인덱서 작업 공간은 그대로). 판정과 최대 문맥 역산이 같은 함수를 쓴다.
function oneCardKvBytes(model, ctx, kvBits) {
  if (!model.kvHeads || !model.kvHeadDim || !model.layerCount) return 0;
  const bpe = (kvBits / 8) * (LLAMACPP_KV_BLOCK_SCALE[kvBits] || 1);
  return kvCacheBytes(model, padCells(ctx), slotWindowCells(model), bpe).totalBytes;
}
// ============================================================================
//  맥에서 MLX로 돌릴 때(2.26.0) — 가중치·캐시 밖에서 실제로 잡는 메모리
//  긴 프롬프트는 2,048토큰씩 읽는다(mlx-lm prefill_step_size). 헤드 폭이 아래 목록에 없으면 MLX는 한 묶음마다
//  "머리 수 × 2,048 × 지금까지의 문맥" 크기의 점수 표를 통째로 만든다 — Qwen3.8-27B 128K에서 12 GiB로, 캐시(8 GiB)보다 크다.
//    폭 192·256·512는 표를 만드는 쪽으로 간다: https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/backend/metal/scaled_dot_product_attention.cpp (use_fallback)
//    표의 형식은 16비트, 원인 마스크는 칸당 1바이트: https://github.com/ml-explore/mlx/blob/v0.33.0/mlx/fast.cpp
//    M5부터(macOS 26.2+, MLX 0.32.5+)는 256·512도 긴 묶음이면 표 없이 계산한다: 같은 파일의 is_nax_available() — 짧은 묶음의 표만 센다(mlxTableRows)
//    8·4비트 캐시는 칩·폭과 상관없이 표를 만든다: https://github.com/ml-explore/mlx-lm/blob/v0.32.2/mlx_lm/models/base.py (quantized_scaled_dot_product_attention)
//  나머지: 캐시가 256칸씩 늘 때 한 층을 새로 복사하고(mlx_lm/models/cache.py step = 256), 선형 어텐션 층은 묶음의 토큰마다 32비트 벡터 하나를 쥔다.
//  고정 2 GiB = MLX의 나머지 작업 메모리(실측 0.19–0.90 GiB) + 프로그램 자체 1.1 GiB 이상(파이썬·토크나이저·Metal).
//  정답지: 공개된 mlx-lm 최대 메모리 49건(칩 4종·모델 7종·512~192K) — 낮은 적 없고 최대 2.0 GiB 높다(test/mac-prompt-memory.test.mjs).
//  2.25.0까지는 비율(가중치 12%·캐시 15%)과 토큰당 31.5 KiB였다: 긴 문맥에서 최대 9 GiB 낮고, 8비트 가중치와 Gemma는 높았다.
// ============================================================================
const MLX_PREFILL_STEP = 2048;
const MLX_TABLE_FREE_WIDTHS = [64, 72, 80, 96, 128];
const MLX_GROUP_BITS = 0.5; // 값 64개 묶음마다 스케일·바이어스 16비트씩(mlx-lm 기본 group_size 64)
const chipGeneration = (chip) => Number(/^M(\d+)/.exec(chip ?? '')?.[1] ?? 0);
const mlxStep = (ctx, device) => Math.min(device.prefillStep || MLX_PREFILL_STEP, Math.max(1, ctx));
// 표를 만드는 가장 긴 묶음의 토큰 수(0 = 표 없음). M5부터는 폭 256이면 512토큰(헤드 8개 미만은 1,024), 폭 512면 1,024토큰이면서 헤드 × 32토큰 블록이
// 1,024개 이상일 때 표 없이 계산한다. 프롬프트의 마지막 묶음은 어느 길이든 될 수 있으므로 거기에 못 미치는 가장 긴 묶음을 센다.
function mlxTableRows(width, heads, kvBits, device, step) {
  if (kvBits >= 16 && MLX_TABLE_FREE_WIDTHS.includes(width)) return 0;
  if (kvBits < 16 || chipGeneration(device.chip) < 5) return step;
  const from = width === 256 ? (heads >= 8 ? 512 : 1024) : width === 512 ? Math.max(1024, 32 * (Math.ceil(1024 / heads) - 1) + 1) : Infinity;
  return Math.min(step, from - 1);
}
// 슬라이딩 층은 묶음을 읽는 동안 창 + 묶음 − 1칸을 든다(cache.py RotatingKVCache._update_concat)
function mlxKvBytes(model, ctx, kvBits, device) {
  const bpe = (kvBits / 8) * (LLAMACPP_KV_BLOCK_SCALE[kvBits] || 1); // 묶음 64의 +0.5비트 = llama.cpp 블록 스케일과 같은 비율
  return kvCacheBytes(model, padCells(ctx), (model.slidingWindow || 0) + mlxStep(ctx, device) - 1, bpe).totalBytes;
}
// 반환: tableGB = 긴 프롬프트의 점수 표(마스크 포함) · workGB = 한 층 복사 + 선형 층의 묶음 버퍼
export function mlxPromptMemory(model, ctx, kvBits, deviceOrRam) {
  const device = toDevice(deviceOrRam);
  const step = mlxStep(ctx, device);
  const cells = padCells(ctx);
  const heads = model.attnHeads || Math.round((model.hiddenSize || 0) / (model.kvHeadDim || 1)) || 32;
  const bpe = (kvBits / 8) * (LLAMACPP_KV_BLOCK_SCALE[kvBits] || 1);
  let table;
  let copy;
  if (model.mlaKvLoraRank) {
    // 압축 어텐션(GLM·DeepSeek-V3 계열): 위치 점수와 본 점수로 표가 둘이고, 압축된 K·V를 머리마다 편다(mlx_lm/models/deepseek_v3.py)
    table = step * cells * (heads * 2 * 2 + 1) + heads * cells * 2 * model.kvHeadDim * 2;
    copy = (model.mlaKvLoraRank + (model.mlaRopeDim || 0)) * bpe * cells;
  } else {
    const { globalLayers, localLayers } = model.slidingWindow > 0 ? slidingSplit(model) : { globalLayers: 1, localLayers: 0 };
    const globalWidth = model.globalHeadDim || model.kvHeadDim;
    const tableOf = (width, keys) => mlxTableRows(width, heads, kvBits, device, step) * keys * (heads * 2 + 1);
    table = Math.max(
      globalLayers > 0 ? tableOf(globalWidth, cells) : 0,
      localLayers > 0 ? tableOf(model.kvHeadDim, Math.min(cells, model.slidingWindow + step - 1)) : 0,
    );
    copy = globalLayers > 0 ? (2 * (model.globalKvHeads || model.kvHeads) * globalWidth + (model.indexerKeyDim || 0)) * bpe * cells : 0;
  }
  const chunk = (model.linearAttn?.layers || 0) * (model.hiddenSize || 0) * 4 * step;
  return { tableGB: table / 1024 ** 3, workGB: (copy + chunk) / 1024 ** 3 };
}
// 이 장비에서 가중치 밖에 드는 캐시 + 버퍼(GiB). 문맥이 길어질수록 줄지 않는다 — 판정과 최대 문맥 역산이 같은 함수를 쓴다.
// tableGB = 버퍼 가운데 MLX의 점수 표. null = 비율로 세는 장비(여러 장·GB10)와 모델(맥의 DeepSeek-V4 계열: 압축 캐시를 읽는 MLX 코드를 아직 재지 않았다).
function countedPromptGB(model, ctx, kvBits, bits, device) {
  if (countsLlamaCpp(model, bits, device)) return { kvGB: oneCardKvBytes(model, ctx, kvBits) / 1024 ** 3, bufferGB: oneCardBufferGB(model, ctx) + metalBiasTableGB(model, ctx, device), tableGB: 0 };
  if (device?.type !== 'apple' || model.compressedKv) return null;
  const { tableGB, workGB } = mlxPromptMemory(model, ctx, kvBits, device);
  return { kvGB: mlxKvBytes(model, ctx, kvBits, device) / 1024 ** 3, bufferGB: tableGB + workGB, tableGB };
}
// 한 장이 아닌 장비의 비율 몫 — 판정(calcRuntimeOverhead)과 최대 문맥 역산(calcMaxContext)이 같은 값을 쓴다.
function weightOverheadRatio(device, model, bits) {
  if (countsLlamaCpp(model, bits, device)) return 0; // GGUF 파일 크기가 블록 스케일·비양자 텐서를 이미 담고 있다
  if (device?.type === 'apple') {
    // 저장소 파일의 실제 크기와 quantAdjust(저장소 전체 크기로 맞춘 값)에는 스케일·바이어스가 이미 들어 있다. 16비트는 양자화가 없다.
    return buildOf(model, bits) || quantAdjustOf(model, bits, device) !== 1 || bits >= 16 ? 0 : MLX_GROUP_BITS / bits;
  }
  return device?.unifiedMemory && clusterUnitsOf(device) === 1 ? 0 : WEIGHT_OVERHEAD_RATIO;
}
export function calcRuntimeOverhead(model, ctx, bitsOrQuant, device) {
  ctx = Math.max(0, Math.floor(Number(ctx)) || 0); // 음수/NaN 가드 (활성화 버퍼 ctx 비례)
  const quant = toQuant(bitsOrQuant); // weight↔KV 분리(GGUF: KV padding이 weight bpw 오염 금지)
  const kvBits = cacheBitsOf(model, quant.kvBits, device, quant.weightBpw);
  const km = clusterKvModel(model, device); // 클러스터: 복제된 KV까지
  const kv = calcKVCache(km, ctx, kvBits);
  const counted = countedPromptGB(km, ctx, kvBits, quant.weightBpw, device);
  const paramMem = calcParamMemory(model, quant.weightBpw, device).totalGB; // PLE: GPU면 상주분만(오버헤드도 상주 가중치 비례)
  const paramOverhead = paramMem * weightOverheadRatio(device, model, quant.weightBpw);
  const kvOverhead = counted ? counted.kvGB - kv.totalGB : kv.totalGB * KV_OVERHEAD_RATIO;
  const activationOverhead = counted ? counted.bufferGB : ctx * ACTIVATION_GB_PER_TOKEN * clusterUnitsOf(device); // 활성화 버퍼는 대마다 생긴다
  // GPU는 고정 reserve가 device.envReserveGB로 분리됨 → 런타임 fixed=0 (simulate의 rtDyn과 일치, 이중차감 금지)
  const fixedOverhead = device && device.type === 'gpu' ? 0 : 2.0;
  return {
    paramOverheadGB: paramOverhead,
    kvOverheadGB: kvOverhead,
    activationOverheadGB: activationOverhead,
    promptTableGB: counted?.tableGB ?? 0, // activationOverheadGB 가운데 MLX가 긴 프롬프트를 읽을 때만 잡는 점수 표
    fixedOverheadGB: fixedOverhead,
    totalGB: paramOverhead + kvOverhead + activationOverhead + fixedOverhead,
  };
}

// 판정이 '넉넉'인 가장 긴 문맥. tight: true면 여유를 남기지 않고 들어가기만 하는 가장 긴 문맥(판정이 '안 맞음'이 되기 직전).
export function calcMaxContext(model, deviceOrRam, bitsOrQuant, { tight = false } = {}) {
  if (!model.kvHeads || !model.kvHeadDim || !model.layerCount || !model.totalParams) return 0;
  const device = toDevice(deviceOrRam);        // number(ram)→appleDevice / device 객체→그대로
  if (!clusterTensorParallelOk(model, device)) return 0; // 대수로 나눌 수 없는 모델 — 클러스터 수치를 내지 않는다
  const quant = toQuant(bitsOrQuant);
  const { weightBpw } = quant;
  const kvBits = cacheBitsOf(model, quant.kvBits, device, weightBpw);
  const km = clusterKvModel(model, device); // GB10 클러스터: TP 복제된 KV 헤드·MLA 잠재 차원(그 밖 원래 모델)
  const paramGB = (weightBytes(model, weightBpw, device) * quantAdjustOf(model, weightBpw, device)) / 1024 ** 3; // PLE: GPU면 상주분만 · Engram FP8 하한 · 출시 FP4 상한
  // 문맥과 무관한 몫을 먼저 뺀다: 여유 비율 · 가중치와 그 오버헤드 · 고정 상태 · reserve
  const room = device.memoryGB - (tight ? 0 : headroomGB(device, publicFilesOf(model, weightBpw, device)?.largest?.moreGB)) - paramGB * (1 + weightOverheadRatio(device, model, weightBpw)) - calcLinearState(model).totalGB - device.reserveGB;
  const promptGB = (ctx) => {
    const counted = countedPromptGB(km, ctx, kvBits, weightBpw, device);
    return counted ? counted.kvGB + counted.bufferGB : calcKVCache(km, ctx, kvBits).totalGB * (1 + KV_OVERHEAD_RATIO) + ctx * ACTIVATION_GB_PER_TOKEN * clusterUnitsOf(device);
  };
  // 문맥이 길어질수록 줄지 않는 합이라 들어가는 가장 긴 문맥을 이분 탐색한다 — 판정과 같은 함수. NaN(정밀도 값이 잘못됨)이면 0
  let low = 0;
  let high = model.maxContext;
  if (!Number.isFinite(high)) for (high = 1; high < 2 ** 40 && promptGB(high) <= room; high *= 2); // 한도를 적지 않은 모델 — 넘칠 때까지 두 배씩
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    if (promptGB(mid) <= room) low = mid; else high = mid - 1;
  }
  return low;
}

// ============================================================================
//  고수준 시뮬레이션 — UI가 쓰는 단일 진입점
// ============================================================================

export const HEADROOM_RATIO = 0.2; // RAM의 20%는 앱/스파이크용 여유로 남겨두는 게 안전

// verdict: 'yes'(넉넉) | 'tight'(빠듯) | 'no'(초과)
export function simulate(model, deviceOrRam, ctx, bitsOrQuant) {
  const device = toDevice(deviceOrRam);              // number(ram)→appleDevice / device 객체→그대로
  ctx = Math.min(Math.max(1, Math.floor(Number(ctx)) || 1), model.maxContext || Infinity); // 음수/NaN ctx 가드 — 음수 KV가 판정을 fits로 뒤집는 것 방지 (2026-07-11 감사)
  const requested = toQuant(bitsOrQuant); // weight(파라미터) ↔ KV 비트 분리
  const { weightBpw } = requested;
  const kvBits = cacheBitsOf(model, requested.kvBits, device, weightBpw); // 실제로 만들어지는 캐시의 정밀도 — 센 값과 돌려주는 값이 같다
  const param = calcParamMemory(model, weightBpw, device).totalGB; // PLE 모델은 GPU에서 상주분만 (residentParamsB)
  const kv = calcKVCache(clusterKvModel(model, device), ctx, kvBits).totalGB; // GB10 클러스터: TP 복제분 포함(그 밖 원래 값)
  // pinned llama.cpp/GGUF 경로가 입력층 텐서(per_layer_token_embd)를 accelerator가 아닌 CPU/host 버퍼에 배치하므로
  // GPU에 상주하지 않는 PLE 근사 크기. host 메모리는 예산에 넣지 않으며, PLE를 accelerator에 적재하는 런타임에서는
  // 이 추정과 GPU weight 차감이 모두 무효다.
  const pleOffloadGB = pleHostBytes(model, weightBpw, device) / 1024 ** 3;

  // 단일 reserve 방정식(Codex council): used = param + kv + rtDyn + reserve. reserve는 1회만.
  // 오버헤드 공식의 단일 진실원 = calcRuntimeOverhead (KvDeepDive와 같은 소스 — 인라인 중복 금지, 드리프트 방지)
  const ov = calcRuntimeOverhead(model, ctx, { weightBpw, kvBits }, device);
  const rtDyn = ov.paramOverheadGB + ov.kvOverheadGB + ov.activationOverheadGB; // 동적 런타임(고정 reserve 미포함)
  const reserve = device.reserveGB;                       // OS/CUDA/디스플레이 통합 reserve
  const linearState = calcLinearState(model).totalGB;     // 하이브리드 선형 어텐션 고정 상태(ctx 무관, 없으면 0)
  const used = param + kv + linearState + rtDyn + reserve;
  const free = device.memoryGB - used;
  const files = publicFilesOf(model, weightBpw, device);
  const headroom = headroomGB(device, files?.largest?.moreGB);

  let verdict;
  // 최종 방어선: NaN·Infinity는 `free < 0`도 `free < headroom`도 false라 그대로 'yes'로 떨어진다.
  // 상류 게이트가 다 뚫려도 "모르는데 된다"고 답하지는 않게 한다.
  if (!Number.isFinite(used) || !Number.isFinite(free)) verdict = 'no';
  else if (!clusterTensorParallelOk(model, device)) verdict = 'no'; // TP로 나눌 수 없으면 이 클러스터에서는 돌지 않는다(전제로 이유 고지)
  else if (free < 0) verdict = 'no';
  else if (free < headroom) verdict = 'tight';
  else verdict = 'yes';

  const os = device._os ?? 0; // Apple 표시 호환
  const rt = rtDyn + ov.fixedOverheadGB; // 기존 rt = 동적 + 고정(Apple 2.0 / GPU 0 — calcRuntimeOverhead가 결정)
  const assumptions = structuralAssumptions(model, device, requested.kvBits, weightBpw, ctx);
  assumptions.push(...macLimitNotes(device, verdict, used - reserve));
  const withFile = ({ repo, sizeGB, moreGB }) => ({ repo, sizeGB, usedGB: used + moreGB, fits: free >= moreGB });

  return {
    model,
    device,
    ram: device.memoryGB, // 하위호환 별칭
    memoryGB: device.memoryGB,
    ctx,
    weightBpw,
    kvBits,
    quant: { weightBpw, kvBits }, // 컴포넌트가 재시뮬레이트 시 그대로 전달(Apple/GPU 공통)
    bits: weightBpw, // 하위호환
    os,
    param,
    kv,
    linearState, // 선형 어텐션 순환 상태(GB) — ctx 무관 고정. 표준 어텐션 모델은 0
    rt,
    rtDyn,
    promptTableGB: ov.promptTableGB, // rtDyn 가운데 MLX의 점수 표(맥, 긴 프롬프트) — 그 밖은 0
    reserve,
    system: os + rt, // 비전공자용 묶음
    inputTableGB: inputTableBytes(model, weightBpw, device) / 1024 ** 3, // 시스템 메모리에 있는 입력 단어표 — param에 들어 있지 않다
    pleOffloadGB, // >0이면 pinned llama.cpp/GGUF 입력층 host 배치 경로에서 GPU에 상주하지 않는 PLE 근사분 — UI 각주용(판정 미포함)
    used,
    free,
    headroom,
    verdict,
    pct: used / device.memoryGB,
    maxContext: calcMaxContext(model, device, { weightBpw, kvBits }),
    maxContextTight: calcMaxContext(model, device, { weightBpw, kvBits }, { tight: true }),
    // 이름만으로 답할 때 센 파일(가장 많이 받는 것)과, 이름이 같은 더 큰 파일(3% 넘게) · 더 작은 파일(1% 넘게) { repo, sizeGB, usedGB, fits }
    ...(files ? { publicFiles: { ...files, ...(files.largest ? { largest: withFile(files.largest) } : {}), ...(files.smallest ? { smallest: withFile(files.smallest) } : {}) } } : {}),
    ...(assumptions.length ? { structuralAssumptions: assumptions } : {}),
  };
}

// ============================================================================
//  카드 + 컴퓨터 메모리(RAM) — 전문가(MoE) 층의 일부를 RAM에 두고 돌리는 실행
//  llama.cpp --n-cpu-moe N: 앞에서부터 N개 층의 전문가 텐서(ffn_up/down/gate_exps)만 RAM에 두고 나머지는 카드에 둔다. 카드가 모자라면
//  기본값(--fit on)이 이 배치를 스스로 고르지만 RAM이 충분한지는 보지 않는다 — 그래서 여기서 함께 센다.
//    https://github.com/ggml-org/llama.cpp/blob/2924a0e26b10f75e3f970443d5fca204cea4cae1/common/arg.cpp (--n-cpu-moe)
//    https://github.com/ggml-org/llama.cpp/blob/2924a0e26b10f75e3f970443d5fca204cea4cae1/common/fit.cpp (--fit)
//  속도는 답하지 않는다: 카드에 다 올린 것보다 느리다는 사실만 말한다.
//  정답지: 공개 GGUF 207개의 층별 실제 크기 · llama.cpp가 계산한 배치 72건 · 실제로 돈 공개 실행 51건(test/system-ram.test.mjs).
// ============================================================================
// 행의 experts: count 전문가 수 · used 토큰마다 쓰는 수 · width 전문가의 중간 폭 · first 전문가가 처음 나오는 층(기본 0) · at 띄엄띄엄 있을 때의 층 번호
//   · parts 텐서 수(기본 3 = 게이트·업·다운, Nemotron은 게이트가 없어 2). 값은 공식 config.json이고 공개 GGUF 머리글과 같다.
//   · others 전문가 층을 모두 RAM에 둘 때 카드에 남는 파라미터 수 = 본체 − 전문가 − 입력층 표 − 토큰 임베딩(출력층이 따로 있으면 RAM에 있다). GGUF 머리글의 텐서 합.
//   · draftOnCard 초안용(MTP) 층도 카드에 올라간다(llama.cpp는 다른 모델의 초안용 층을 켜지 않으면 올리지 않는다).
// ggufRamSplit(선택) = 단계별로 센 파일(counted)과 가장 큰 공개 파일(largest)의 크기 — 공개 파일의 머리글에서 읽은 그대로다:
//   [전문가 층을 모두 옮겨도 카드에 남는 바이트, 가장 큰 전문가 텐서, 토큰 임베딩(늘 RAM에 있다), [한 층의 전문가 바이트, 이어지는 층 수, …]]
//   층마다 크기가 다르다: poolside의 Laguna S 2.1은 마지막 8개 층만 16비트라서(4.8 GB, 나머지는 1.4 GB) 평균으로 나누면 카드 몫이 크게 모자란다.
//   층 목록이 비어 있으면 층은 모두 같은 크기로 본다 — DeepSeek-V4-Pro는 출시 4비트를 더 큰 정밀도로 다시 만든 파일만 있어 전문가는 출시 크기로 센다.
//   복사: 프롬프트를 읽을 때 RAM의 전문가 텐서를 하나씩 카드로 올려 쓰고 지우지만, 크기가 다른 텐서가 섞인 파일은 앞의 자리를 다시 쓰지 못해 둘까지 함께
//   떠 있다 → (옮긴 층 가운데 가장 큰 것 + 그 안의 가장 큰 텐서) ÷ 2(텐서가 둘뿐이면 한 층). llama.cpp가 계산한 배치 88건이 모두 이 안에 있다.
// 없는 단계와 머리글을 읽지 않은 파일은 상한으로 센다: 남는 몫은 NON_EXPERT_BITS, 복사는 한 층 통째, 층은 고르지 않다고 보고 전체의 1/16을 더 얹는다.
export function expertLayers(model) {
  const x = model.experts;
  if (!x || !(model.hiddenSize > 0)) return null;
  const first = x.first || 0;
  const layers = x.at || Array.from({ length: model.layerCount / (model.layerLoops || 1) - first }, (_, i) => first + i);
  return { layers, paramsPerLayer: x.count * (x.parts || 3) * model.hiddenSize * x.width, used: x.used };
}
// RAM에 남겨 둘 몫 — 운영체제·다른 프로그램·카드로 보낼 때 쓰는 자리. 공개된 규칙(RAM = 남은 전문가 + 10 GB)을 그대로 쓴다:
//   https://github.com/Niko1221/Strata/blob/main/terminal/setup.py#L8529-L8548 (2026-12-30)
export const SYSTEM_RAM_RESERVE_GB = 10;
// 전문가가 아닌 텐서는 어느 공개 파일에서도 평균 9.5비트를 넘지 않는다(최대 9.39 = ggml-org의 Qwen4-35B-A3B Q8_0) — 나머지가 전문가의 몫이다.
const NON_EXPERT_BITS = 9.5;
// 16비트 파일은 일부 텐서를 32비트로 두기도 한다(최대 17.08 = Serveurperso의 Hy4.1-flash). NVFP4 · MXFP4 파일과 이름에 단계가 없는 파일도 나머지를 16비트로 두곤 한다.
const NON_EXPERT_BITS_16 = 17.1;
// 이보다 큰 입력층 표는 RAM에 올리지 않고 파일에서 필요한 줄만 읽는다(--lazy-mode auto):
//   https://github.com/ggml-org/llama.cpp/blob/4a1463166047b40dcb533ef91d66d15a485e9f75/src/llama-model-loader.cpp#L1213
export const LLAMACPP_LAZY_TABLE_GB = 4;
// 층별 크기를 모르는 파일: 카드는 전체의 1/16을 덜 옮긴 것으로, RAM은 1/16을 더 옮긴 것으로 센다. 머리글을 읽은 207개 파일에서 평균보다 가장 많이 어긋난 것이
// 카드 1.38층/24층(unsloth의 Inkling 2 Mini), RAM 3.44층/60층(bartowski의 Nex-N2.5-Pro)이다. 여기서 벗어나는 둘(poolside와 Ollama의 Laguna S 2.1 Q4_K_M,
// Ollama의 Inkling 2 Mini — 끝의 몇 층만 두 배쯤 크다)은 이름으로 물어도, 붙여넣어도, Ollama로 물어도 층별 크기를 안다.
const UNEVEN_SHARE = 1 / 16;

// 그 단계를 파일 하나로만 센 같은 모델 — file은 ggufFiles의 값, split은 ggufRamSplit의 값
const countedAs = (model, tier, file, split) => ({
  ...model,
  ggufFiles: { ...model.ggufFiles, [tier]: { counted: file } },
  ggufRamSplit: { [tier]: { counted: split } },
});
// 단계는 weightBpw가 정확히 같을 때만 안다. 붙여넣은 저장소의 파일은 다른 파일이라, 머리글을 읽었을 때(files[단계].ramSplit)만 안다.
function ramSplitOf(model, bpw) {
  if (model.builds) return buildOf(model, bpw)?.ramSplit;
  return model.ggufRamSplit?.[GPU_QUANTS.find((q) => q.bpw === bpw)?.tier]?.counted;
}
// 전문가가 아닌 텐서의 상한 — K-quant 이름의 파일은 9.5비트, 그 밖은 17.1비트(ggml-org의 Qwen3.8-Flash-Next NVFP4: 16.24비트).
// 4비트로 출시된 모델의 파일은 이름이 Q4_K_M이어도 나머지를 16비트로 두곤 한다(Ollama의 gpt-oss).
function nonExpertBits(model, bpw) {
  const files = model.builds?.files;
  const tier = files && Object.keys(files).find((t) => files[t] === buildOf(model, bpw));
  return bpw > NON_EXPERT_BITS || (tier && (model.nativeFp4Params || !/^(?:UD-)?(?:I?Q|TQ)\d/i.test(tier))) ? NON_EXPERT_BITS_16 : NON_EXPERT_BITS;
}
// 전문가 층 k개를 RAM으로 옮겼을 때의 몫(GiB): card 카드에 남는 가중치 · ram RAM에 있는 가중치 · copy 프롬프트를 읽을 때 한 번에 카드로 올라오는 전문가(k ≥ 1)
function splitSizes(model, x, whole) {
  const GB = 1024 ** 3;
  const count = x.layers.length;
  const alongside = alongsideBytes(model) / GB; // 전문가를 옮겨도 카드에 있다
  const file = whole.param - alongside;
  const split = ramSplitOf(model, whole.weightBpw);
  if (split) {
    const [rest, largestTensor, embedding, runs] = split;
    const layers = runs.length
      ? runs.flatMap((bytes, i) => (i % 2 ? [] : Array(runs[i + 1]).fill(bytes)))
      : Array(count).fill(Math.max(0, file * GB - rest) / count);
    const moved = [0];
    for (const bytes of layers) moved.push(moved.at(-1) + bytes);
    const atOnce = model.experts.parts === 2 || !largestTensor ? 1 : (1 + largestTensor / Math.max(...layers)) / 2;
    return {
      card: (k) => (k === 0 ? whole.param : alongside + (rest + moved[count] - moved[k]) / GB),
      ram: (k) => (moved[k] + embedding) / GB,
      copy: (k) => (Math.max(...layers.slice(0, k)) * atOnce) / GB,
    };
  }
  const otherBits = nonExpertBits(model, whole.weightBpw);
  const otherParams = model.experts.others ?? Math.max(0, residentParamsB(model, whole.device) * 1e9 - count * x.paramsPerLayer);
  const inRam = (x.paramsPerLayer / (otherParams + count * x.paramsPerLayer)) * file; // 한 층이 RAM에서 차지하는 몫 — 파일 평균으로 센다
  const rest = Math.min(file, (otherParams * otherBits) / 8 / GB + (model.experts.draftOnCard ? inRam : 0));
  const average = (file - rest) / count; // 한 층을 옮길 때 카드에서 빠지는 몫
  const embedding = ((model.vocabSize || model.ggufFileSource?.config?.vocab_size || model.compressedKv?.vocabSize || 262144) * model.hiddenSize * otherBits) / 8 / GB;
  return {
    upperBound: true,
    card: (k) => alongside + (k === count ? rest : file - Math.max(0, k - UNEVEN_SHARE * count) * average),
    ram: (k) => (k && Math.min(count, k + UNEVEN_SHARE * count) * inRam) + embedding,
    copy: () => inRam,
  };
}
// 파일 하나를 카드와 RAM에 나눠 두는 배치 — 카드에 들어가는 가장 작은 층 수. whole = 같은 파일을 카드에 다 올린 답
function offloadPlan(model, x, whole, { systemRamGB, layers }) {
  const count = x.layers.length;
  const { memoryGB } = whole;
  const sizes = splitSizes(model, x, whole);
  // 프롬프트를 읽을 때 RAM에 있는 전문가를 카드로 복사해 계산한다(ggml-backend.cpp op offload) — 그 자리를 계산 버퍼와 견줘 큰 쪽
  const work = (3 * x.used * ubatchOf(whole.ctx) * model.hiddenSize * 4) / 1024 ** 3 + LLAMACPP_COMPUTE_MARGIN_GB;
  const at = (k) => {
    const cardWeightsGB = sizes.card(k);
    const buffer = k === 0 ? 0 : Math.max(0, sizes.copy(k) + work - computeBufferGB(model, whole.ctx));
    return { layers: k, cardWeightsGB, cardUsedGB: whole.used - whole.param + cardWeightsGB + buffer };
  };
  let plan = null;
  for (let k = layers ?? 1; k <= count && !plan; k++) {
    const p = at(k);
    if (layers !== null || p.cardUsedGB <= memoryGB) plan = p;
  }
  const fitsCard = plan !== null && plan.cardUsedGB <= memoryGB;
  plan ??= at(count);
  const tableOnDiskGB = whole.pleOffloadGB > LLAMACPP_LAZY_TABLE_GB ? whole.pleOffloadGB : 0;
  const ramWeightsGB = sizes.ram(plan.layers) + whole.pleOffloadGB - tableOnDiskGB; // 하나도 옮기지 않아도 토큰 임베딩은 RAM에 있다
  const ramNeededGB = ramWeightsGB + SYSTEM_RAM_RESERVE_GB;
  const reason = !fitsCard ? 'card' : systemRamGB !== null && ramNeededGB > systemRamGB ? 'ram' : null;
  return {
    ...plan,
    expertLayers: count,
    cpuMoe: plan.layers === 0 ? 0 : x.layers[plan.layers - 1] + 1, // --n-cpu-moe는 전문가 층이 아니라 층 번호로 센다
    memoryGB,
    ramWeightsGB,
    ramReserveGB: SYSTEM_RAM_RESERVE_GB,
    ramNeededGB,
    ...(tableOnDiskGB ? { tableOnDiskGB } : {}),
    systemRamGB,
    ...(sizes.upperBound ? { upperBound: true } : {}), // 이 단계의 층별 크기를 읽은 파일이 없다 — 카드 · RAM 몫이 실제보다 클 수 있다
    verdict: reason ? 'no' : systemRamGB === null ? null : 'yes',
    ...(reason ? { reason } : {}),
  };
}
// 반환 null = 이 길로 답하지 않는다(카드만으로 들어감 · 전문가 층을 모름 · 맥 · 여러 장 · 통합 메모리).
// systemRamGB를 모르면 verdict는 null이고 필요한 RAM(ramNeededGB)만 돌려준다. layers를 주면 그 수만큼 옮긴 배치를 센다.
// 이름으로 물으면 가장 많이 받는 파일의 배치이고, 같은 이름의 가장 큰 파일이 더 필요하면 그 파일의 배치를 largest로 함께 준다.
export function simulateOffload(model, deviceOrRam, ctx, bitsOrQuant, { systemRamGB = null, layers = null } = {}) {
  if (systemRamGB !== null && !(Number.isFinite(systemRamGB) && systemRamGB > 0)) throw new Error('system RAM must be a positive number of GB');
  const device = toDevice(deviceOrRam);
  const x = expertLayers(model);
  if (!x || !isSingleDiscreteCard(device) || (model.builds && model.builds.kind !== 'gguf')) return null; // safetensors는 llama.cpp가 열지 못한다
  const count = x.layers.length;
  if (layers !== null && !(Number.isInteger(layers) && layers >= 0 && layers <= count)) throw new Error(`layers must be a whole number from 0 to ${count}`);
  const whole = simulate(model, device, ctx, bitsOrQuant);
  if ((layers === null && whole.verdict !== 'no') || !Number.isFinite(whole.used)) return null;
  const plan = offloadPlan(model, x, whole, { systemRamGB, layers });
  const { tier, largest } = whole.publicFiles || {};
  if (!largest) return plan;
  const bigger = countedAs(model, tier, model.ggufFiles[tier].largest, model.ggufRamSplit?.[tier]?.largest); // 같은 이름의 가장 큰 공개 파일
  const { layers: moved, cpuMoe, cardUsedGB, ramNeededGB, verdict, reason } = offloadPlan(bigger, x, simulate(bigger, device, ctx, bitsOrQuant), { systemRamGB, layers });
  if (ramNeededGB <= plan.ramNeededGB && reason !== 'card') return plan;
  return { ...plan, largest: { repo: largest.repo, sizeGB: largest.sizeGB, layers: moved, cpuMoe, cardUsedGB, ramNeededGB, verdict, ...(reason ? { reason } : {}) } };
}

// 멀티모델 스택 fit — 여러 모델이 같은 디바이스에 "동시 상주"할 때 (speculative decoding draft+target,
// IDE 자동완성+챗 등). 모델별 weights+KV+동적오버헤드를 각각 계산해 합산, reserve는 디바이스당 1회.
// 근거: llama.cpp speculative.md "need enough VRAM to load both models simultaneously" — 합산이 정확한 수학.
// entries: [{ model, ctx, weightBpw, kvBits }...] · deviceOrRam: gpu device 객체 또는 Mac RAM(GB)
export function simulateStack(entries, deviceOrRam) {
  const device = toDevice(deviceOrRam);
  const parts = entries.map(({ model, ctx, ...entryQuant }) => {
    const c = Math.min(Math.max(1, Math.floor(Number(ctx)) || 1), model.maxContext || Infinity); // simulate와 같은 ctx 가드
    const requested = toQuant(entryQuant); // simulate와 같은 정밀도 가드
    const { weightBpw } = requested;
    const kb = cacheBitsOf(model, requested.kvBits, device, weightBpw);
    const param = calcParamMemory(model, weightBpw, device).totalGB;
    const kv = calcKVCache(clusterKvModel(model, device), c, kb).totalGB;
    const ov = calcRuntimeOverhead(model, c, { weightBpw, kvBits: kb }, device);
    const rtDyn = ov.paramOverheadGB + ov.kvOverheadGB + ov.activationOverheadGB;
    const linearState = calcLinearState(model).totalGB; // simulate와 같은 항목 — 하이브리드 선형 어텐션 고정 상태(없으면 0)
    const assumptions = structuralAssumptions(model, device, requested.kvBits, weightBpw, c);
    return {
      model, ctx: c, weightBpw, kvBits: kb, param, kv, linearState, rtDyn,
      subtotal: param + kv + linearState + rtDyn,
      largestFileMoreGB: Math.max(0, publicFilesOf(model, weightBpw, device)?.largest?.moreGB ?? 0), // 같은 이름의 가장 큰 공개 파일이면 더 드는 몫
      ...(assumptions.length ? { structuralAssumptions: assumptions } : {}),
    };
  });
  const reserve = device.reserveGB;
  const used = parts.reduce((s, p) => s + p.subtotal, 0) + reserve;
  const free = device.memoryGB - used;
  const headroom = headroomGB(device, parts.reduce((s, p) => s + p.largestFileMoreGB, 0));
  const tpOk = parts.every((p) => clusterTensorParallelOk(p.model, device));
  const verdict = !Number.isFinite(used) || !Number.isFinite(free) || !tpOk || free < 0 ? 'no' : free < headroom ? 'tight' : 'yes';
  // 중복 제거한 뒤 다시 복제한다 — Map은 part가 들고 있는 *바로 그* 객체를 담으므로,
  // 복제하지 않으면 스택 레벨 item을 만진 소비자가 part의 값까지 바꾼다(순수 결과 규율).
  const assumptions = [...new Map(
    parts.flatMap((part) => part.structuralAssumptions || []).map((item) => [item.id, item])
  ).values()].map((item) => ({ ...item }));
  assumptions.push(...macLimitNotes(device, verdict, used - reserve));
  return {
    parts, device, memoryGB: device.memoryGB, reserve, used, free, headroom, verdict,
    pct: used / device.memoryGB,
    param: parts.reduce((s, p) => s + p.param, 0),
    kv: parts.reduce((s, p) => s + p.kv, 0),
    linearState: parts.reduce((s, p) => s + p.linearState, 0),
    rt: parts.reduce((s, p) => s + p.rtDyn, 0),
    ...(assumptions.length ? { structuralAssumptions: assumptions } : {}),
  };
}

// 안 들어갈 때(또는 빠듯할 때) "이렇게 하면 들어가요" 한 가지 제안을 찾는다.
// 우선순위: 정밀도 낮추기 → 대화 길이 줄이기 → 더 큰 RAM.
// bits = 가중치 비트(캐시도 같은 비트로 본다) 또는 { weightBpw, kvBits } — 캐시 정밀도를 따로 고른 화면은 객체로 준다.
// ram = 맥 메모리(GB) 또는 appleDevice(ram, { chip }) — 칩을 준 화면은 그 칩으로 제안까지 계산한다.
const MLX_SMALL_STEP = 512;
// 같은 단계의 더 작은 공개 파일이면 들어가나 — 이름만으로 답할 때는 가장 많이 받는 파일로 센다
function smallerFileThatFits(now, t) {
  if (now.verdict !== 'no' || !now.publicFiles?.smallest?.fits) return null;
  const { tier, smallest: { repo, usedGB } } = now.publicFiles;
  const need = `${usedGB.toFixed(1)} GB`;
  return { kind: 'file', repo, tier, text: t(`${repo}의 ${tier} 파일이면 들어가요 (필요 ${need}).`, `The ${tier} file from ${repo} takes less memory and fits (${need} needed).`) };
}
export function suggestFix(model, ram, ctx, bits, L) {
  const t = L || ((ko) => ko);
  const split = typeof bits === 'object' && bits;
  const device = toDevice(ram);
  // 0) 긴 프롬프트를 작게 나눠 읽으면 들어가나? 품질은 그대로고 속도도 같았다(M5 Max 128K: 2048 → 431.5, 512 → 438.9 tok/s).
  //    https://github.com/ml-explore/mlx-lm/pull/1781
  const now = simulate(model, device, ctx, bits);
  if (now.promptTableGB > 0 && (device.prefillStep || MLX_PREFILL_STEP) > MLX_SMALL_STEP
    && simulate(model, { ...device, prefillStep: MLX_SMALL_STEP }, ctx, bits).verdict !== 'no') {
    return { kind: 'step', step: MLX_SMALL_STEP, text: t(`긴 프롬프트를 ${MLX_SMALL_STEP}토큰씩 나눠 읽으면 들어가요 (mlx-lm --prefill-step-size ${MLX_SMALL_STEP}, 품질은 그대로).`, `Read the prompt in smaller steps and it fits: mlx-lm --prefill-step-size ${MLX_SMALL_STEP} (same quality).`) };
  }
  // 1) 더 낮은 정밀도로 현재 길이가 들어가나? GGUF로 물었으면 같은 단계의 더 작은 파일부터, 저장소 링크면 그 저장소에 있는 더 작은 파일
  const smaller = model.builds ? smallerBuildThatFits(model, ram, ctx, split || { weightBpw: bits, kvBits: bits }, t) : smallerFileThatFits(now, t);
  if (smaller) return smaller;
  const lowerBits = model.builds ? [] : [8, 4].filter((b) => b < (split ? bits.weightBpw : bits));
  for (const b of lowerBits) {
    if (simulate(model, ram, ctx, split ? { ...bits, weightBpw: b } : b).verdict !== 'no') {
      return { kind: 'bits', bits: b, text: t(`${b}bit로 양자화하면 들어가요 (품질 소폭 손실).`, `Quantize to ${b}-bit and it fits (small quality cost).`) };
    }
  }
  // 2) 현재 정밀도에서 들어가는 최대 대화 길이
  const maxCtx = calcMaxContext(model, ram, bits);
  if (maxCtx >= 1024) {
    return { kind: 'ctx', ctx: maxCtx, text: t(`컨텍스트를 ${formatTokens(maxCtx, L)}까지 줄이면 들어가요.`, `Shorten context to ${formatTokens(maxCtx, L)} and it fits.`) };
  }
  // 3) 더 큰 RAM이 필요
  const allRam = [...new Set(Object.values(MACBOOK_RAM_GROUPS).flat())].sort((a, b) => a - b);
  const bigger = allRam.find((r) => r > device.memoryGB && simulate(model, appleDevice(r, device), ctx, bits).verdict !== 'no');
  if (bigger) return { kind: 'ram', ram: bigger, text: t(`${bigger}GB 이상 맥이면 들어가요.`, `${bigger === 18 ? 'An' : 'A'} ${bigger}GB+ Mac would fit.`) };
  return { kind: 'none', text: t('더 작은 모델이나 더 강한 양자화가 필요해요.', 'You need a smaller model or stronger quantization.') };
}

function smallerBuildThatFits(model, device, ctx, quant, t) {
  const { files } = model.builds;
  const now = buildOf(model, quant.weightBpw)?.bytes ?? Infinity;
  for (const tier of Object.keys(files).filter((x) => files[x].bytes < now).sort((a, b) => files[b].bytes - files[a].bytes)) {
    let build;
    try { build = hfBuildFor(model, tier, device); } catch { continue; } // 표의 크기를 읽지 않은 단계는 권하지 않는다
    if (simulate(model, device, ctx, { weightBpw: build.weightBpw, kvBits: quant.kvBits ?? 16 }).verdict !== 'no') {
      return { kind: 'gguf', tier, text: t(`같은 저장소의 ${tier} 파일이면 들어가요 (품질은 낮아져요).`, `The ${tier} file in the same repository fits (lower quality).`) };
    }
  }
  return null;
}

// GPU 탭용 suggestFix — Apple과 대칭인 "계산된" 제안 (하드코딩 문구 대체).
// 우선순위: 같은 단계의 더 작은 공개 파일 → 낮은 GGUF 티어(최소 변화부터) → KV 캐시 양자화 → 컨텍스트 축소 → 더 큰 VRAM 단일 카드.
export function suggestFixGpu(model, device, ctx, quant, L) {
  const t = L || ((ko) => ko);
  const kvBits = quant.kvBits ?? 16;
  // 0) 같은 단계의 더 작은 공개 파일
  // 1) 더 낮은 GGUF weight 티어 — bpw 내림차순(품질 손실 최소인 것부터). 저장소 링크면 그 저장소에 있는 더 작은 파일
  const smaller = model.builds ? smallerBuildThatFits(model, device, ctx, { ...quant, kvBits }, t) : smallerFileThatFits(simulate(model, device, ctx, { ...quant, kvBits }), t);
  if (smaller) return smaller;
  const lower = model.builds ? [] : GPU_QUANTS.filter((q) => q.bpw < quant.weightBpw).sort((a, b) => b.bpw - a.bpw);
  for (const q of lower) {
    if (simulate(model, device, ctx, { weightBpw: q.bpw, kvBits }).verdict !== 'no') {
      return { kind: 'gguf', tier: q.tier, text: t(`${q.label}로 양자화하면 들어가요 (품질 소폭 손실).`, `Quantize to ${q.label} and it fits (small quality cost).`) };
    }
  }
  // 2) KV 캐시 양자화 (F16 → Q8 → Q4, llama.cpp -ctk/-ctv)
  for (const kb of [8, 4].filter((b) => b < kvBits)) {
    if (simulate(model, device, ctx, { weightBpw: quant.weightBpw, kvBits: kb }).verdict !== 'no') {
      return { kind: 'kv', kvBits: kb, text: t(`KV 캐시를 Q${kb}로 낮추면 들어가요 (-ctk/-ctv).`, `Drop the KV cache to Q${kb} (-ctk/-ctv) and it fits.`) };
    }
  }
  // 3) 현재 양자화에서 들어가는 최대 컨텍스트
  const maxCtx = calcMaxContext(model, device, quant);
  if (maxCtx >= 1024) {
    return { kind: 'ctx', ctx: maxCtx, text: t(`컨텍스트를 ${formatTokens(maxCtx, L)}까지 줄이면 들어가요.`, `Shorten context to ${formatTokens(maxCtx, L)} and it fits.`) };
  }
  // 4) 더 큰 VRAM 단일 카드 (멀티GPU 프리셋 제외 — "카드를 늘려라"는 별개 결정)
  // 통합 메모리 완제품은 '카드 교체'가 아니고, 노트북용은 따로 살 수 없고, GTX·RTX 20·30은 단종됐다
  const bigger = GPUS.filter((g) => !g.count && !g.unifiedMemory && !['laptop', 'gtx', '20', '30'].includes(g.series) && g.vramGB > device.memoryGB)
    .sort((a, b) => a.vramGB - b.vramGB)
    .find((g) => simulate(model, gpuDevice(g, device.env), ctx, quant).verdict !== 'no');
  if (bigger) {
    // 이름에 이미 용량이 있으면(예: 'A100 80GB') 괄호 중복 방지
    const label = bigger.name.includes('GB') ? bigger.name : `${bigger.name} (${bigger.vramGB}GB)`;
    return { kind: 'gpu', gpu: bigger.name, text: t(`${label}급 카드면 들어가요.`, `${label} would fit.`) };
  }
  return { kind: 'none', text: t('더 작은 모델이나 더 강한 양자화가 필요해요.', 'You need a smaller model or stronger quantization.') };
}

// ===== 사람이 읽는 단위 변환 =====
// 한국어 1글자 ≈ 1.5토큰. 책 1쪽 ≈ 500자.
export function tokensToKoreanChars(tokens) {
  return Math.round(tokens / 1.5);
}
export function tokensToPages(tokens) {
  return tokensToKoreanChars(tokens) / 500;
}
export function formatTokens(t, L) {
  const unit = L ? L('토큰', 'tokens') : '토큰';
  if (t >= 1000000) return `${Math.round(t / 100000) / 10}M ${unit}`; // 1,048,576 → "1M" (1049K 방지)
  if (t >= 1000) return `${Math.round(t / 1000)}K ${unit}`;
  return `${t} ${unit}`;
}
export function humanContext(tokens, L) {
  const pages = tokensToPages(tokens);
  if (!L) {
    if (pages >= 1) return `책 약 ${Math.round(pages)}쪽 분량`;
    return `한국어 약 ${tokensToKoreanChars(tokens).toLocaleString()}자`;
  }
  if (pages >= 1) return L(`책 약 ${Math.round(pages)}쪽 분량`, `~${Math.round(pages)} pages`);
  const words = Math.round(tokens * 0.75);
  return L(`한국어 약 ${tokensToKoreanChars(tokens).toLocaleString()}자`, `~${words.toLocaleString()} words`);
}
export function fmtGB(gb) {
  if (gb == null) return '—';
  if (gb >= 100) return gb.toFixed(0);
  if (gb >= 10) return gb.toFixed(1);
  return gb.toFixed(1);
}

// ===== 성능(벤치) — Opus 4.7을 100으로 둔 상대 점수 =====
export const OPUS = MODELS.find((m) => m.name.includes('Opus 4.7'));
const OPUS_AVG = benchAvg(OPUS.benchmarks) || 1;

// 선택 모델이 Opus 4.7 대비 몇 %인지 (공개 벤치 평균 기준)
export function opusPct(model) {
  const a = benchAvg(model.benchmarks);
  if (a == null || OPUS_AVG <= 0) return null;
  return (a / OPUS_AVG) * 100;
}

// 컨텍스트 길이 → 용도 등급
export function classifyTier(tokens) {
  if (tokens < 50000) return { key: 'basic', label: '기본', desc: '대부분의 작업에 충분 (~30K)' };
  if (tokens < 130000)
    return { key: 'mid', label: '적정선', desc: '복잡도 높은 작업 (60~130K)' };
  return { key: 'heavy', label: '특수 목적', desc: '긴 문서·코드베이스 전체 (130K+)' };
}


// ============================================================================
//  생성 속도 추정 (Apple Silicon 디코드는 대체로 메모리 대역폭 바운드)
// ============================================================================

// 칩 메모리 대역폭 (GB/s) — Apple 마케팅/풀다이 기준(Track A∥B 이중검증 2026-07-09).
// ⚠ binned Max는 저GPU코어 변종이 더 낮음(M3 Max 300, M4 Max 410) — 여기선 풀다이 값 저장.
//   대역폭은 estimateSpeed(dormant)만 사용, fit엔 무관하므로 칩당 단일 대표값으로 충분.
const CHIP_BANDWIDTH = {
  'M1': 68, 'M1 Pro': 200, 'M1 Max': 400, 'M1 Ultra': 800,
  'M2': 100, 'M2 Pro': 200, 'M2 Max': 400, 'M2 Ultra': 800,
  'M3': 100, 'M3 Pro': 150, 'M3 Max': 400, 'M3 Ultra': 819,
  'M4': 120, 'M4 Pro': 273, 'M4 Max': 546,
  'M5': 153, 'M5 Pro': 307, 'M5 Max': 614, 'M5 Ultra': 1200, // M5 base 153GB/s (Apple 공식 — apple.com/mac-mini/specs M6 16GB 구성과 동일값) · M5 Ultra 1.2TB/s (Apple 뉴스룸/Mac Studio 기술사양 2026-08-27)
  'M6': 170, // ⚠️ 대표값(마케팅 "up to"). 실제는 용량 연동 — 아래 chipBandwidth의 ramGB 분기 참조
};
// ⚠️ M6는 "같은 칩인데 통합메모리 용량에 따라 대역폭이 다르다":
//    16GB = 153GB/s (M5와 동일) · 24GB·32GB = 170GB/s  — 출처 https://www.apple.com/mac-mini/specs/ (2026-08-27 직접 확인)
//    ⚠️ "베이스 M시리즈 사상 최초"라고는 쓰지 않는다 — M2~M5 공식 사양은 용량 무관 단일 대역폭이지만
//       M1 공식 사양은 8/16GB 대역폭 자체를 게재하지 않아 반증 불가(Sol 크로스리뷰 2026-08-27 지적, 수용).
//       검증 가능한 표현은 "확인된 M2~M5 범위에서는 선례 없음"까지다.
//    ramGB를 안 넘기면 풀스펙 값(170)을 반환한다 — chipBandwidth('M5 Max')가 기본 614(고사양)를 주는 기존 관례와 동일.
export function chipBandwidth(chip, gpuCores = 40, ramGB = null) {
  if (chip === 'M6') return (ramGB != null && ramGB <= 16) ? 153 : 170; // M6 용량별
  if (chip === 'M5 Max') return gpuCores === 32 ? 460 : 614; // M5 Max GPU 코어수별
  return CHIP_BANDWIDTH[chip] || 307;
}

// ⚠️ @deprecated — tok/s 예측은 unwinnable 판정으로 제품에서 삭제됨(2026-06-05 결정, README·사이트 미노출).
// 하위호환(기존 임포터 breaking 방지)용으로만 export 유지 — 신규 사용 금지. fit만이 검증 가능한 주장이다.
// 예상 토큰 생성 속도(tok/s): 디코드 1토큰마다 활성 파라미터를 메모리에서 읽음
// → tok/s ≈ 대역폭 ÷ (활성파라미터 × 바이트) × 실현효율
export function estimateSpeed(model, chipOrDevice, bitsOrWeightBpw, gpuCores = 40, ramGB = null) {
  if (model.isCloud || !model.totalParams) return null;
  // chip 문자열(Apple) → chipBandwidth / device 객체(GPU) → device.bandwidthGBs
  const bwGBs = (chipOrDevice && typeof chipOrDevice === 'object' && chipOrDevice.bandwidthGBs != null)
    ? chipOrDevice.bandwidthGBs
    : chipBandwidth(chipOrDevice, gpuCores, ramGB); // ramGB는 M6 용량별 대역폭에만 쓰임(미전달 시 기존 동작 그대로)
  const bw = bwGBs * 1e9; // bytes/s
  const activeB = (model.activeParams || model.totalParams) * 1e9; // 활성 파라미터 수
  const bytesPerToken = activeB * (bitsOrWeightBpw / 8); // 디코드: weight를 메모리에서 1회 read
  if (bytesPerToken <= 0) return null;
  return (bw / bytesPerToken) * 0.75; // 0.75 = KV·오버헤드 감안한 실현 효율(GPU 재앵커링 대상)
}

// ============================================================================
//  HuggingFace config.json → 모델 객체 (임의 모델 지원)
// ============================================================================

// 이름에서 파라미터 수 추정 (safetensors 크기를 못 구했을 때 최후 수단): "7B", "30b-a3b" 등
function paramsFromName(id) {
  const m = id.match(/(\d+(?:\.\d+)?)\s*[bB](?![a-zA-Z])/);
  return m ? parseFloat(m[1]) : null;
}

// 슬라이딩:글로벌 레이어 수를 최대공약수로 약분한 라벨 — 카탈로그 표기('5:1'·'4:1'·'3:1')와 같은 규약.
function slidingPatternLabel(slidingLayers, globalLayers) {
  const gcd = (a, b) => (b ? gcd(b, a % b) : a);
  const g = gcd(slidingLayers, globalLayers);
  return `${slidingLayers / g}:${globalLayers / g}`;
}

// 모델링이 끝난 아키텍처만 좁게 허용한다(allowlist). qwen3_5 계열 = Gated DeltaNet 하이브리드로,
// full/linear 레이어 분리와 고정 순환 상태를 엔진이 실제로 계산한다(calcLinearState + fullAttnLayers).
// 파생 finetune이 매우 많아(Qwen3.8-27B 계열) 이 계열만 열어두는 가치가 크다.
const HYBRID_LINEAR_TYPES = new Set(['qwen3_5', 'qwen3_5_text', 'qwen3_5_moe', 'qwen3_5_moe_text']);

// 메모리 거동을 실제로 모델링한 레이어 타입만 인정한다(허용목록). 모르는 타입이 하나라도 있으면 거부 —
// 예: lfm2의 'conv'는 어텐션이 아니라 고정 conv 캐시라 KV 공식이 성립하지 않는다.
const KNOWN_LAYER_TYPES = new Set(['full_attention', 'sliding_attention', 'linear_attention']);

// ── 미지 구조 필드 게이트 (issue #87) ────────────────────────────────────────
// 종래 게이트는 "알려진 나쁜 필드"를 하나씩 막는 블랙리스트였다. 그래서 처음 보는 architectures라도
// num_hidden_layers/num_key_value_heads/head_dim만 표준처럼 생겼으면 통과했다 — 필드 *이름*만 보고
// 아키텍처 *정체*는 안 본 것이다. 실증(2026-08-31 day0 28건 전수): TTS 모델(Breeze-TTS-2)이
// 3.5B LLM으로 통과했고, MHC+MLA+sliding 혼합(Motif-3)이 MLA 균일 경로로 통과했다.
// → 화이트리스트로 뒤집는다. 구조에 영향 줄 수 있는 이름의 키가 있는데 우리가 그 의미를 모르면 거부.
//
// 판정 원칙: "이 키가 KV 레이아웃 또는 파라미터 산출을 바꿀 수 있는가?"
// 파라미터는 safetensors total_size(실측)에서 나오므로, 가중치만 늘리는 키는 무해로 본다.
const STRUCTURAL_KEY_RE =
  /attn|attention|kv|head|sliding|window|state|conv|expert|latent|lora|compress|sparse|index|mhc|hybrid|linear|block|mamba|ssm|nope|layer/i;

// 엔진이 실제로 읽어서 계산에 쓰는 키 — 의미를 아는 것들이다.
// (cross_attention_layers·layers_block_type·index_topk 등 "보면 즉시 거부"하는 키는 위쪽 검사에서
//  이미 throw되므로 여기 넣지 않는다. 넣으면 검사 순서가 바뀔 때 조용히 통과할 수 있다.)
const ENGINE_READ_KEYS = new Set([
  'num_hidden_layers', 'num_attention_heads', 'num_key_value_heads', 'head_dim', 'global_head_dim',
  'sliding_window', 'use_sliding_window', 'layer_types',
  'num_local_experts', 'num_experts', 'n_routed_experts',
  'kv_lora_rank', 'qk_rope_head_dim',
  'vocab_size_per_layer_input', 'hidden_size_per_layer_input',
  'linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim',
  'linear_value_head_dim', 'linear_conv_kernel_dim',
]);

// 계열 무관 무해 — 계산 방식은 바꾸지만 메모리 레이아웃은 안 바꾼다.
const BENIGN_STRUCTURAL_KEYS = new Set([
  // RoPE 계열: 위치 인코딩이라 KV *텐서 크기*와 무관 (θ·스케일링·인터리브 모두)
  'rope_theta', 'rope_scaling', 'rope_parameters', 'rope_interleave', 'rope_factor',
  'partial_rotary_factor',
  // 정규화·드롭아웃·바이어스: 학습/수치 안정화용, 캐시 크기 불변
  'attention_dropout', 'attention_bias', 'qk_layernorm', 'layer_norm_epsilon',
  // Granite: 어텐션 스코어에 곱하는 스칼라. 텐서 치수 불변
  'attention_multiplier',
  // FFN/MoE 배치: 어텐션이 아니라 MLP 쪽 구조라 KV 불변. 가중치 증감은 total_size에 이미 반영됨
  'moe_intermediate_size', 'moe_layer_freq', 'shared_expert_intermediate_size',
  'n_shared_experts', 'num_shared_experts', 'norm_topk_prob', 'output_router_logits',
  'router_aux_loss_coef', 'first_k_dense_replace', 'interleave_moe_layer_step',
  'moe_router_enable_expert_bias', 'num_experts_per_tok', 'experts_top_k',
  'experts_per_token', 'decoder_sparse_step', 'mlp_only_layers',
  // MTP(Multi-Token Prediction) 헤드 레이어 — 디코더 본체 밖이라 KV 불변.
  // 가중치는 total_size에 포함돼 파라미터가 소폭 과대되지만 보수적(과대) 방향이라 허용.
  'num_nextn_predict_layers',
  // Qwen 계열 레거시 필드. 슬라이딩이 실제로 쓰이는지는 slidingActive가 따로 판정하므로
  // 이 값 자체는 캐시 크기에 영향이 없다.
  'max_window_layers',
]);

// 이름만 구조처럼 생긴 값 — 토큰 번호(image_token_index · eoa_token_index …)와 이미지 인코더의 어느 층 출력을 쓸지(vision_feature_layer).
// 정수(층은 정수 배열도)일 때만이다. 같은 이름에 다른 모양의 값이 오면 모르는 필드로 남긴다.
// 옛 transformers가 config마다 같이 적던 기본값(OFF_DEFAULTS)은 꺼진 값 그대로일 때만 지나간다.
const OFF_DEFAULTS = { output_hidden_states: false, output_attentions: false, add_cross_attention: false, cross_attention_hidden_size: null, pruned_heads: {} };
const isNumberTag = (k, v) => (/_token_(?:index|id)$/.test(k) && Number.isInteger(v))
  || (k === 'vision_feature_layer' && [v].flat().every(Number.isInteger))
  || (Object.hasOwn(OFF_DEFAULTS, k) && JSON.stringify(v) === JSON.stringify(OFF_DEFAULTS[k]));

// MLA(kv_lora_rank) 경로에서만 무해한 키 — 압축 latent가 캐시되므로 아래 치수들은 캐시 크기와 무관하다.
// MLA가 아닐 때는 같은 이름이라도 K/V 텐서 치수를 직접 바꿀 수 있어 허용하지 않는다.
// (예: v_head_dim은 비-MLA에서 V의 head_dim이 K와 다르다는 뜻이 되어 2×kvHeads×headDim 공식이 깨진다.)
const MLA_ONLY_KEYS = new Set([
  'q_lora_rank',      // 쿼리 압축 — 캐시되는 건 KV latent라 무관
  'qk_nope_head_dim', // 비-RoPE 성분. 캐시는 kv_lora_rank + qk_rope_head_dim
  'v_head_dim',       // MLA에선 V도 latent에서 복원 — 별도 캐시 없음
]);

// 계열 전용 — 해당 model_type을 실제로 모델링·테스트했을 때만 허용한다.
// 같은 키라도 미검증 계열에서 나오면 의미가 같다는 보장이 없으므로 거부한다(이게 #87의 요지).
const FAMILY_STRUCTURAL_KEYS = new Map([
  // qwen3_5 = Gated DeltaNet 하이브리드. full/linear 분리와 고정 순환 상태를 엔진이 계산하고
  // 벡터로 검증돼 있다(v-qwen38-*). 아래 키들은 그 계열에서 의미가 확인된 것들.
  ['qwen3_5', new Set([
    'attn_output_gate',        // 출력 게이팅 — 가중치만 늘고 KV 불변
    'full_attention_interval', // layer_types와 중복 정보. 엔진은 layer_types를 쓴다
    'mlp_only_layers',         // MoE 대신 dense MLP인 레이어 — FFN 구조, KV 불변
    'mtp_num_hidden_layers',   // Multi-Token Prediction 추가 레이어. 디코더 본체 밖(가중치만)
    'mamba_ssm_dtype',         // dtype 힌트. 실제 SSM 스케줄은 layers_block_type 게이트가 따로 본다
  ])],
  // spark2_5 = 표준 GQA + SWA(512) 3:1 인터리브(XHToken/Spark-X2.5). 두 키는 어텐션 *출력*에 곱하는 헤드별 게이트다:
  //   g_proj = nn.Linear(hidden_size, num_heads) → sigmoid|silu(gate) × attn_output → out_proj. K/V는 그 앞에서
  //   num_key_value_heads × head_dim 그대로 캐시된다 — 가중치(레이어당 hidden×heads)만 늘고 KV 레이아웃 불변.
  //   pinned 1차 출처(revision 5e10fcc0286756aebf7c41dc52c1e42d95c70281):
  //   https://huggingface.co/XHToken/Spark-X2.5-4B/blob/5e10fcc0286756aebf7c41dc52c1e42d95c70281/modeling_spark.py
  //   https://huggingface.co/XHToken/Spark-X2.5-4B/blob/5e10fcc0286756aebf7c41dc52c1e42d95c70281/config.json
  //   카탈로그 Spark-X2.5-4B + 벡터(spark-x25-4b-kv-1m-f16)로 검증. 정확히 'spark2_5'만 — 파생 model_type은 fail-closed.
  ['spark2_5', new Set([
    'gate_attn_act_mode',        // 게이트 활성함수(sigmoid|silu) — 활성화 경로만, 텐서 치수 무관
    'headwise_attn_output_gate', // g_proj 유무 — 가중치만 늘고 KV 불변
  ])],
  // deepseek_v4 = DeepSeek-V4-Flash/-Pro(+Base). 압축 KV 치수는 deepseekCompressedKv가 읽고 검증한다(calcKVCache 압축 분기).
  //   https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/config.json
  //   https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/b5968e9190ef611bbf34a7229255be88a0e937c1/config.json
  ['deepseek_v4', new Set([
    'compress_ratios', 'index_head_dim', // 압축 캐시·인덱서 K 치수 — deepseekCompressedKv가 읽는다
    'index_n_heads',       // 인덱서 쿼리 헤드 — 캐시 없음(K는 1개 공유), 텐서 병렬 분할 검사에만 쓴다
    'index_topk',          // 어텐션이 고르는 압축 항목 수 — 캐시 크기와 무관
    'compress_rope_theta', // 압축 캐시의 RoPE θ — 위치 인코딩, 텐서 치수 불변
    'num_hash_layers',     // 앞 N층 MoE의 해시 라우팅(tid2eid 가중치) — KV 불변
    'q_lora_rank', 'o_lora_rank', // 쿼리·출력 저랭크 사영 — 가중치만, 캐시는 head_dim 잠재 하나
    'expert_dtype',        // 전문가 가중치 저장 형식(fp4) — 파라미터는 safetensors 논리 수에서 온다
  ])],
  // deepseek_v41 = DeepSeek-V4.1-Flash(-1017) 텍스트 본체. 레이어 간 KV·인덱스 공유(CSA2)는 deepseekCompressedKv가 검증한다.
  //   https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/config.json
  ['deepseek_v41', new Set([
    'compress_ratios', 'index_head_dim', 'kv_source_layer_ids', 'index_source_layer_ids', // CSA2 캐시 배치 — 읽고 검증
    'index_n_heads', 'index_topk', 'compress_rope_theta', 'q_lora_rank', 'o_lora_rank', // deepseek_v4와 같은 뜻
    // 계층형 인덱서: 첫 Full 층이 매 forward에 만드는 후보 마스크 — 지속 캐시가 아니다(SharedAttentionRuntime.candidates)
    'candidate_source_layer_id', 'candidate_topk_blocks', 'candidate_block_size',
    // Engram n-gram 표: 가중치(safetensors에 포함). 토큰 기록 버퍼는 tokenStateBytes로 따로 센다
    'engram_layer_ids', 'engram_n_heads', 'engram_head_dim', 'engram_compressed_vocab_size',
    // DSpark 초안 블록: 가중치 + 창 캐시(windowLayers에 포함)뿐 — ratio 0만 허용
    'dspark_block_size', 'dspark_target_layer_ids', 'dspark_n_routed_experts', 'dspark_num_experts_per_tok',
  ])],
  // muse_spark = Meta Muse Spark Open 텍스트 본체 — 표준 GQA + 슬라이딩/전체 layer_types(엔진 슬라이딩 경로 그대로).
  //   https://github.com/huggingface/transformers/blob/487dcfa6ab1c294ce2695005108fdf19a63363eb/src/transformers/models/muse_spark/modeling_muse_spark.py
  //   MuseSparkTextAttention: K/V = num_key_value_heads × head_dim를 DynamicCache에 그대로 둔다(sliding 층은 창만).
  ['muse_spark', new Set([
    'layer_rope_theta', // 층별 RoPE θ(0 = NoPE) — 위치 인코딩만, K/V 텐서 치수 불변
    'mlp_layer_types',  // 층별 sparse(MoE)/dense MLP — FFN 구조라 KV 불변, 가중치는 safetensors 논리 수
  ])],
  // muse_glimmer = Muse Glimmer 텍스트 본체 — muse_spark와 같은 GQA + 슬라이딩/전체 layer_types.
  //   https://github.com/huggingface/transformers/blob/4c65d3e7283797846c02152f6fcec1d8bc86823c/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py
  ['muse_glimmer', new Set(['layer_rope_theta'])], // 층별 RoPE θ(0 = NoPE)
  // flint = GQA + 슬라이딩/전체 layer_types. no_rope_layer_indices는 RoPE를 건너뛸 층 번호 — K/V 치수 불변.
  //   https://github.com/huggingface/transformers/blob/4c65d3e7283797846c02152f6fcec1d8bc86823c/src/transformers/models/flint/modeling_flint.py
  ['flint', new Set(['no_rope_layer_indices'])],
  // minicpm5_moe = 전 층 GQA MoE. use_gated_attention은 어텐션 출력에 곱하는 게이트 — 가중치만 늘고 KV 불변.
  //   https://github.com/huggingface/transformers/blob/4c65d3e7283797846c02152f6fcec1d8bc86823c/src/transformers/models/minicpm5_moe/modeling_minicpm5_moe.py
  ['minicpm5_moe', new Set(['use_gated_attention'])],
  // gemma3 = GQA + 슬라이딩/전체. 층 배치를 숫자 하나(sliding_window_pattern)로 적는 config가 많다 — withGemma3Layers가 푼다.
  //   query_pre_attn_scalar는 점수에 곱하는 수, attn_logit_softcapping · use_bidirectional_attention은 꺼져 있을 때만 연다.
  ['gemma3', new Set(['query_pre_attn_scalar', 'sliding_window_pattern', '_sliding_window_pattern', 'attn_logit_softcapping', 'use_bidirectional_attention'])],
]);

// Gemma 3 옛 config: 여섯 층마다 전역 층 하나(기본 6). 두 구현이 같은 규칙으로 푼다 —
//   https://github.com/huggingface/transformers/blob/ecff27cf19b4fbbd7a75167eb40c8a35e12bfff6/src/transformers/models/gemma3/configuration_gemma3.py
//   https://github.com/ggml-org/llama.cpp/blob/43f93ee8f1614e5d9b8af3ffa3be8af5c21d8100/src/models/gemma3.cpp (load_swa_pattern(ml, 6))
function withGemma3Layers(c) {
  if (c.attn_logit_softcapping != null || c.use_bidirectional_attention) throw new Error('Gemma 3와 어텐션 방식이 다른 config라 계산하지 않아요');
  if (c.layer_types != null) return c;
  const every = c.sliding_window_pattern ?? c._sliding_window_pattern ?? 6;
  if (!Number.isInteger(every) || every < 1 || !Number.isInteger(c.num_hidden_layers) || c.num_hidden_layers < 1) {
    throw new Error('config의 sliding_window_pattern 값이 양의 정수가 아니에요 — 계산하지 않습니다');
  }
  return { ...c, layer_types: Array.from({ length: c.num_hidden_layers }, (_, i) => ((i + 1) % every ? 'sliding_attention' : 'full_attention')) };
}

// 구조 전체를 손계산으로 검증한 config — 표준 공식 밖의 상태·캐시가 있는 계열은 키 이름이 아니라 *값까지* 카탈로그 행의 pinned config와
// 같을 때만 연다. match가 하나라도 다르면 프로필은 없는 것이고 아래 기존 게이트(모르는 구조 키 · num_loops · Mamba/SSM)가 거부한다.
// extra = 값이 메모리에 영향을 주지 않아 이름만 아는 키. fields = 카탈로그 행과 같은 손계산 값(근거는 각 행 주석).
const VERIFIED_STRUCTURES = Object.freeze({
  // https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json
  qwen4_moe: {
    match: {
      num_hidden_layers: 40, hidden_size: 2048, num_attention_heads: 16, num_key_value_heads: 2, head_dim: 256,
      layer_types: Array.from({ length: 40 }, (_, i) => (i % 4 === 3 ? 'full_attention' : 'linear_attention')),
      linear_num_key_heads: 16, linear_num_value_heads: 32, linear_key_head_dim: 128, linear_value_head_dim: 128, linear_conv_kernel_dim: 4,
      indexer_head_dim: 128, indexer_kv_heads: 1, indexer_n_heads: 4, indexer_compress_ratio: 4, indexer_budget: 2048,
      ple_layer_ids: [2], ple_embed_dim: 2048, ple_conv_kernel_size: 4, heads_per_ngram: 8, ngram_size: 3, ngram_vocab_size_base: 10000000,
      make_ngram_vocab_size_divisible_by: 512, split_ngram_parts: 128, hc_count: 4, num_experts: 256, moe_intermediate_size: 512,
    },
    extra: ['full_attention_interval', 'mamba_ssm_dtype', 'mtp_num_hidden_layers'],
    fields: { indexerKeyDim: 256, recurrentStateBytes: 294912, pleParams: 20.480458752, pleKind: 'ngram' },
  },
  // https://huggingface.co/Nanbeige/Nanbeige4.3-3B/blob/1839e48bbb22c1991b1b7ff53122a26d981fc82d/config.json
  nanbeige: {
    match: { num_hidden_layers: 22, num_loops: 2, loop_loss_weights: [], hidden_size: 3072, num_attention_heads: 48, num_key_value_heads: 8, head_dim: 128, kv_channels: 128, sliding_window: null },
    extra: [],
    fields: { layerLoops: 2 },
  },
  // https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/382ac0c782af4bf77e1648df08cbfd219b99dcf1/config.json
  nemotron_h: {
    match: {
      num_hidden_layers: 52, hybrid_override_pattern: 'MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME', hidden_size: 2688,
      num_attention_heads: 32, num_key_value_heads: 2, head_dim: 128, sliding_window: null,
      mamba_num_heads: 64, mamba_head_dim: 64, ssm_state_size: 128, conv_kernel: 4, n_groups: 8, expand: 2,
    },
    extra: ['mamba_hidden_act', 'mamba_proj_bias', 'use_mamba_kernels', 'use_conv_bias', 'moe_shared_expert_intermediate_size', 'residual_in_fp32'],
    fields: { fullAttnLayers: 6, recurrentStateBytes: 49930240 },
  },
});
// 목록의 모델과 구조 값이 전부 같은 config(개조판 · 미러 · QAT 원본) → 그 행. 표준 공식이 모르는 키를 쓰는 Gemma 4 다섯 모델과 Qwen3.8-Flash-Next만 있다.
// 값 = 공식 text_config의 구조 키 전부(google/gemma-4-{E2B,E4B,12B,26B-A4B,31B}-it config.json, 2026-12-31 · Qwen/Qwen3.8-Flash-Next@812d96e1).
// layers = 층마다의 어텐션 종류. 하나라도 다르거나 여기 없는 구조 키가 있으면 인정하지 않는다.
const GEMMA4_COMMON = { head_dim: 256, global_head_dim: 512, vocab_size: 262144, vocab_size_per_layer_input: 262144, tie_word_embeddings: true, expert_intermediate_size: null };
const gemma4Shape = (row, fullEvery, type, layers, hidden, ffn, heads, kv, globalKv, shared, window, kEqV, experts, topK, ple) => ({
  row, type, layers: Array.from({ length: layers }, (_, i) => ((i + 1) % fullEvery === 0 ? 'full_attention' : 'sliding_attention')),
  shape: {
    ...GEMMA4_COMMON, num_hidden_layers: layers, hidden_size: hidden, intermediate_size: ffn, num_attention_heads: heads, num_key_value_heads: kv, num_global_key_value_heads: globalKv,
    num_kv_shared_layers: shared, sliding_window: window, attention_k_eq_v: kEqV, enable_moe_block: experts !== null, num_experts: experts, top_k_experts: topK, hidden_size_per_layer_input: ple,
  },
});
const ROW_SHAPES = [
  gemma4Shape('Gemma 4 e2b', 5, 'gemma4_text', 35, 1536, 6144, 8, 1, null, 20, 512, false, null, null, 256),
  gemma4Shape('Gemma 4 e4b', 6, 'gemma4_text', 42, 2560, 10240, 8, 2, null, 18, 512, false, null, null, 256),
  gemma4Shape('Gemma 4 12b', 6, 'gemma4_unified_text', 48, 3840, 15360, 16, 8, 1, 0, 1024, true, null, null, 0),
  gemma4Shape('Gemma 4 26b A4B', 6, 'gemma4_text', 30, 2816, 2112, 16, 8, 2, 0, 1024, true, 128, 8, 0),
  gemma4Shape('Gemma 4 31b', 6, 'gemma4_text', 60, 5376, 21504, 32, 16, 4, 0, 1024, true, null, null, 0),
  {
    row: 'Qwen3.8-Flash-Next', type: 'qwen4_exp_text', layers: Array.from({ length: 48 }, (_, i) => (i % 4 === 3 ? 'full_attention' : 'linear_attention')),
    shape: {
      num_hidden_layers: 48, hidden_size: 2560, num_attention_heads: 24, num_key_value_heads: 2, head_dim: 256, vocab_size: 248320, tie_word_embeddings: false, full_attention_interval: 4,
      linear_num_key_heads: 16, linear_num_value_heads: 48, linear_key_head_dim: 128, linear_value_head_dim: 128, linear_conv_kernel_dim: 4, mamba_ssm_dtype: 'float32',
      indexer_head_dim: 128, indexer_kv_heads: 1, indexer_n_heads: 4, indexer_compress_ratio: 4, indexer_budget: 2048,
      ple_layer_ids: [2], ple_embed_dim: 2560, ple_conv_kernel_size: 4, heads_per_ngram: 8, ngram_size: 3, ngram_vocab_size_base: 20000000,
      make_ngram_vocab_size_divisible_by: 128, split_ngram_parts: 128, hc_count: 4, hc_lowrank: 320,
      num_experts: 512, num_experts_per_tok: 10, moe_intermediate_size: 640, shared_expert_intermediate_size: 640, mtp_num_hidden_layers: 1,
    },
  },
];
const SHAPE_NEUTRAL_KEYS = new Set(['layer_types', 'use_bidirectional_attention']); // 둘 다 아래에서 값으로 본다
function rowOfShape(raw, c) {
  const type = c.model_type || raw.model_type;
  const hit = ROW_SHAPES.find((s) => s.type === type
    && Object.entries({ ...s.shape, layer_types: s.layers }).every(([k, v]) => (v === null ? c[k] == null : JSON.stringify(c[k]) === JSON.stringify(v))));
  if (!hit || (c.use_bidirectional_attention ?? 'vision') !== 'vision' || (c.num_loops ?? 1) !== 1) return null; // 'vision' = 그림 토큰끼리만 양방향. 글을 만드는 캐시는 그대로다
  const unknown = (scope) => Object.entries(scope).some(([k, v]) => STRUCTURAL_KEY_RE.test(k) && !(k in hit.shape) && !SHAPE_NEUTRAL_KEYS.has(k) && !BENIGN_STRUCTURAL_KEYS.has(k) && !isNumberTag(k, v));
  return unknown(c) || (raw !== c && unknown(raw)) ? null : MODELS.find((m) => m.name === hit.row);
}
// 저장소 ID → 목록의 행. sameStructure = 이름이 다른 출시본이지만 층 구조가 같은 저장소 — 답은 그 저장소의 이름으로 낸다.
export function catalogRowOf(id) {
  const wanted = String(id ?? '').toLowerCase();
  return LOCAL_MODELS.find((m) => [...(m.aliases || []), ...(m.sameStructure || [])].some((a) => a.toLowerCase() === wanted)) ?? null;
}
// 목록 행의 구조를 다른 저장소 이름으로
const rowAs = (row, id) => ({
  ...row, name: id.split('/').pop(), aliases: undefined, group: 'HuggingFace', custom: true, sourceId: id, desc: id, benchmarks: null, quantAdjustRow: row.quantAdjustRow ?? row.name,
});

function verifiedStructure(family, c) {
  const profile = Object.hasOwn(VERIFIED_STRUCTURES, family) ? VERIFIED_STRUCTURES[family] : undefined;
  const same = (want, got) => (want === null ? got == null : JSON.stringify(want) === JSON.stringify(got));
  return profile && Object.entries(profile.match).every(([k, v]) => same(v, c[k])) ? profile : undefined;
}

// model_type을 계열 키로 정규화 — qwen3_5 / qwen3_5_moe / qwen3_5_moe_text 를 한 계열로 본다.
function familyOf(modelType) {
  const t = String(modelType || '');
  if (HYBRID_LINEAR_TYPES.has(t)) return 'qwen3_5';
  if (t === 'deepseek_v41' || t === 'deepseek_v41_text') return 'deepseek_v41';
  if (t === 'muse_spark' || t === 'muse_spark_text') return 'muse_spark';
  if (t === 'muse_glimmer' || t === 'muse_glimmer_text') return 'muse_glimmer';
  if (t === 'qwen4_moe' || t === 'qwen4_moe_text') return 'qwen4_moe';
  if (t === 'gemma3' || t === 'gemma3_text') return 'gemma3';
  return t;
}

// DeepSeek-V4 계열 config → compressedKv(calcKVCache 압축 분기의 입력). 공식 추론 코드의 버퍼 배치를 그대로 옮기고,
// 그 코드가 전제하는 배치가 아니면 계산하지 않는다(fail closed). 출처·버퍼 목록은 compressedKvBytes 주석.
//   V4  : 0 = 창만 · 4 = CSA(압축기 overlap + 인덱서) · 128 = HCA(압축기만). 압축 레이어는 전부 자기 캐시를 갖는다.
//   V4.1: 0 = 창만 · 1·2 = CSA2. kv_source_layer_ids만 압축 KV·인덱서 K를 갖고, 나머지는 앞 소스를 읽는다.
//         기술 보고서 §2.3.1: Full(소스 = KV + 인덱싱) · Reindex(앞 KV + 자기 인덱싱) · Reuse(앞 KV + 앞 Top-K).
const DEEPSEEK_V4_RATIOS = Object.freeze({ deepseek_v4: new Set([0, 4, 128]), deepseek_v41: new Set([0, 1, 2]) });
// 인덱서 프리필 점수 버퍼 — vLLM 기본 상한 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB = 512 MiB (compressedKvBytes 주석의 출처).
const DEEPSEEK_INDEXER_WORKSPACE_BYTES = 512 * 1024 * 1024;
function deepseekCompressedKv(c, family, layerCount) {
  const posInt = (v) => Number.isInteger(v) && v > 0;
  const fail = (why) => { throw new Error(`DeepSeek-V4 계열 config의 ${why} — 계산하지 않습니다`); };
  for (const k of ['head_dim', 'index_head_dim', 'index_n_heads', 'index_topk', 'sliding_window', 'o_groups', 'vocab_size', 'n_routed_experts']) {
    if (!posInt(c[k])) fail(`${k} 값이 양의 정수가 아니에요`);
  }
  const routedExperts = [c.n_routed_experts];
  // 참조 코드는 KV 헤드 하나(wkv: dim → head_dim)를 전 쿼리 헤드가 공유한다. 다른 값이면 같은 코드가 아니다.
  if (c.num_key_value_heads !== 1) fail('num_key_value_heads가 1이 아니에요');
  if (c.kv_lora_rank != null) fail('kv_lora_rank(MLA)가 함께 선언돼 있어요');
  const nextn = c.num_nextn_predict_layers ?? 0;
  const ratios = c.compress_ratios;
  if (!Array.isArray(ratios) || ratios.length !== layerCount + nextn) {
    fail('compress_ratios 길이가 num_hidden_layers + num_nextn_predict_layers와 달라요');
  }
  const allowed = DEEPSEEK_V4_RATIOS[family];
  if (!ratios.every((r) => allowed.has(r))) fail(`compress_ratios에 검증된 값(${[...allowed].join('·')}) 밖의 값이 있어요`);
  // MTP/DSpark 층은 창만 쓴다(V4.1 DSparkAttention: assert compress_ratio == 0).
  if (ratios.slice(layerCount).some((r) => r !== 0)) fail('MTP/DSpark 층의 compress_ratios가 0이 아니에요');
  const backbone = ratios.slice(0, layerCount);
  const headDim = c.head_dim;
  const indexDim = c.index_head_dim;
  const byRatio = new Map(); // ratio → 자기 캐시를 가진 층 수
  let stateBytes = 0;
  let windowLayers = ratios.length;
  let tokenStateBytes = 0;
  let engramParams = 0;
  if (family === 'deepseek_v4') {
    if (c.num_hash_layers != null && !(Number.isInteger(c.num_hash_layers) && c.num_hash_layers >= 0 && c.num_hash_layers <= layerCount)) {
      fail('num_hash_layers 값이 0..num_hidden_layers 정수가 아니에요');
    }
    for (const r of backbone) {
      if (!r) continue;
      byRatio.set(r, (byRatio.get(r) || 0) + 1);
      const coff = r === 4 ? 2 : 1; // ratio 4만 overlap 압축(상태 폭 2배)
      stateBytes += 2 * (coff * r) * (coff * headDim) * 4; // kv_state + score_state, fp32
      if (r === 4) stateBytes += 2 * (2 * r) * (2 * indexDim) * 4; // 인덱서 자체 압축기(overlap, index_head_dim)
    }
  } else {
    const ids = (k) => {
      const v = c[k];
      if (!Array.isArray(v) || !v.length || !v.every((i, n) => Number.isInteger(i) && i >= 0 && i < layerCount && (n === 0 || i > v[n - 1]))) {
        fail(`${k}가 0..num_hidden_layers-1의 오름차순 정수 배열이 아니에요`);
      }
      return v;
    };
    const kvSources = ids('kv_source_layer_ids');
    const indexSources = ids('index_source_layer_ids');
    // Full 모드 = KV 소스이자 인덱스 소스. 소스가 인덱싱하지 않으면 뒤 층이 옛 KV 기준 Top-K를 재사용하게 된다.
    if (!kvSources.every((s) => indexSources.includes(s) && backbone[s] > 0)) fail('KV 소스 층이 인덱스 소스가 아니거나 압축 층이 아니에요');
    if (!indexSources.every((s) => backbone[s] > 0)) fail('인덱스 소스 층이 압축 층이 아니에요');
    for (let i = 0; i < layerCount; i++) {
      if (!backbone[i]) continue;
      const kv = kvSources.filter((s) => s <= i).pop();
      const ix = indexSources.filter((s) => s <= i).pop();
      // 압축 층은 같은 비율의 앞 소스 캐시를 읽고, 그 캐시를 기준으로 고른 Top-K를 써야 한다.
      if (kv === undefined || backbone[kv] !== backbone[i] || ix === undefined || ix < kv) {
        fail(`${i}층이 읽을 같은 비율의 KV 소스·인덱스 소스가 없어요`);
      }
    }
    const cand = c.candidate_source_layer_id ?? -1;
    if (!(cand === -1 || (indexSources.includes(cand) && posInt(c.candidate_topk_blocks) && posInt(c.candidate_block_size)))) {
      fail('candidate_source_layer_id가 -1이나 인덱스 소스 층이 아니에요');
    }
    // 후보 마스크는 소스 층의 압축 좌표(폭 ctx/ratio)로 만들어지고 그 뒤 모든 인덱서가 그대로 쓴다(uses_candidates) — 비율이 같아야 한다.
    if (cand !== -1 && indexSources.some((s) => s > cand && backbone[s] !== backbone[cand])) {
      fail('candidate_source_layer_id 뒤 인덱스 층의 압축 비율이 후보 마스크와 달라요');
    }
    for (const s of kvSources) {
      const r = backbone[s];
      byRatio.set(r, (byRatio.get(r) || 0) + 1);
      if (r > 1) stateBytes += 2 * r * headDim * 4; // Compressor kv_state + score_state (ratio, head_dim) fp32 — ratio 1은 상태 없음
    }
    const engram = c.engram_layer_ids ?? [];
    if (!Array.isArray(engram) || !engram.every((i) => Number.isInteger(i) && i >= 0 && i < layerCount)) {
      fail('engram_layer_ids가 0..num_hidden_layers-1 정수 배열이 아니에요');
    }
    if (engram.length) {
      tokenStateBytes = 8; // NgramHashState.cache (max_seq_len,) int64
      const rows = c.engram_num_embeddings;
      if (!Array.isArray(rows) || rows.length !== engram.length || !rows.every((r) => Number.isSafeInteger(r) && r > 0) || !posInt(c.engram_head_dim)) {
        fail('engram_num_embeddings·engram_head_dim이 engram 층마다의 양의 정수가 아니에요');
      }
      engramParams = rows.reduce((a, r) => a + r * c.engram_head_dim, 0); // ParallelEngramEmbedding(rows, engram_head_dim)
    }
    if (!(c.dspark_block_size == null || (Number.isInteger(c.dspark_block_size) && c.dspark_block_size >= 0))) {
      fail('dspark_block_size 값이 비음수 정수가 아니에요');
    }
    // DSpark 블록은 dspark_block_size가 있을 때만 만들어진다(Transformer.__init__) — 없으면 MTP 층 창도 없다.
    if (!c.dspark_block_size) windowLayers = layerCount;
    else if (nextn > 0) routedExperts.push(c.dspark_n_routed_experts || c.n_routed_experts); // ModelArgs.get_moe_config
    if (!routedExperts.every(posInt)) fail('dspark_n_routed_experts 값이 양의 정수가 아니에요');
  }
  const caches = [];
  for (const [ratio, layers] of [...byRatio].sort((a, b) => a[0] - b[0])) {
    caches.push({ ratio, dim: headDim, layers }); // 주 KV(잠재 head_dim, K=V 공유)
    // 인덱서 K: V4는 ratio 4 층만, V4.1은 모든 KV 소스(Indexer.owns_k)
    if (family === 'deepseek_v41' || ratio === 4) caches.push({ ratio, dim: indexDim, layers });
  }
  return {
    compressedKv: {
      family, windowSize: c.sliding_window, windowLayers, headDim, caches, stateBytes, tokenStateBytes,
      workspaceBytes: DEEPSEEK_INDEXER_WORKSPACE_BYTES,
      kvLayers: [...byRatio.values()].reduce((s, n) => s + n, 0), oGroups: c.o_groups, indexHeads: c.index_n_heads,
      vocabSize: c.vocab_size, routedExperts,
    },
    engramParams: engramParams ? engramParams / 1e9 : undefined,
  };
}

// config 치수로 파라미터 수의 자릿수를 재구성한다(이름 추정 교차검증용, 정밀 산출 아님).
function paramsFromDims(c, layerCount) {
  const h = c.hidden_size;
  if (!h || !layerCount) return null;
  const attnHeads = c.num_attention_heads || 0;
  const kvHeads = c.num_key_value_heads ?? attnHeads;
  const hd = c.head_dim ?? (attnHeads ? Math.round(h / attnHeads) : 128);
  const qDim = attnHeads * hd;
  const kvDim = kvHeads * hd;
  const attn = h * qDim + 2 * h * kvDim + qDim * h; // q + k,v + o
  const nExp = c.num_local_experts || c.num_experts || c.n_routed_experts || 0;
  const inter = nExp
    ? (c.moe_intermediate_size || 0) * (nExp + (c.n_shared_experts || c.num_shared_experts || 0))
    : c.intermediate_size || 0;
  const ffn = 3 * h * inter; // gate + up + down
  const embed = c.vocab_size ? c.vocab_size * h * (c.tie_word_embeddings ? 1 : 2) : 0;
  return (layerCount * (attn + ffn) + embed) / 1e9;
}

// checkpoint/evidence 자릿수 검증에 쓸 수 있는 config에서만 구조 추정치를 만든다.
// 전문가 배치가 일부 레이어에만 적용되는 MoE는 현재 근사식이 그 배치를 모델링하지 못한다.
function checkpointSanityParams(c, layerCount) {
  const nExp = c.num_local_experts || c.num_experts || c.n_routed_experts || 0;
  const hasMoePlacement = nExp && (
    c.moe_layer_freq != null || c.decoder_sparse_step != null ||
    c.mlp_only_layers != null || c.first_k_dense_replace != null ||
    c.interleave_moe_layer_step != null || c.n_dense_first_layers != null
  );
  const usable = !hasMoePlacement &&
    c.hidden_size && c.vocab_size && (nExp ? c.moe_intermediate_size : c.intermediate_size);
  return usable ? paramsFromDims(c, layerCount) : null;
}

// 저장 element와 논리 파라미터가 1:1이고 폭이 확정된 dtype만 여기 넣는다 — 이 집합에 있으면
// shard byte 등식이라는 강한 검증을 받는다. FP8은 packing 컨테이너가 아니라 1 element = 1 byte라
// 포함한다(DeepSeek-V3-FP8 류가 약한 밴드 대신 등식 검증을 받게 된다).
// ⚠ I8/U8/I32/U32는 제외 — GPTQ(I32)·NF4(U8)가 여러 값을 packing하는 컨테이너라 폭이 확정되지
// 않는다. 이들은 bytes/parameter 밴드로만 검증한다.
const ONE_TO_ONE_SAFETENSORS_DTYPES = new Map([
  ['F64', 8], ['F32', 4], ['F16', 2], ['BF16', 2],
  ['F8_E4M3', 1], ['F8_E4M3FN', 1], ['F8_E5M2', 1], ['F8_E8M0', 1],
  ['I64', 8], ['U64', 8], ['I16', 2], ['U16', 2], ['BOOL', 1],
]);
const COMMIT_SHA_RE = /^(?:[a-f0-9]{40}|[a-f0-9]{64})$/i;

// HF model API의 safetensors.parameters는 dtype별 *논리 파라미터 수*다. GPTQ/AWQ처럼
// I32 컨테이너에 여러 값을 packing한 레포도 원래 shape의 논리 수를 보고한다. 모든 dtype의
// 합계를 쓰되, float-only는 shard bytes 등식으로, 그 밖은 bytes/parameter 안전 밴드로 검증한다.
// https://huggingface.co/docs/huggingface_hub/package_reference/hf_api#huggingface_hub.hf_api.HfApi.get_safetensors_metadata
// https://huggingface.co/api/models/Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4/revision/e9c932ac1893a49ae0fc497ad6e1e86e2e39af20
export function resolveParameterCount({
  checkpointBytes,
  safetensorsParameters,
  safetensorsTotal,
  revision,
} = {}) {
  if (safetensorsParameters == null) return null;
  if (!COMMIT_SHA_RE.test(String(revision || ''))) {
    throw new Error('Hugging Face parameter evidence의 revision이 immutable commit SHA가 아니에요');
  }
  if (!safetensorsParameters || typeof safetensorsParameters !== 'object' || Array.isArray(safetensorsParameters)) {
    throw new Error('Hugging Face safetensors 파라미터 증거가 객체가 아니에요');
  }
  const entries = Object.entries(safetensorsParameters);
  if (!entries.length) throw new Error('Hugging Face safetensors 파라미터 증거가 비어 있어요');

  let totalParams = 0;
  let tensorBytes = 0;
  let nonOneToOneParams = 0;
  let allOneToOne = true;
  for (const [rawDtype, count] of entries) {
    const dtype = String(rawDtype).toUpperCase();
    const bytes = ONE_TO_ONE_SAFETENSORS_DTYPES.get(dtype);
    if (!(Number.isSafeInteger(count) && count >= 0)) {
      throw new Error(`safetensors 파라미터 수(${rawDtype})가 유효한 비음수 정수가 아니에요`);
    }
    totalParams += count;
    if (bytes) tensorBytes += count * bytes;
    else {
      nonOneToOneParams += count;
      allOneToOne = false;
    }
    if (!Number.isSafeInteger(totalParams) || !Number.isSafeInteger(tensorBytes)) {
      throw new Error('safetensors 파라미터 증거가 안전한 정수 범위를 벗어났어요');
    }
  }
  if (!(totalParams > 0)) throw new Error('safetensors 파라미터 합계가 양수가 아니에요');
  if (safetensorsTotal != null &&
      (!(Number.isSafeInteger(safetensorsTotal) && safetensorsTotal > 0) || Math.abs(safetensorsTotal - totalParams) > totalParams * 1e-4)) { // HF 집계가 천 개쯤 어긋나는 저장소가 있다(Ornith 1,536개 / 89.5억)
    throw new Error('safetensors 파라미터 dtype별 합계와 total 합계가 서로 달라요');
  }

  if (checkpointBytes != null) {
    if (!(Number.isSafeInteger(checkpointBytes) && checkpointBytes > 0)) {
      throw new Error('체크포인트 shard byte 합계가 유효한 양의 정수가 아니에요');
    }
    if (allOneToOne) {
      // safetensors 파일은 tensor data 외에 JSON header를 가진다. header slack은 최소 1MB,
      // 데이터의 1%, 절대 64MB 중 가장 엄격한 상한으로 제한한다.
      const headerSlack = checkpointBytes - tensorBytes;
      const maxHeaderSlack = Math.min(Math.max(1_000_000, tensorBytes * 0.01), 64_000_000);
      if (headerSlack < 0 || headerSlack > maxHeaderSlack) {
        throw new Error('safetensors 파라미터와 실제 checkpoint shard byte 합계가 서로 설명되지 않아요');
      }
    } else {
      // packed/혼합 레포는 auxiliary scale·zero-point 때문에 등식 검증이 불가능하다. 대신
      // API가 저장 element 수로 의미를 바꿀 때 생기는 조용한 2–8배 과소계산을 넓은 밴드로 차단한다.
      const minCheckpointBytes = tensorBytes + nonOneToOneParams * 0.1;
      const maxDataBytes = tensorBytes + nonOneToOneParams * 2.5;
      const maxCheckpointBytes = maxDataBytes + Math.max(64_000_000, maxDataBytes * 0.1);
      if (checkpointBytes < minCheckpointBytes || checkpointBytes > maxCheckpointBytes) {
        throw new Error('packed safetensors 파라미터 수와 checkpoint bytes/parameter 비율이 설명되지 않아요');
      }
    }
  }

  return {
    totalParamsB: totalParams / 1e9,
    tensorBytes: allOneToOne ? tensorBytes : null,
    source: 'hf-safetensors-parameters',
    confidence: 'exact',
    validation: checkpointBytes == null ? 'config-required' : allOneToOne ? 'byte-equality' : 'byte-band',
  };
}

// HF 즉석 파싱도 카탈로그 행과 같은 FP4 상한(weightBytes)을 쓴다 — 출시 FP4 전문가 수를 safetensors 증거에서 읽되,
// 샤드 바이트가 그 수로 정확히 설명될 때만 받는다. 선언: quant_method 'mxfp4'(gpt-oss — U8 컨테이너) ·
// expert_dtype 'fp4'(DeepSeek-V4 계열 — I8 컨테이너). 등식: FP4 수 × 4.25/8 + 1:1 dtype 바이트(+ V4.1 Engram의 32원소당
// E8M0 스케일) ≤ 샤드 합 ≤ 그 값 + 헤더 여유(resolveParameterCount의 1:1 상한과 같다). 실측: gpt-oss-120b 77 KB · V4.1 17.9 MB.
// 확인되지 않으면 상한을 두지 않는다 — 전부 선택한 정밀도로 세는 종래 계산(크게 세는 쪽)이 남는다.
function nativeFp4FromEvidence({ container, safetensorsParameters, checkpointBytes, extraBytes = 0 }) {
  if (!container || !safetensorsParameters || !(Number.isSafeInteger(checkpointBytes) && checkpointBytes > 0)) return undefined;
  let fp4 = 0;
  let bytes = extraBytes;
  for (const [rawDtype, count] of Object.entries(safetensorsParameters)) {
    const dtype = String(rawDtype).toUpperCase();
    if (dtype === container) { fp4 += count; continue; }
    const width = ONE_TO_ONE_SAFETENSORS_DTYPES.get(dtype);
    if (!width) return undefined; // 다른 packed 컨테이너가 섞이면 어느 수가 FP4인지 확정할 수 없다
    bytes += count * width;
  }
  if (!(fp4 > 0)) return undefined;
  const asOneByte = bytes + fp4; // 같은 컨테이너를 원소당 1바이트(8bit 정수)로 읽은 크기
  bytes += fp4 * (FP4_STORAGE_BPW / 8);
  const slack = checkpointBytes - bytes;
  const maxSlack = Math.min(Math.max(1_000_000, bytes * 0.01), 64_000_000);
  // 1바이트 해석도 헤더 여유 안에서 맞으면 증거가 FP4를 가려내지 못한다 — 할인하지 않는다(Codex 2차 검수: U8 100M + BF16 6.9B)
  if (asOneByte - checkpointBytes <= maxSlack) return undefined;
  return slack >= 0 && slack <= maxSlack ? fp4 / 1e9 : undefined;
}

// 공식 config의 전문가 층 — 여기서 읽은 값이 공개 GGUF의 텐서와 같음을 확인한 계열만(test/system-ram.test.mjs). 그 밖은 undefined.
const EXPERT_CONFIG_TYPES = new Set(['glm4_moe_lite', 'glm_moe_dsa', 'gpt_oss', 'qwen3_5_moe', 'qwen4_moe', 'gemma4', 'hy_v3', 'laguna', 'deepseek_v4', 'mellum', 'flint', 'sarvam_mla', 'minicpm5_moe']);
export function expertsFromConfig(c) {
  const type = String(c.model_type || '').replace(/_text$/, '');
  const whole = (n) => (Number.isSafeInteger(n) && n > 0 ? n : 0);
  const count = whole(c.num_experts ?? c.n_routed_experts ?? c.num_local_experts);
  const used = whole(c.num_experts_per_tok ?? c.top_k_experts);
  const width = whole(c.moe_intermediate_size ?? (type === 'gpt_oss' ? c.intermediate_size : 0));
  const total = whole(c.num_hidden_layers);
  if (!EXPERT_CONFIG_TYPES.has(type) || !count || !used || !width || !total) return undefined;
  if ((c.decoder_sparse_step ?? 1) !== 1 || (c.moe_layer_freq ?? 1) !== 1) return undefined;
  const dense = new Set(Array.isArray(c.mlp_layer_types)
    ? c.mlp_layer_types.flatMap((t, i) => (t === 'sparse' ? [] : [i]))
    : [...(c.mlp_only_layers || []), ...Array.from({ length: c.first_k_dense_replace || 0 }, (_, i) => i)]);
  const at = Array.from({ length: total }, (_, i) => i).filter((i) => !dense.has(i));
  if (!at.length) return undefined;
  const first = at[0];
  const run = at.length === total - first;
  return { count, used, width, ...(run ? (first ? { first } : {}) : { at }), ...(type === 'hy_v3' ? { draftOnCard: true } : {}) };
}

// 이름만 보고 같은 구조라 하지 않는다: 앞 출시본(sameStructure)도 층·캐시를 정하는 값이 그 행과 같아야 한다
const RELEASE_SHAPE = { num_hidden_layers: 'layerCount', hidden_size: 'hiddenSize', num_key_value_heads: 'kvHeads', kv_lora_rank: 'mlaKvLoraRank', sliding_window: 'slidingWindow', n_routed_experts: 'numExperts' };
export function parseHfConfig(id, raw, totalSize, parameterEvidence) {
  // 일반 파싱은 의도적으로 fail-closed다. 익숙한 필드명을 쓰면서 메모리 레이아웃이 다른 config
  // (반복 레이어·혼합 linear/GQA·압축/인덱스 어텐션·멀티모달 프로젝터)는 그럴듯한 오답을 만든다.
  // 숫자를 내지 않는 편이 틀린 fit보다 안전하다.
  const inner = raw.text_config || raw;
  // 계열 판정은 *텍스트 본체*(inner)를 우선한다. 종래엔 OR라서 래퍼만 qwen3_5면 본체가 미지 계열이어도
  // linear 상태 공식이 허용됐다. 양쪽이 다 선언돼 있고 계열이 갈리면 어느 쪽이 참인지 알 수 없어 거부한다.
  if (raw !== inner && raw.model_type && inner.model_type &&
      HYBRID_LINEAR_TYPES.has(String(raw.model_type)) !== HYBRID_LINEAR_TYPES.has(String(inner.model_type))) {
    throw new Error('최상위와 text_config의 model_type 계열이 서로 달라요 — 계산하지 않습니다');
  }
  // 융합(cross-attention) 계열은 KV가 이미지 토큰 쪽으로도 자란다.
  if (raw.cross_attention_layers || raw.cross_attention_config || inner.cross_attention_layers || inner.cross_attention_config) {
    throw new Error('cross-attention 융합 멀티모달은 아직 지원하지 않아요');
  }
  const { max_position_embeddings: limit } = inner; // 문맥 한도는 그 저장소의 것
  const asRow = (row) => ({ ...rowAs(row, id), ...(Number.isSafeInteger(limit) && limit > 0 ? { maxContext: limit } : {}), parameterSource: 'catalog-shape' });
  const release = catalogRowOf(id);
  if (release && !release.aliases.some((a) => a.toLowerCase() === id.toLowerCase())) {
    if (!Object.entries(RELEASE_SHAPE).every(([key, field]) => release[field] == null || inner[key] === release[field])) throw hfError('base_mismatch', `${id} does not have the layers of ${release.name}, so its layer structure is unknown`);
    return asRow(release);
  }
  const twin = rowOfShape(raw, inner);
  if (twin) {
    const counts = parameterEvidence?.safetensorsParameters;
    const params = counts ? Object.values(counts).reduce((a, n) => a + n, 0) : (totalSize || 0) / 2; // 증거가 바이트뿐이면 BF16
    const ratio = params / (twin.totalParams * 1e9);
    if (!(ratio >= 0.75 && ratio <= 1.03)) throw hfError('base_mismatch', `${id} has the layer settings of ${twin.name} but not its parameter count, so its layer structure is unknown`);
    return asRow(twin);
  }
  // 래퍼와 본체의 계열이 다르면 어느 쪽 구조인지 알 수 없다 — 검증 프로필을 쓰지 않는다.
  const profile = raw !== inner && raw.model_type && inner.model_type && familyOf(raw.model_type) !== familyOf(inner.model_type)
    ? undefined
    : verifiedStructure(familyOf(inner.model_type || raw.model_type), inner);
  const isHybridLinear = HYBRID_LINEAR_TYPES.has(String(inner.model_type ?? raw.model_type ?? '')) || Boolean(profile?.match.linear_num_key_heads);

  // 멀티모달 래퍼(text_config) 자체는 막지 않는다 — 판정 대상은 *텍스트 본체의 메모리 레이아웃*이고,
  // 가중치는 safetensors 전체 크기(비전 타워 포함)로 잡히므로 전체 체크포인트 기준으로 정합하다.
  // 대신 텍스트 본체가 아래 게이트를 전부 통과해야 한다.
  const modelType = familyOf(inner.model_type || raw.model_type);
  const c = modelType === 'gemma3' ? withGemma3Layers(inner) : inner;
  // MTP는 디코더 본체 밖이라 KV·가중치 계산에 들어가지 않는 메타데이터지만, 공시(structuralAssumptions)의
  // 입력이다. 래퍼(top-level)에만 이 키가 있는 config은 구조 키 정책이 이미 통과시키므로
  // (num_nextn_predict_layers=BENIGN, mtp_num_hidden_layers=qwen3_5 family key) text body만 읽으면
  // 공시가 조용히 사라졌다. text body를 우선하고 래퍼를 fallback으로 정규화한다.
  // 읽는 스코프가 늘었으므로 값 검증도 같은 스코프에 적용한다 — 검증 없는 새 입력 경로는 만들지 않는다.
  const mtpScopes = raw === inner ? [c] : [c, raw];
  for (const key of ['num_nextn_predict_layers', 'mtp_num_hidden_layers']) {
    for (const scope of mtpScopes) {
      if (scope[key] != null && !(Number.isInteger(scope[key]) && scope[key] >= 0)) {
        throw new Error(`config의 ${key} 값이 비음수 정수가 아니에요 — 계산하지 않습니다`);
      }
    }
  }
  const mtpField = (key) => (c[key] != null ? c[key] : (raw !== inner ? raw[key] : undefined)) || 0;
  const mtpLayerCount = Math.max(mtpField('num_nextn_predict_layers'), mtpField('mtp_num_hidden_layers')) || undefined;
  if ((c.num_loops || 1) !== 1 && !profile?.fields.layerLoops) {
    throw new Error('반복 레이어(num_loops) 아키텍처는 아직 지원하지 않아요');
  }
  // DeepSeek-V4 계열(deepseek_v4 · deepseek_v41)만 압축·인덱스 키를 deepseekCompressedKv로 모델링한다. 같은 키를 쓰는
  // 다른 계열(GLM DSA 등)은 그대로 거부한다 — 키 이름이 같아도 캐시 배치가 같다는 보장이 없다.
  const dsFamily = modelType === 'deepseek_v4' || modelType === 'deepseek_v41' ? modelType : null;
  if (c.block_configs || c.gqa_layers || c.linear_attn_config ||
      (!dsFamily && (c.compress_ratios || c.num_hash_layers || c.index_topk))) {
    throw new Error('비표준 압축·희소·혼합 어텐션 아키텍처는 아직 지원하지 않아요');
  }
  // 공식 DeepSeek config에는 layer_types가 없다(참조 코드는 compress_ratios만 읽는다). 둘 다 있으면 다른 구현용 config다.
  if (dsFamily && c.layer_types != null) {
    throw new Error('DeepSeek-V4 계열 config에 layer_types가 함께 있어 어느 배치가 참인지 알 수 없어요 — 계산하지 않습니다');
  }
  // Mamba/SSM 블록 스케줄(Nemotron-H류)은 layer_types가 아니라 layers_block_type을 쓴다.
  // 이걸 못 보면 전 레이어를 full attention으로 계산해 KV를 수 배 과대 산정한다(실증: Nemotron-3.5-Lightning 52L 중 attention 6L).
  const verifiedSsm = profile?.match.ssm_state_size !== undefined;
  if (Array.isArray(c.layers_block_type) || Array.isArray(c.block_types) || (!verifiedSsm && (c.ssm_state_size || c.mamba_num_heads))) {
    throw new Error('Mamba/SSM 블록 스케줄 아키텍처는 아직 지원하지 않아요');
  }
  // MLA + 선형/그룹 하이브리드(bailing_hybrid류) — MLA 균일 경로로 계산하면 틀린다.
  if (c.kv_lora_rank && (c.num_kv_heads_for_linear_attn != null || c.layer_group_size || c.short_conv_kernel_size)) {
    throw new Error('MLA + 선형 어텐션 혼합 아키텍처는 아직 지원하지 않아요');
  }
  // 모르는 레이어 타입이 하나라도 있으면 거부(허용목록) — 'conv' 등.
  if (Array.isArray(c.layer_types)) {
    const unknown = [...new Set(c.layer_types.map(String))].filter((t) => !KNOWN_LAYER_TYPES.has(t));
    if (unknown.length) {
      throw new Error(`알 수 없는 어텐션 레이어 타입(${unknown.join(', ')})은 아직 지원하지 않아요`);
    }
  }
  // 레이어별로 *다른* 윈도우 크기(sliding_windows 복수형, ExaoneMoe류). 단수 sliding_window 하나로
  // 표현할 수 없다. 이걸 못 보면 sliding=0이 되어 아래 분기가 슬라이딩 레이어를 'KV 없는 linear'로
  // 취급한다 → KV 과소계산 = 거짓 "fits"(실증: K-EXAONE-2.0 78레이어 중 20레이어만 KV 보유로 산출).
  if (c.sliding_windows || c.mtp_sliding_windows) {
    throw new Error('레이어별로 다른 슬라이딩 윈도우(sliding_windows)는 아직 지원하지 않아요');
  }
  // 미지 구조 필드 게이트(#87) — 구조에 영향 줄 수 있는 이름인데 의미를 모르는 키가 있으면 거부.
  // 특정 실패 패턴을 막는 위 검사들보다 뒤에 둔다(그쪽이 더 정확한 메시지를 준다).
  const familyKeys = FAMILY_STRUCTURAL_KEYS.get(modelType);
  // 두 스코프를 모두 스캔한다 — 종래엔 text_config만 봐서 최상위에 구조 필드를 두면 그대로 통과했다.
  const scanScopes = raw === inner ? [inner] : [inner, raw];
  const unknownStructural = [...new Set(scanScopes.flatMap((s) => Object.keys(s)))].filter(
    (k) =>
      STRUCTURAL_KEY_RE.test(k) &&
      !scanScopes.every((s) => !Object.hasOwn(s, k) || isNumberTag(k, s[k])) &&
      !ENGINE_READ_KEYS.has(k) &&
      !BENIGN_STRUCTURAL_KEYS.has(k) &&
      !(c.kv_lora_rank && MLA_ONLY_KEYS.has(k)) &&
      !(familyKeys && familyKeys.has(k)) &&
      !(profile && (Object.hasOwn(profile.match, k) || profile.extra.includes(k)))
  );
  if (unknownStructural.length) {
    throw new Error(
      `구조를 알 수 없는 config 필드(${unknownStructural.slice(0, 4).join(', ')}` +
        `${unknownStructural.length > 4 ? ` 외 ${unknownStructural.length - 4}개` : ''})가 있어 계산하지 않아요`
    );
  }
  const layerCount = c.num_hidden_layers;
  if (!layerCount) throw new Error('config에 num_hidden_layers 없음');

  // 값 검증 — 종래엔 필드가 "있는지"만 보고 값은 안 봤다. 그래서 0·음수·소수·문자열이 그대로
  // 계산에 들어갔다. num_key_value_heads: 0 이면 calcKVCache의 falsy 가드가 KV를 0으로 돌려주고,
  // num_attention_heads가 아예 없으면 kvHeads가 1로 떨어져 32-head MHA를 32배 과소계산한다.
  // 둘 다 거짓 "fits" 방향이다.
  const posInt = (v) => Number.isInteger(v) && v > 0;
  if (!posInt(layerCount)) throw new Error('num_hidden_layers 값이 양의 정수가 아니에요');
  if (!posInt(c.num_attention_heads)) {
    throw new Error('config에 num_attention_heads가 없거나 값이 양의 정수가 아니에요 — KV 치수를 추정하지 않습니다');
  }
  // 계산에 산술로 들어가는 값은 전부 검증한다 — 하나라도 빠지면 음수·NaN이 그대로 흘러가
  // KV가 음수가 되거나(예: global_head_dim: -1024 → KV -63.9 GiB) 상태가 NaN이 되어 'yes'가 나온다.
  for (const k of [
    'num_key_value_heads', 'head_dim', 'hidden_size', 'kv_lora_rank', 'qk_rope_head_dim',
    'global_head_dim', 'max_position_embeddings',
    'linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim',
    'linear_value_head_dim', 'linear_conv_kernel_dim',
  ]) {
    if (c[k] != null && !posInt(c[k])) {
      throw new Error(`config의 ${k} 값이 양의 정수가 아니에요 — 계산하지 않습니다`);
    }
  }
  // layer_types가 배열이 아니면 타입·길이 검사를 모두 우회한다(문자열이면 .filter가 없어 다른 경로로 샌다).
  if (c.layer_types != null && !Array.isArray(c.layer_types)) {
    throw new Error('layer_types가 배열이 아니에요 — 계산하지 않습니다');
  }
  // sliding_window만은 0을 허용한다 — "슬라이딩 비활성"의 관례적 표기다(아래 slidingActive가 판정).
  if (c.sliding_window != null && c.sliding_window !== 0 && !posInt(c.sliding_window)) {
    throw new Error('config의 sliding_window 값이 양의 정수가 아니에요 — 계산하지 않습니다');
  }
  // 두 메타데이터가 어긋나면 어느 쪽이 참인지 알 수 없다.
  if (Array.isArray(c.layer_types) && c.layer_types.length !== layerCount) {
    throw new Error('layer_types 길이가 num_hidden_layers와 달라요 — 계산하지 않습니다');
  }

  const attnHeads = c.num_attention_heads;
  const kvHeads = c.num_key_value_heads ?? attnHeads ?? 1;
  const headDim = c.head_dim ?? (c.hidden_size && attnHeads ? Math.round(c.hidden_size / attnHeads) : 128);

  // muse_spark · muse_glimmer: 층별 배열은 KV와 무관하지만, 층 수와 어긋난 배열은 다른 구조의 config다.
  if (modelType === 'muse_spark' || modelType === 'muse_glimmer') {
    const perLayer = (k, ok) => {
      if (c[k] != null && !(Array.isArray(c[k]) && c[k].length === layerCount && c[k].every(ok))) {
        throw new Error(`config의 ${k}가 층 수만큼의 올바른 값 배열이 아니에요 — 계산하지 않습니다`);
      }
    };
    perLayer('layer_rope_theta', (v) => Number.isFinite(v) && v >= 0);
    perLayer('mlp_layer_types', (v) => v === 'sparse' || v === 'dense');
  }
  if (modelType === 'flint' && c.no_rope_layer_indices != null &&
      !(Array.isArray(c.no_rope_layer_indices) && c.no_rope_layer_indices.every((i) => Number.isInteger(i) && i >= 0 && i < layerCount))) {
    throw new Error('config의 no_rope_layer_indices가 층 번호 배열이 아니에요 — 계산하지 않습니다');
  }
  if (modelType === 'minicpm5_moe' && c.use_gated_attention != null && typeof c.use_gated_attention !== 'boolean') {
    throw new Error('config의 use_gated_attention 값이 참/거짓이 아니에요 — 계산하지 않습니다');
  }

  // DeepSeek-V4 계열: 창·압축 캐시는 compressedKv 하나로 나간다 — sliding_window를 일반 슬라이딩 경로에 넣지 않는다.
  const ds = dsFamily ? deepseekCompressedKv(c, dsFamily, layerCount) : undefined;
  const compressedKv = ds?.compressedKv;

  // 슬라이딩 윈도우가 "실제로" 쓰이는지 판별 (sliding_window 값만 있고 미사용인 모델 오탐 방지)
  const hasSlidingLayers = Array.isArray(c.layer_types) && c.layer_types.some((t) => String(t).includes('sliding'));
  const slidingActive =
    !compressedKv &&
    (c.sliding_window || 0) > 0 &&
    c.use_sliding_window !== false &&
    // layer_types가 있으면 그것이 정본이다 — 전 층 full_attention이면 sliding_window 값이 있어도 슬라이딩이 아니다
    // (transformers: sliding_window = config.sliding_window if layer_types[i] == "sliding_attention" else None).
    // 종래엔 값만 보고 켜서 slidingSplit 기본 5:1로 KV를 1/6로 깎았다(Codex 리뷰 2026-10-18: Muse 전 층 full → 248 대신 40.4 GiB).
    (Array.isArray(c.layer_types) ? hasSlidingLayers : c.sliding_window < (c.max_position_embeddings || Infinity));
  const sliding = slidingActive ? c.sliding_window : 0;
  if (sliding && !Array.isArray(c.layer_types) && !c.kv_lora_rank) {
    throw new Error('레이어별 sliding/full 구성이 없는 모델은 정확히 계산할 수 없어요');
  }
  // 슬라이딩 레이어가 있는데 쓸 수 있는 윈도우 크기를 못 읽으면, 아래 분기가 sliding 레이어를
  // 'KV 없는 linear'로 해석해 그 레이어들의 KV를 통째로 삭제한다 — 거짓 "fits"의 직행로다.
  // sliding_windows(복수형) 말고도 swa_size 등 이름이 다른 경우가 있어 개별 필드명이 아니라
  // "윈도우를 못 읽었다"는 상태 자체로 막는다.
  if (hasSlidingLayers && !(sliding > 0)) {
    throw new Error('슬라이딩 어텐션 레이어가 있는데 윈도우 크기를 읽을 수 없어 계산하지 않아요');
  }

  // layer_types로 full attention 레이어 수 파악 (하이브리드/슬라이딩 정확도)
  let fullAttnLayers, globalAttnLayers, slidingAttnLayers, linearAttn;
  if (Array.isArray(c.layer_types)) {
    const linearCount = c.layer_types.filter((t) => String(t).includes('linear')).length;
    if (linearCount > 0) {
      // 선형/재귀 어텐션은 고정 상태 메모리를 갖는다 — 치수를 모르면 계산할 수 없다.
      // linear_num_key_heads가 빠져도 통과하던 구멍이 있었다 — 그러면 상태 크기가 NaN이 되고,
      // NaN은 free < 0 비교를 통과해 verdict가 'yes'로 떨어진다. 다섯 치수를 모두 요구한다.
      if (!isHybridLinear || !c.linear_num_key_heads || !c.linear_num_value_heads ||
          !c.linear_key_head_dim || !c.linear_value_head_dim) {
        throw new Error('linear/recurrent attention의 고정 상태 메모리는 HuggingFace 즉석 계산에서 지원하지 않아요');
      }
      linearAttn = {
        layers: linearCount,
        numKHeads: c.linear_num_key_heads,
        numVHeads: c.linear_num_value_heads,
        headKDim: c.linear_key_head_dim,
        headVDim: c.linear_value_head_dim,
        convKernel: c.linear_conv_kernel_dim || 4,
      };
    }
    const full = c.layer_types.filter((t) => String(t).includes('full')).length;
    if (sliding > 0) {
      // Record both counts exactly as declared: full may be 0 (all-sliding), and any
      // remaining linear layers hold no KV, so neither count can be derived from the other.
      globalAttnLayers = full;
      slidingAttnLayers = c.layer_types.filter((t) => String(t).includes('sliding')).length;
    } else if (full > 0 && full < layerCount) {
      fullAttnLayers = full; // 하이브리드 linear: full만 KV 보유
    }
  }

  const numExperts = c.num_local_experts || c.num_experts || c.n_routed_experts;
  const expertsPerToken = c.num_experts_per_tok;
  const isMoe = !!numExperts;

  // PLE(Per-Layer Embeddings, Gemma e2b/e4b류) 감지 — config에 두 필드가 있으면 텐서 크기 결정론 산출.
  // 검증된 gemma4_text 계열에 한해 pinned llama.cpp/GGUF 경로(입력층 텐서 → CPU/host 버퍼 배치)에서만 GPU weight
  // 차감 대상이 된다(residentParamsB·pleOffloadVerified 참조). 그 밖의 계열은 전체 상주로 fail-close.
  // 카탈로그의 손계산 값과 같은 식. 두 필드가 양의 안전 정수이고 곱도 안전 정수일 때만 산출한다 —
  // 문자열·0·음수·소수·NaN·Infinity·오버플로는 종래 `*` 강제변환으로 그럴듯한 수가 되거나 NaN이 흘렀다.
  const plePosInt = (v) => Number.isSafeInteger(v) && v > 0;
  const pleWellFormed = plePosInt(c.vocab_size_per_layer_input) && plePosInt(c.hidden_size_per_layer_input) &&
    Number.isSafeInteger(c.vocab_size_per_layer_input * c.hidden_size_per_layer_input * layerCount);
  const pleParams = pleWellFormed
    ? (c.vocab_size_per_layer_input * c.hidden_size_per_layer_input * layerCount) / 1e9
    : profile?.fields.pleParams;

  // MLA(Multi-head Latent Attention) 감지 — kv_lora_rank 있으면 압축 KV 경로(GLM-5.2/GLM-4.7-Flash 등).
  // ⚠ DeepSeek-V4류(kv_lora_rank 부재 + MQA/compressor)는 MLA 아님 → compressedKv 경로(deepseekCompressedKv).
  const mlaKvLoraRank = c.kv_lora_rank || undefined;
  const mlaRopeDim = mlaKvLoraRank ? (c.qk_rope_head_dim || 0) : undefined;

  // 슬라이딩 패턴 라벨은 layer_types 실카운트로 유도한다(gcd 약분 sliding:full). 종래엔 슬라이딩이면 무조건 '5:1'
  // (Gemma 4 관례)이라 Laguna(30:10)·Spark(27:9) 같은 3:1 배치에도 '5:1'이 붙었다. 라벨은 표시·감사용이고
  // KV 계산은 globalAttnLayers(실카운트)를 쓰므로 바이트는 불변. full이 0인 전층 슬라이딩도
  // 실카운트 그대로 '1:0'으로 적는다 — '5:1'로 적으면 없는 글로벌 레이어를 광고하게 된다.
  let slidingPattern;
  if (sliding && !mlaKvLoraRank) {
    const slidingCount = Array.isArray(c.layer_types) ? c.layer_types.filter((t) => String(t).includes('sliding')).length : 0;
    slidingPattern = slidingCount ? slidingPatternLabel(slidingCount, globalAttnLayers ?? 0) : '5:1';
  }

  // 파라미터 수: safetensors total_size(저장 dtype 바이트)에서 역산, 없으면 이름 추정
  let totalParams = null;
  let parameterSource = null;
  if (totalSize != null && !(Number.isFinite(totalSize) && totalSize > 0)) {
    throw new Error('체크포인트 크기(total_size)가 유효한 양수가 아니에요 — 계산하지 않습니다');
  }
  const resolvedEvidence = resolveParameterCount({
    checkpointBytes: totalSize,
    safetensorsParameters: parameterEvidence?.safetensorsParameters,
    safetensorsTotal: parameterEvidence?.safetensorsTotal,
    revision: parameterEvidence?.revision,
  });
  if (resolvedEvidence) {
    if (totalSize == null) {
      const dims = checkpointSanityParams(c, layerCount);
      if (!dims) {
        throw new Error('checkpoint byte 합계 없이 safetensors 파라미터 증거를 교차검증할 수 없어 계산하지 않아요');
      }
      if (resolvedEvidence.totalParamsB > dims * 4 || resolvedEvidence.totalParamsB < dims / 4) {
        throw new Error('safetensors 파라미터 수가 config 구조 추정과 자릿수가 달라 계산하지 않아요');
      }
    }
    if (resolvedEvidence.validation === 'byte-band') {
      const dims = checkpointSanityParams(c, layerCount);
      if (dims && (resolvedEvidence.totalParamsB > dims * 2 || resolvedEvidence.totalParamsB < dims / 2)) {
        throw new Error('packed safetensors 파라미터 수가 config 구조 추정과 달라 계산하지 않아요');
      }
    }
    totalParams = resolvedEvidence.totalParamsB;
    parameterSource = resolvedEvidence.source;
  }
  // DeepSeek-V4 계열 체크포인트는 FP4 전문가 + FP8 나머지 혼합이다. quantization_config는 fp8(1B)만 선언하므로 바이트에서
  // 역산하면 FP4 전문가를 절반으로 센다(V4.1-Flash 510.3GB → 510B, 실제 논리 763.2B) — 거짓 fits 방향이라 증거를 요구한다.
  if (dsFamily && !resolvedEvidence) {
    throw new Error('DeepSeek-V4 계열은 FP4·FP8 혼합 체크포인트라 safetensors 파라미터 증거 없이 파라미터 수를 계산하지 않아요');
  }
  if (totalSize && !resolvedEvidence) {
    // 선-양자화 레포(MLX/AWQ/bnb): 저장 비트폭의 진실은 quantization(.bits) — torch_dtype은 원본 정밀도라
    // ÷2 과소계산 → 거짓 "fits" (issue #2). 합성 재현: 8bit 레포에 qbits 무시 시 params 절반 (test/parsehf.test.mjs).
    // 혼합 정밀도(일부 레이어 상위 bit)는 params 과대 방향으로만 틀림 — 보수적이라 허용.
    // 저장 정보는 멀티모달 래퍼의 *최상위*에만 있는 경우가 있다. inner(text_config)만 보면
    // 4비트를 못 읽고 2바이트로 나눠 4배 과소계산 = 거짓 "fits"가 된다.
    // 실측: Qwen/Qwen3.5-397B-A17B-GPTQ-Int4 는 quantization_config.bits=4가 raw 최상위에 있고
    // text_config는 중첩이라, inner만 읽던 종래 코드가 397B 모델을 117.8B로 계산했다.
    // 양쪽에 다 있고 서로 다르면 어느 쪽이 참인지 알 수 없으므로 거부한다.
    // 저장 정보는 최상위·중첩 어디에나 있을 수 있고 별칭(torch_dtype/dtype, quantization/
    // quantization_config)도 있다. 한 자리만 읽으면 다른 자리로 우회가 생기므로, **모든 선언을 모아**
    // 정규화한 뒤 충돌을 판정한다. (같은 키끼리만 비교하면 최상위 bits=4 + 중첩 quantization.bits=8
    // 같은 별칭 간 충돌을 놓친다.)
    const scopes = raw === inner ? [inner] : [inner, raw];
    const quantObjs = scopes.flatMap((s) => [s.quantization, s.quantization_config]).filter(Boolean);
    const bitsIn = (q) => {
      const declarations = [];
      if (q.bits != null) declarations.push(q.bits);
      if (q.load_in_4bit === true) declarations.push(4);
      if (q.load_in_8bit === true) declarations.push(8);
      const meth = String(q.quant_method || q.fmt || '').toLowerCase();
      if (meth.includes('fp8') || meth.includes('int8')) declarations.push(8);
      return declarations;
    };
    const declaredBits = [...new Set(quantObjs.flatMap(bitsIn))];
    if (declaredBits.length > 1) {
      throw new Error(`양자화 비트폭 선언이 서로 달라요(${declaredBits.join(', ')}) — 계산하지 않습니다`);
    }
    const qbits = declaredBits[0];
    if (qbits !== undefined && !(Number.isInteger(qbits) && qbits >= 1 && qbits <= 64)) {
      throw new Error(`양자화 비트폭(${qbits})이 1–64 사이 정수가 아니에요 — 계산하지 않습니다`);
    }
    const dtypes = [...new Set(
      scopes.flatMap((s) => [s.torch_dtype, s.dtype]).filter((v) => v != null).map((v) => String(v).toLowerCase())
    )];
    if (dtypes.length > 1) {
      throw new Error(`dtype 선언이 서로 달라요(${dtypes.join(', ')}) — 계산하지 않습니다`);
    }
    const dt = dtypes[0] || '';
    // 양자화를 *선언해놓고* 비트폭을 못 읽으면 2바이트로 추정하지 않는다 — 그 추정이 틀리는
    // 방향이 곧 거짓 fits다. 실측: gpt-oss는 dtype도 bits도 없이 quant_method만 "mxfp4"라
    // 종래엔 bf16으로 가정해 117B 모델을 32.6B로 계산했다(3.6배 과소, #98).
    // 반대로 양자화 선언이 아예 없으면 bf16이 HF 관례이므로 종래 기본값을 유지한다.
    if (quantObjs.length && qbits === undefined) {
      const meth = quantObjs.map((q) => q.quant_method || q.fmt).filter(Boolean).join(', ');
      throw new Error(`선언된 양자화(${meth || '방식 미상'})의 저장 비트폭을 확정할 수 없어 계산하지 않아요`);
    }
    if (!qbits && !dt) {
      throw new Error('체크포인트의 저장 dtype이 명시되지 않아 파라미터 수를 계산하지 않아요');
    }
    const dtypeBytes = qbits ? qbits / 8
      : dt.includes('float64') || dt.includes('fp64') ? 8
        : dt.includes('float32') || dt.includes('fp32') ? 4
          : dt.includes('bfloat16') || dt.includes('bf16') || dt.includes('float16') || dt.includes('fp16') ? 2
            : dt.includes('float8') || dt.includes('fp8') || dt.includes('int8') || dt.includes('uint8') ? 1
              : null;
    if (!dtypeBytes) {
      throw new Error(`체크포인트의 저장 dtype(${dt})을 해석할 수 없어 파라미터 수를 계산하지 않아요`);
    }
    totalParams = totalSize / dtypeBytes / 1e9;
    parameterSource = 'uniform-checkpoint';
    // total_size sanity check — 종래엔 아래 fallback 경로에만 교차검증이 있어서, total_size가
    // 있기만 하면 그 값을 무조건 믿었다. 그런데 index의 metadata.total_size가 아예 틀린 레포가 있다.
    // 실증: InternScience/Agents-A1-4B는 shard 2개(텍스트 32L·hidden 2560 = ~4B급 멀티모달)인데
    // total_size가 550.7GB로 적혀 있어 275.3B가 산출됐다 — 2개 샤드에 550GB는 물리적으로 불가능하다.
    //
    // 심판은 레포 *이름*이 아니라 config *치수*로 한다. 이름이 틀리고 크기가 맞는 반대 사례가
    // 실재하기 때문이다(z-lab/Qwen3.8-27B-DFlash2 = 이름 27B, 실제 1.9B 드래프트 헤드).
    // 치수는 레이어 구조와 같은 출처라, 크기 메타데이터와 독립적인 제3의 앵커가 된다.
    // 목적은 '정밀 검증'이 아니라 '자릿수 붕괴 검출'이라 배수 여유를 크게 둔다.
    // 치수 추정이 성립할 때만 심판으로 쓴다 — FFN·임베딩 항이 빠지면 어텐션만 세어 심하게
    // 과소평가되고, 그 상태로 비교하면 정상 모델을 거짓 거부한다.
    // MoE일 때 paramsFromDims는 moe_intermediate_size로만 FFN을 센다. gpt_oss처럼 전문가 FFN 폭을
    // intermediate_size에 담는 config는 FFN이 0으로 잡혀 추정이 자릿수째 무너지므로 심판으로 쓸 수 없다
    // (실증: gpt-oss-120b 추정 ~2.1B vs 실제 32.6B → 거짓 거부).
    // MoE 배치 필드가 있으면 현재 근사식은 전 레이어에 전문가가 있다고 세므로 심판에서 제외한다.
    const dims = checkpointSanityParams(c, layerCount);
    if (dims && (totalParams > dims * 4 || totalParams < dims / 4)) {
      throw new Error(
        `체크포인트 크기로 계산한 파라미터 수(${totalParams.toFixed(1)}B)가 config 구조 추정` +
          `(~${dims.toFixed(1)}B)과 자릿수가 달라요 — 레포의 total_size 메타데이터를 믿을 수 없어 계산하지 않습니다`
      );
    }
  }
  if (!totalParams) {
    // 최후 수단인 이름 추정은 config 치수와 교차검증한다. 레포 이름이 *타깃* 모델을 가리키는
    // 드래프트 헤드·어댑터가 실재한다 — z-lab/Qwen3.8-27B-DFlash2는 5레이어 draft인데 이름은 27B다.
    const named = paramsFromName(id);
    if (!named) throw new Error('safetensors 크기도 이름 단서도 없어 파라미터 수를 구할 수 없어요');
    const dims = paramsFromDims(c, layerCount);
    if (dims && (named > dims * 2 || named < dims * 0.5)) {
      throw new Error(
        `레포 이름의 파라미터 수(${named}B)가 config 구조 추정(~${dims.toFixed(1)}B)과 달라요 — 드래프트/어댑터 레포일 수 있어 계산하지 않습니다`
      );
    }
    totalParams = named;
    parameterSource = 'model-name';
  }

  // PLE GPU 차감 검증 — 계열 허용(PLE_OFFLOAD_FAMILIES)만으로는 부족하다. 세 조건을 모두 요구한다:
  //  ① 선언이 pinned 공식 검증 profile(PLE_VERIFIED_PROFILES) 하나와 완전히 일치한다 — 층 수·hidden_size·
  //     intermediate_size·PLE 두 치수 전부. 밴드 정합만으로는 E2B hidden_size_per_layer_input ≤ 379(PLE +48%)가
  //     통과하고, PLE 치수 두 개만 대조하면 E2B 40·45·46층 부풀리기(PLE 곱의 세 번째 인자)와 E2B 본체+E4B 층 수
  //     같은 profile 혼합이 ②를 통과해 거짓 fits 구멍이 남는다.
  //  ② 체크포인트 총 파라미터에서 PLE를 뺀 잔여가 config 자체가 선언한 dense body(어텐션+FFN+임베딩,
  //     checkpointSanityParams)보다 작지 않다 — 계수 1의 구조 하한. 수축된 total_size(2.4B → 잔여 0.05B)와
  //     극단적 층 수 부풀리기(70층)를 잡는다. 공식 여유: E2B 2.774B−1.641B=1.133B, E4B 5.177B−4.525B=0.653B.
  //     kv-shared 층은 K/V 사영이 없어 body가 과대될 수 있는 최대치는 E2B 15.7M·E4B 47.2M(여유의 1.4%·7.2%).
  //  ③ body 추정을 만들 수 없으면(intermediate_size·vocab_size 부재) 정합을 확인할 수 없어 검증하지 않는다.
  //     body에 들어가는 vocab_size는 pinned 다섯 필드 밖이라 별도로 양의 안전 정수를 요구한다 — 독립 리뷰 R1(2026-09-06):
  //     -1은 truthy라 임베딩 항을 음수로 만들어 하한을 낮추고, 문자열 '262144'·소수 1.5는 산술 강제변환으로 유한한
  //     양수 body가 되어 수축된 체크포인트가 verified로 열렸다. Number.isFinite(body)만으로는 못 막는다.
  //  ④ 하한에 넣는 총 파라미터는 실제 checkpoint/evidence 출처여야 한다 — 독립 리뷰 R2(2026-09-06): 이름 추정
  //     (parameterSource 'model-name')은 checkpoint bytes도 safetensors 증거도 없는데 잔여 하한을 통과해 인증됐다.
  //     이름 추정은 일반 추정으로는 그대로 남기되, 예외적 GPU 차감의 인증에는 검증된 resolvedEvidence 또는
  //     양의 안전 정수 checkpoint bytes에서 역산한 uniform-checkpoint만 허용한다.
  // 실패는 throw가 아니라 미검증(false)이다 — guardedPleParamsB가 이 플래그 하나로 GPU 차감·전제·pleOffloadGB를
  // 모두 닫아 전체 가중치 상주로 계산한다(사용자 결정: 확인되지 않은 부분 상주는 일반 fit으로 표현하지 않는다).
  const pleProfiles = PLE_OFFLOAD_FAMILIES.has(modelType) ? PLE_VERIFIED_PROFILES[modelType] : undefined;
  const pinnedPle = pleParams && pleProfiles
    ? pleProfiles.find((p) =>
      layerCount === p.layerCount && c.hidden_size === p.hiddenSize && c.intermediate_size === p.intermediateSize &&
      c.vocab_size_per_layer_input === p.vocabSizePerLayerInput && c.hidden_size_per_layer_input === p.hiddenSizePerLayerInput)
    : !pleWellFormed && profile?.fields.pleParams ? profile : undefined; // Qwen4 n-gram 표 — 구조 값 전체가 이미 pinned config와 같다
  const pleBody = pinnedPle && plePosInt(c.vocab_size) ? checkpointSanityParams(c, layerCount) : null;
  const pleParamsProvenance = Boolean(resolvedEvidence) ||
    (parameterSource === 'uniform-checkpoint' && Number.isSafeInteger(totalSize) && totalSize > 0);
  const pleOffloadVerified = Boolean(
    pinnedPle && pleBody && pleParamsProvenance && totalParams && totalParams - pleParams >= pleBody
  );
  const fp4Scopes = [inner, raw, ...[inner, raw].flatMap((s) => [s.quantization, s.quantization_config])].filter(Boolean);
  const fp4Container = fp4Scopes.some((s) => String(s.quant_method || '').toLowerCase() === 'mxfp4') ? 'U8'
    : fp4Scopes.some((s) => String(s.expert_dtype || '').toLowerCase() === 'fp4') ? 'I8'
      : null;
  const nativeFp4Params = resolvedEvidence
    ? nativeFp4FromEvidence({
      container: fp4Container,
      safetensorsParameters: parameterEvidence?.safetensorsParameters,
      checkpointBytes: totalSize,
      extraBytes: ds?.engramParams ? (ds.engramParams * 1e9) / 32 : 0, // V4.1 Engram FP8 표의 E8M0 스케일(파라미터 수에 안 잡힌다)
    })
    : undefined;
  // GGUF 단계 파일 크기는 텐서 형상·형식에만 달려 있다 — 텐서 목록이 카탈로그 행의 ggufFileSource와 정확히 같은 체크포인트(공식 레포·
  // 미러·같은 형상의 파인튜닝)는 그 행의 공개 파일(ggufFiles)을 물려받는다: dtype별 수가 반올림 없이 같고, 형상을 정하는
  // config 값이 모두 같고, 출시 FP4 수도 같아야 한다(둘 다 없거나 같은 값). 하나라도 다르면 물려받지 않는다(그때는 공식만 — FP4면
  // 출시본 하한까지, 공개 파일이 없는 체크포인트와 같다). 같은 텐서 목록인 행이 여럿이면(Qwen3.6-27B · Qwen3.8-27B) 단계마다 큰 쪽을 쓴다.
  const evidenceParams = parameterEvidence?.safetensorsParameters;
  const sameCounts = (want) => evidenceParams && Object.keys(evidenceParams).length === Object.keys(want).length &&
    Object.entries(want).every(([dtype, n]) => evidenceParams[dtype] === n);
  // 형상 키는 파서가 계산에 쓰는 정규화 값으로 비교한다 — config가 head_dim·num_key_value_heads를 생략해도 계산 값이 같으면 같은 목록이다
  // (Codex R2: head_dim만 지운 Llama-3.2-1B 미러가 파일 크기를 잃었다). FP4가 아닌 행은 놓치는 쪽이 위험하다 — 그래서
  // tie_word_embeddings가 없으면 비교하지 않는다(기본값이 계열마다 다르고, 묶임 여부는 이미 dtype별 정확한 수가 가른다).
  const normalizedShape = { num_hidden_layers: layerCount, num_attention_heads: attnHeads, num_key_value_heads: kvHeads, head_dim: headDim };
  const sameShape = (want) => Object.entries(want).every(([k, v]) => {
    const got = k in normalizedShape ? normalizedShape[k] : (c[k] ?? raw[k]);
    return got === v || (k === 'tie_word_embeddings' && got === undefined && !nativeFp4Params);
  });
  const ggufTwins = MODELS.filter((m) => m.ggufFiles && m.ggufFileSource &&
    (m.nativeFp4Params || undefined) === (nativeFp4Params || undefined) &&
    sameCounts(m.ggufFileSource.parameters) && sameShape(m.ggufFileSource.config));
  // 카탈로그에 있는 공식 저장소면 그 행의 파일 그대로. 다른 체크포인트는 크기만 물려받는다 — 자기 파일이 아니라서 저장소 이름은 싣지 않는다
  const official = ggufTwins.find((m) => m.aliases?.some((a) => a.toLowerCase() === id.toLowerCase()));
  const ggufFiles = {};
  const ggufRamSplit = {}; // 층별 크기는 고른 파일을 따라간다
  for (const m of official ? [official] : ggufTwins) {
    for (const [tier, files] of Object.entries(m.ggufFiles)) {
      const into = (ggufFiles[tier] ??= {});
      for (const key of official ? ['counted', 'largest', 'smallest'] : ['counted', 'largest']) {
        if (!files[key] || files[key][1] <= (into[key]?.[1] ?? 0)) continue;
        into[key] = [official ? files[key][0] : null, ...files[key].slice(1)];
        (ggufRamSplit[tier] ??= {})[key] = m.ggufRamSplit?.[tier]?.[key];
      }
    }
  }
  // 출력층이 따로 있다고 분명히 적혀 있을 때만(기본값이 계열마다 다르다). 바깥과 text_config의 말이 다르면 묶인 것으로 본다
  const ties = [c.tie_word_embeddings, raw.tie_word_embeddings].filter((v) => v !== undefined);
  const separateOutput = ties.length > 0 && ties.every((v) => v === false);
  const quantAdjustRow = ggufTwins.find((m) => quantAdjust[m.name])?.name; // Mac(MLX) 크기 보정도 같은 텐서 목록이면 같다
  // 프롬프트를 읽을 때의 버퍼(promptBuffer)는 가중치가 아니라 구조의 성질이다 — 층·폭·헤드·색인 키가 같은 행(파인튜닝·미러)의 실측 직선을 쓴다
  const promptBuffer = MODELS.find((m) => m.promptBuffer && m.layerCount === layerCount && m.hiddenSize === c.hidden_size && m.attnHeads === attnHeads &&
    (m.indexerKeyDim || 0) === (profile?.fields.indexerKeyDim || 0) && m.compressedKv?.family === compressedKv?.family)?.promptBuffer;

  return {
    name: id.split('/').pop(),
    group: 'HuggingFace',
    custom: true,
    sourceId: id,
    parameterSource,
    tags: isMoe ? ['moe'] : ['dense'],
    // 텐서 목록이 카탈로그 행과 정확히 같으면 그 행의 수를 쓴다 — 이름으로 물을 때와 링크로 물을 때 답이 같다. 그 밖은 0.1B로 반올림
    totalParams: totalParams
      ? (ggufTwins.length ? Math.max(...ggufTwins.map((m) => m.totalParams)) : +totalParams.toFixed(1))
      : null,
    activeParams: null, // MoE 활성 파라미터는 config로 정확 산출 어려움 → 속도만 근사
    layerCount: layerCount * (profile?.fields.layerLoops || 1), // 반복 레이어: 바퀴마다 자기 KV — KV를 갖는 층 수
    ...(profile?.fields.layerLoops ? { layerLoops: profile.fields.layerLoops } : {}),
    fullAttnLayers: profile?.fields.fullAttnLayers ?? fullAttnLayers,
    globalAttnLayers,
    slidingAttnLayers,
    linearAttn,
    kvHeads,
    kvHeadDim: headDim,
    globalHeadDim: c.global_head_dim || undefined,
    attnHeads,
    hiddenSize: c.hidden_size,
    ...(Number.isSafeInteger(c.vocab_size) && c.vocab_size > 0 ? { vocabSize: c.vocab_size } : {}), // 계산 버퍼(computeBufferGB)
    ...(separateOutput ? { separateOutput } : {}),
    numExperts,
    expertsPerToken,
    experts: expertsFromConfig(c),
    mlaKvLoraRank,
    mlaRopeDim,
    compressedKv,
    engramParams: ds?.engramParams,
    nativeFp4Params,
    fp4ReleaseBytes: nativeFp4Params ? totalSize : undefined, // nativeFp4FromEvidence가 이 바이트로 등식을 확인했다
    ...(ggufTwins.length ? { ggufFiles, ggufRamSplit } : {}),
    ...(official?.ollama ? { ollama: official.ollama } : {}),
    ...(quantAdjustRow ? { quantAdjustRow } : {}),
    ...(profile?.fields.indexerKeyDim ? { indexerKeyDim: profile.fields.indexerKeyDim } : {}),
    ...(promptBuffer ? { promptBuffer } : {}),
    ...(profile?.fields.recurrentStateBytes ? { recurrentStateBytes: profile.fields.recurrentStateBytes } : {}),
    ...(profile?.fields.pleKind ? { pleKind: profile.fields.pleKind } : {}),
    mtpLayerCount,
    pleParams: pleParams ? +pleParams.toFixed(3) : undefined,
    pleOffloadVerified,
    maxContext: c.max_position_embeddings || 131072,
    // MLA가 우선 경로 → MLA 모델엔 sliding 필드 미설정(계산은 MLA 먼저 타지만 dead data 방지, correct-by-construction)
    slidingWindow: mlaKvLoraRank ? undefined : sliding || undefined,
    slidingPattern,
    benchmarks: null,
    desc: id,
  };
}

// ============================================================================
//  붙여넣은 Hugging Face 저장소 — 저장소를 붙이면 그 저장소에 실제로 있는 파일로 답한다
//  구조(층·헤드·창)는 원본 모델에서, 가중치는 고른 파일의 바이트에서 가져온다. 네트워크는 bin/hf-model.mjs와 웹 api/가 맡고,
//  여기에는 같은 목록이면 어디서나 같은 답이 나와야 하는 규칙만 둔다.
// ============================================================================
const HF_ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,95}\/[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const RUN_COMMAND = /^(?:ollama|llama-[a-z-]+|lms|hf|huggingface-cli|vllm|docker|mlx_(?:lm|vlm)(?:\.[a-z_]+)?)$/;
const hfError = (code, message) => Object.assign(new Error(message), { code }); // 화면 문구는 표면이 code로 고른다

const decoded = (part) => { try { return decodeURIComponent(part); } catch { return part; } };
// 본체가 아닌 safetensors(초안 · 어댑터 · 하위 폴더의 다른 모델)를 콕 집은 링크 — 본체의 답을 주지 않는다. 본체의 조각을 연 링크는 저장소와 같다.
const isWeights = (path) => /\.safetensors$/i.test(path);
const isHelperWeights = (path) => isWeights(path)
  && (path.includes('/') || wordsOf(path.replace(/\.safetensors$/i, '')).some((w) => HELPER_WORD.test(w)));
function readHfRef(value) {
  let text = value;
  let file = null;
  let folder = null;
  let revision = null;
  let released = false; // 원본 가중치 파일을 연 링크 — Q4_K_M 파일 이야기가 아니다
  const hosted = /^(?:https:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\/([^?#]*)/i.exec(text);
  if (hosted) {
    const parts = hosted[1].split('/').filter(Boolean).map(decoded);
    if (/^(?:datasets|spaces|models|docs|blog|papers|collections)$/i.test(parts[0] || '')) return null;
    if (/^(?:blob|resolve|raw|tree)$/.test(parts[2] || '')) {
      const path = parts.slice(4).join('/');
      if (parts[3] && parts[3] !== 'main') revision = parts[3];
      if (parts[2] === 'tree') folder = path; // 단계 이름의 폴더(…/tree/main/UD-Q4_K_XL)
      else if (/\.gguf$/i.test(path) || isHelperWeights(path)) file = path;
      else released = isWeights(path);
    }
    text = parts.slice(0, 2).join('/');
  }
  const m = /^([^:]+?)\/*(?::([A-Za-z0-9_-]+))?$/.exec(text);
  if (!m || !HF_ID.test(m[1]) || (!hosted && /\.gguf$/i.test(m[1]))) return null; // 'models/x.gguf'는 내 컴퓨터의 파일 경로다
  const tag = m[2] && !/^latest$/i.test(m[2]) ? m[2].toUpperCase() : null;
  return { id: m[1], tier: file || folder ? ggufNameParts(file || folder).tier : tag, file, ...(revision && { revision }), ...(released && { released }) };
}

// 붙여넣은 실행 명령 → { program, words }, 명령이 아니면 null. 따옴표로 묶은 말(프롬프트)은 한 낱말이라 그 안의 모델 이름이나 옵션을 명령으로 읽지 않는다.
const commandWords = (text) => [...text.matchAll(/(?:[^\s"']|"[^"]*"|'[^']*'|["'])+/g)].map(([w]) => w.replace(/"([^"]*)"|'([^']*)'/g, (_, a, b) => a ?? b)).filter((w) => w !== '\\'); // 줄 끝의 \
const splitOptions = (words) => words.flatMap((w) => { const m = /^(--?[a-z][\w-]*)=(.+)$/is.exec(w); return m ? [m[1], m[2]] : [w]; }); // --hf-repo=X
// 앞에 붙는 말(sudo · uv run · python -m)과 경로(./build/bin/…)는 떼고, llama.cpp 1.x의 'llama serve'는 llama-server다.
//   https://github.com/ggml-org/llama.cpp/blob/v1.2.0/app/llama.cpp#L66
const LLAMA_APP = { serve: 'llama-server', server: 'llama-server', cli: 'llama-cli', client: 'llama-cli', download: 'llama-cli', get: 'llama-cli', completion: 'llama-completion', bench: 'llama-bench' };
function takeProgram(words) {
  while (/^(?:sudo|nohup|time|uvx)$/.test(words[0])) words.shift();
  if (words[0] === 'uv' && words[1] === 'run') words.splice(0, 2);
  if (/^python3?$/.test(words[0]) && words[1] === '-m') words.splice(0, 2);
  const program = (words.shift() ?? '').replace(/^(?:~|\.{0,2}|[A-Za-z]:)[\\/](?:.*[\\/])?/, '').replace(/\.exe$/i, '');
  if (program === 'llama' && Object.hasOwn(LLAMA_APP, words[0] ?? '')) return LLAMA_APP[words.shift()];
  return program.startsWith('vllm.') ? 'vllm' : program;
}
function readCommand(input) {
  const words = commandWords(String(input ?? '').trim());
  const program = takeProgram(words);
  if (!words.length || !RUN_COMMAND.test(program)) return null;
  if (program === 'ollama') return { program, words }; // 뒤에 오는 말은 프롬프트다
  if (program !== 'docker' || words[0] === 'model') return { program, words: splitOptions(words) };
  const image = words.findIndex((w) => /^(?:docker\.io\/)?vllm\/vllm-/.test(w)); // docker run … vllm/vllm-openai … = 그 안에서 vllm serve. 다른 이미지는 무엇을 돌리는지 모른다
  return image < 0 ? { program, words: [] } : { program: 'vllm', words: ['serve', ...splitOptions(words.slice(image + 1))] };
}
const optionAt = (words, i) => (i > 0 && words[i - 1].startsWith('-') ? words[i - 1] : '');
const valueOf = ({ words }, pattern) => words.find((_, i) => pattern.test(optionAt(words, i)));

// 실행 명령에서 본체를 가리키는 옵션과, 다른 것(초안 · 토크나이저 · 어댑터 · 그림 인코더 · 음성 · 프롬프트)을 가리키는 옵션
const MODEL_OPTION = /^(?:-hf|-hfr|--hf-repo|-m|--model|--model-path)$/;
const OTHER_OPTION = /draft|specul|tokenizer|adapter|lora|mmproj|vocoder|prompt|^-(?:hfd|hfrd|hfv|hfrv|md|mv|mm|p|sys)$/i;
const OLLAMA_VALUE_OPTION = /^--(?:format|keepalive|dimensions)$/;
function commandModel(command) {
  const { program, words } = command;
  if (program === 'ollama') { // ollama run [옵션] 모델 [프롬프트]
    const own = words.filter((w, i) => !w.startsWith('-') && !OLLAMA_VALUE_OPTION.test(optionAt(words, i)));
    return /^(?:run|pull|show)$/.test(own[0]) ? own[1] : null;
  }
  const main = valueOf(command, /^mlx_/.test(program) ? /^--model$/ : MODEL_OPTION) /* mlx-lm의 -m은 답의 길이 */ ?? words.find((w, i) => !optionAt(words, i) && readHfRef(w)) ?? words.find((w, i) => !OTHER_OPTION.test(optionAt(words, i)) && readHfRef(w)); // 마지막 = 값이 없는 옵션 뒤
  const [, id, path] = /^([^/\\:]+\/[^/\\]+-GGUF)\/(.+\.gguf)$/i.exec(main ?? '') || []; // 저장소 이름 그대로 받아 둔 폴더의 파일
  if (id) return `https://huggingface.co/${id}/blob/main/${path}`;
  const ref = main && readHfRef(main);
  if (!ref) return /\.gguf$/i.test(main ?? '') ? main.split(/[\\/]/).pop() : null;
  const file = valueOf(command, /^(?:-hff|--hf-file|--include)$/) ?? (/^(?:hf|huggingface-cli)$/.test(program) ? words.find((w) => /\.gguf$/i.test(w)) : undefined);
  if (!file || ref.tier) return main;
  const tier = /[*?]/.test(file) && ggufNameParts(file.replace(/[*?]+/g, '-')).tier; // --include "*UD-Q4_K_M*"
  return tier ? `${ref.id}:${tier}` : /\.gguf$/i.test(file) && !/[*?]/.test(file) ? `https://huggingface.co/${ref.id}/blob/main/${file}` : main;
}
// 명령에 적힌 문맥 길이도 질문의 일부다 → { ctx } 또는 { wholeCtx } = 모델이 읽는 만큼 전부(true = 그렇게 적었다 · '--max-model-len' = 그 옵션이 없어서). 정하지 않았거나 "들어가는 만큼"(auto · -1)이면 {}
//   llama.cpp -c · --ctx-size, LM Studio --context-length: 0 = 모델의 문맥 전체. llama.cpp는 -c가 없으면 들어가게 줄여 주는데(--fit), 그것을 끄면 전체다.
//   vLLM --max-model-len(32k = 32,000 · 32K = 32,768): 없으면 전체 — 그만큼의 캐시가 들어가지 않으면 켜지지 않는다.
//   https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/kv_cache_planning.py#L132 · mlx-lm --max-kv-size = 캐시가 쥐는 토큰 수
const OFF = /^(?:off|0|false|disabled)$/;
function commandContext(command) {
  const vllm = command.program === 'vllm';
  const value = valueOf(command, vllm ? /^--max-model-len$/ : /^(?:-c|--ctx-size|--context-length|--context-size|--max-kv-size)$/);
  if (value === undefined) return vllm ? { wholeCtx: '--max-model-len' } : OFF.test(valueOf(command, /^--?fit$/)) ? { wholeCtx: true } : {};
  const [, n, unit = ''] = /^(\d+(?:\.\d+)?)([kKmM]?)$/.exec(value) || [];
  const ctx = Math.floor(Number(n ?? 0) * ({ k: 1000, K: 1024, m: 1e6, M: 1024 ** 2 }[unit] || 1));
  return ctx ? { ctx } : n && !vllm ? { wholeCtx: true } : {};
}
// 캐시의 정밀도 — llama.cpp는 K와 V를 따로 정한다(말하지 않은 쪽은 16비트라 큰 쪽으로 센다). 우리가 세지 않는 형식은 uncountedOption이 거른다
const CACHE_BITS = { f16: 16, bf16: 16, q8_0: 8, q4_0: 4, 16: 16, 8: 8, 4: 4 };
function commandCache(command) {
  const one = valueOf(command, /^--kv-bits$/); // mlx-lm
  const bits = one ? CACHE_BITS[one] : Math.max(...[/^(?:-ctk|--cache-type-k)$/, /^(?:-ctv|--cache-type-v)$/].map((o) => CACHE_BITS[valueOf(command, o) ?? 'f16']));
  return bits < 16 ? { kvBits: bits } : {};
}
// 대화 슬롯 → { count, shared }, 슬롯이 없는 프로그램이면 undefined. llama-server와 LM Studio는 정하지 않으면 넷을 열고 문맥 칸을 나눠 쓴다(kv_unified).
//   https://github.com/ggml-org/llama.cpp/blob/v1.2.0/tools/server/server.cpp#L153 · https://lmstudio.ai/docs/app/advanced/parallel-requests
function commandSlots(command) {
  const count = Number(valueOf(command, /^(?:-np|--parallel)$/) ?? -1);
  const has = (option) => command.words.some((w) => option.test(w));
  if (command.program === 'lms') return { count: count > 0 ? count : 4, shared: true };
  if (count > 0) return { count, shared: has(/^(?:-kvu|--kv-unified)$/) };
  return command.program === 'llama-server' ? { count: 4, shared: !has(/^(?:-no-kvu|--no-kv-unified)$/) } : undefined;
}
// 메모리를 바꾸는데 우리가 세지 않는 옵션 → '--dtype float32', 없으면 undefined. 말없이 버리면 다른 실행의 답이 된다. 2026-12-31에 세 프로그램의 옵션을 모두 읽고 골랐다:
//   llama.cpp v1.2.0 tools/server/README.md · vLLM v0.36.0 engine/arg_utils.py · mlx-lm bd0c171 generate.py · server.py. [옵션, 메모리를 바꾸는 값(없으면 어떤 값이든)]
const UNCOUNTED_OPTIONS = [
  [/^(?:-md|--model-draft|--spec-draft-model|--draft-model|-hfd|-hfrd|--hf-repo-draft|--spec-draft-hf|-sc|--speculative-config|--speculative-model|--spec-model)$/], // 초안 모델을 하나 더
  [/^--spec-type$/, (v) => /draft/.test(v)],
  [/^(?:-mm|--mmproj|-mmu|--mmproj-url|-mv|--model-vocoder|-hfv|-hfrv|--hf-repo-v|--lora|--lora-scaled|--lora-modules|--adapter-path)$/], // 크기를 모르는 파일
  [/^(?:-q|--quantization|--quantization-config|--hf-overrides)$/], // 올리면서 바꾼다
  [/^(?:--kv-cache-dtype|--kv-cache-memory-bytes|--num-gpu-blocks-override|--kv-unified-per-slot)$/],
  [/^(?:-fa|--flash-attn)$/, (v) => OFF.test(v)], // 어텐션 점수를 통째로 든다
  [/^(?:-ub|--ubatch-size)$/, (v) => !(v <= 512)],
  [/^(?:-ctk|-ctv|--cache-type-[kv]|--kv-bits)$/, (v) => !CACHE_BITS[v]],
  [/^--dtype$/, (v) => /^float(?:32)?$/.test(v)],
  [/^--(?:gpu|device)-memory-utilization$/, (v) => !(v >= 0.9)], // 카드의 일부만 쓴다(기본값 0.92 이상)
  [/^(?:-dp|--data-parallel-size|--nnodes)$/, (v) => v !== '1'],
];
const UNCOUNTED_SWITCHES = /^(?:--swa-full|--disable-sliding-window|--enable-lora)$/; // 값이 없는 옵션
// 모델의 일부를 카드 밖에 두는 옵션 — 카드에 전부 올리는 답을 주지 않는다. -ngl은 층 수를 알아야 하므로 assertCounted가 본다
const OFF_CARD_OPTIONS = [
  [/^(?:-ncmoe|--n-cpu-moe|-ncffn|--n-cpu-ffn|--cpu-offload-gb)$/, (v) => !(v <= 0)], [/^(?:-ot|--override-tensor|--cpu-offload-params|--rpc)$/], [/^(?:-dev|--device)$/, (v) => /^(?:none|cpu)$/.test(v)],
  [/^--gpu$/, (v) => !(v >= 1 || /^(?:max|auto)$/.test(v))], // LM Studio: 카드에 올리는 비율
];
const OFF_CARD_SWITCHES = /^(?:-cmoe|--cpu-moe|-nkvo|--no-kv-offload)$/;
function findOption({ words }, options, switches) {
  const at = words.findIndex((w, i) => switches.test(w) || (i + 1 < words.length && options.some(([option, changes]) => option.test(w) && (!changes || changes(words[i + 1])))));
  return at < 0 ? undefined : switches.test(words[at]) ? words[at] : `${words[at]} ${words[at + 1]}`;
}
const OLLAMA_PAGE = /^(?:(?:https:\/\/)?(?:www\.)?ollama\.com\/|registry\.ollama\.ai\/)?(?:library\/)?/i;
// 모델 카드에서 복사한 실행 명령(ollama run … · llama-server -hf … · vllm serve …)이면 모델을 가리키는 낱말만, 아니면 입력 그대로.
export function modelArgument(input) {
  const command = readCommand(input);
  return (command ? commandModel(command) ?? '' : String(input ?? '').trim()).replace(OLLAMA_PAGE, '');
}

// 주소·명령·'org/model:Q4_K_M' → { id, tier, file }. Hugging Face 모델 저장소가 아니면 null.
export function parseHfRef(input) {
  return readHfRef(modelArgument(input));
}

// 우리 단계표의 이름으로 — GGUF 배포자는 16비트를 F16 · BF16이라고 적는다
export const standardTier = (tier) => (/^B?F16$/i.test(tier) ? 'FP16' : String(tier).toUpperCase());

// 사용자가 모델 칸에 넣은 것 → { name, tier, ref }. 저장소 링크면 ref가 있고, 내려받은 파일 이름(X-Q4_K_M.gguf)과 Ollama 꼬리표(x:8b-instruct-q4_K_M)에서는
// 우리가 계산하는 단계일 때만 떼어 낸다 — 모르는 형식(…-FP8)은 이름에 남겨 다른 크기로 답하지 않는다.
// released = 원본 가중치를 그대로 쓰는 질문(vllm serve … · mlx_lm.… · 원본의 safetensors 파일 링크) — 단계를 말하지 않아도 Q4_K_M이 아니다.
// ollama = Ollama의 이름(ollama run … · ollama.com 주소 · x:꼬리표) — 가장 많이 받는 파일이 아니라 Ollama가 내려받는 파일의 이야기다(ollamaFile). 이때 '이름/모델'은 Hugging Face 저장소가 아니다. dockerHub = Docker Hub의 모델(docker model run ai/…).
// 명령이면 그 명령의 조건도 온다: ctx | wholeCtx 문맥 길이 · kvBits 캐시의 정밀도 · slots 대화 슬롯(model.chatSlots로 넘긴다) · prefillStep MLX가 프롬프트를 읽는 묶음 ·
//   cards vLLM이 쓰는 카드 수 · encoder 저장소의 이미지 인코더도 올린다 · ggufOnly GGUF만 연다 · uncounted 우리가 세지 않는 옵션 · offCard | cardLayers 카드 밖에 두는 몫.
//   답하기 전에 assertCounted로 확인한다.
export function readModelInput(input) {
  const text = String(input ?? '').trim();
  const command = readCommand(text);
  const program = command?.program ?? '';
  const name = modelArgument(text);
  const ollama = (program === 'ollama' || /^(?:https:\/\/)?(?:www\.)?ollama\.com\//i.test(text) || /^[a-z0-9][\w.-]*:[\w.-]+$/i.test(name)) && !/^(?:https:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\//i.test(name);
  const dockerHub = program === 'docker' && !/^(?:https:\/\/)?(?:www\.)?(?:huggingface\.co|hf\.co)\//i.test(name);
  const ref = ollama || dockerHub ? null : parseHfRef(text);
  const runsGguf = Boolean(ref) && /^(?:ollama|docker|llama-)/.test(program);
  const withEncoder = runsGguf && !/^llama-(?!server$|cli$|mtmd-cli$)/.test(program) && !command.words.some((w) => /^--no-mmproj/.test(w));
  const options = program === 'ollama' ? null : command;
  const only = (values) => Object.fromEntries(Object.entries(values).filter(([, v]) => v !== undefined));
  const count = (option) => { const n = Number(valueOf(command, option)); return Number.isInteger(n) && n >= 0 ? n : undefined; };
  const parallel = (option) => count(option) ?? 1;
  const extra = {
    ...(options && { ...commandContext(options), ...commandCache(options), ...only({
      slots: commandSlots(options), prefillStep: count(/^--prefill-step-size$/) || undefined, cardLayers: count(/^(?:-ngl|--gpu-layers|--n-gpu-layers)$/),
      uncounted: findOption(options, UNCOUNTED_OPTIONS, UNCOUNTED_SWITCHES), offCard: findOption(options, OFF_CARD_OPTIONS, OFF_CARD_SWITCHES),
    }) }), ...(ollama && name && { ollama }), ...(dockerHub && name && { dockerHub }),
    ...(program === 'vllm' && { cards: parallel(/^(?:-tp|--tensor-parallel-size)$/) * parallel(/^(?:-pp|--pipeline-parallel-size)$/) }),
    ...(runsGguf && { ggufOnly: true }), ...(withEncoder && { encoder: true }),
  };
  if (ref) return { name: ref.file && !/\.gguf$/i.test(ref.file) ? `${ref.id}/${ref.file}` : ref.id, tier: ref.tier, ref, ...extra, ...((ref.released || /^(?:vllm|mlx_)/.test(program)) && !ref.tier && { released: true }) }; // 보조 파일의 주소는 이름으로도 찾지 않는다
  const { stem, tier } = ggufNameParts(/\.gguf$/i.test(name) ? name : name.replaceAll('/', ' '));
  const known = stem && tier && GPU_QUANTS.some((q) => q.tier === standardTier(tier));
  return { ...(known ? { name: stem, tier: standardTier(tier) } : { name, tier: null }), ref: null, ...extra };
}
// 그 질문을 이 장비에서 셀 수 있나 — 없으면 까닭을 던진다. model = 답할 모델(목록의 행 또는 modelFromHfRepo). 저장소를 읽기 전이면 없이 부르고, 읽은 뒤 한 번 더 부른다.
export function assertCounted(asked, deviceOrRam, model = null) {
  const device = toDevice(deviceOrRam);
  if (asked.uncounted) throw hfError('uncounted_option', `${asked.uncounted} changes how much memory this command needs, and that is not calculated here — leave it out to get the answer for the rest`);
  const elsewhere = asked.ollama && asked.name.includes('/') ? "on Ollama is somebody's own upload" : asked.dockerHub ? 'on Docker Hub is a build of its own' : null;
  if (elsewhere) throw hfError('unknown_file', `"${asked.name}" ${elsewhere}, and we do not know which file it holds — name the model itself, a tag of Ollama's library ("ollama run gpt-oss:20b") or a Hugging Face repository`);
  const off = asked.offCard ?? (model && asked.cardLayers < fileLayers(model) ? `-ngl ${asked.cardLayers}` : undefined);
  if (off && device.type === 'gpu' && !device.unifiedMemory) { // 통합 메모리는 어디에 두든 같은 메모리다
    throw hfError('off_card', `${off} keeps part of the model off the card, and an answer for a command is for the whole model on the card — leave it out; for a mixture-of-experts model, --system-ram <GB> then answers for card and RAM together`);
  }
  if (asked.ggufOnly && model && !model.builds) {
    const file = model.ggufFiles?.Q4_K_M?.counted[0];
    throw hfError('no_gguf', `${asked.ref.id} holds the original weights, and this command only opens GGUF files: name a repository that has them${file ? `, e.g. hf.co/${file}` : ''}`);
  }
  const have = device.type === 'gpu' ? device.gpuCount || 1 : 1;
  if (asked.cards && asked.cards !== have) {
    const cards = (n) => `${n} card${n === 1 ? '' : 's'}`;
    throw hfError('other_cards', `this vLLM command uses ${cards(asked.cards)}, not ${have}: ${asked.cards > have ? `ask about ${asked.cards} of them` : `add --tensor-parallel-size ${have} to the command, or ask about ${cards(asked.cards)}`}`);
  }
  if (asked.cards > 1 && device.mixedCards) throw hfError('mixed_cards', 'vLLM gives every card the same share, so different cards together are not calculated — ask about identical cards');
}

// 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf' → 줄기 · 단계 · 조각 번호
const GGUF_TIER = /(?:^|[-._])((?:UD-)?(?:(?:I?Q|TQ)\d(?:_(?:[A-Z]{1,3}|\d))*|BF16|FP?16|F32|FP8|MXFP4(?:_MOE)?|NVFP4|\d+(?:\.\d+)?bpw))(?=$|[-._])/gi;
function ggufNameParts(file) {
  const [, name, part, parts] = /^(.*?)(?:-(\d{5})-of-(\d{5}))?(?:\.gguf)?$/is.exec(file.split('/').pop());
  const hit = [...name.matchAll(GGUF_TIER)].pop();
  return {
    stem: hit ? name.slice(0, hit.index) + name.slice(hit.index + hit[0].length) : name,
    tier: hit ? hit[1].toUpperCase() : null, part: Number(part || 1), parts: Number(parts || 1),
  };
}

const fileList = (siblings) => (Array.isArray(siblings) ? siblings : [])
  .filter((f) => typeof f?.rfilename === 'string' && Number.isSafeInteger(f.size) && f.size > 0);

// 루트의 safetensors 합. 조각 묶음(model-00001-of-000NN)에 빠진 조각이 있거나 묶음이 둘 이상이면 null — 반쪽 크기로 답하지 않는다.
export function safetensorsBytes(siblings) {
  const files = fileList(siblings).filter((f) => /^[^/]+\.safetensors$/i.test(f.rfilename) && !/^consolidated/i.test(f.rfilename)); // consolidated = 같은 가중치의 다른 묶음
  const sets = new Map();
  for (const f of files) {
    const m = /^(.*)-(\d{5})-of-(\d{5})\.safetensors$/i.exec(f.rfilename);
    if (m) sets.set(`${m[1]}/${m[3]}`, (sets.get(`${m[1]}/${m[3]}`) || new Set()).add(Number(m[2])));
  }
  if (sets.size > 1 || [...sets].some(([key, seen]) => seen.size !== Number(key.split('/').pop()))) return null;
  const sum = files.reduce((acc, f) => acc + f.size, 0);
  return Number.isSafeInteger(sum) && sum > 0 ? sum : null;
}

// 본체가 아닌 파일의 이름 낱말(이미지 인코더·초안 모델·LoRA·보정 행렬) — 저장소 이름에도 있으면 그 저장소에서는 본체다.
const HELPER_WORD = /^(?:mmproj|mtp|nextn|dflash\d*|dfly|dspark\d*|eagle\d*|medusa|draft|drafter|imatrix|ngram|engram|ple|lora|adapter|projector|vocoder)$/;
const wordsOf = (text) => text.toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
const lettersOf = (text) => wordsOf(text).join('');

// 낱말 표(n-gram · Engram)만 따로 올린 파일 — 모든 단계가 이 파일 하나를 같이 쓴다. 여럿이면 가장 작은 것(그것으로 돌아가면 돌아가는 것이다).
const sharedTable = (list, repoWords) => list
  .filter((f) => /\.gguf$/i.test(f.rfilename) && wordsOf(f.rfilename).some((w) => /^(?:ngram|engram)$/.test(w) && !repoWords.has(w)))
  .sort((a, b) => a.size - b.size)[0];

// file: 링크가 콕 집은 파일 — 여러 모델을 모아 둔 저장소에서는 그 파일의 묶음만 본다
function ggufFilesOf(repo, list, file) {
  const repoWords = new Set(wordsOf(repo));
  const table = sharedTable(list, repoWords);
  const wanted = file ? lettersOf(ggufNameParts(file).stem) : null;
  const folderOf = (path) => path.slice(0, path.lastIndexOf('/') + 1);
  const target = lettersOf(repo.replace(/[-._]?gguf$/i, ''));
  const sets = new Map();
  const unnamed = []; // 이름에 단계가 없는 본체(3진수 판 loyal-6gb.gguf)
  const ggufs = list.filter((f) => /\.gguf$/i.test(f.rfilename));
  const helpers = new Map(ggufs.map((f) => [f, wordsOf(f.rfilename.replace(/\.gguf$/i, '')).filter((w) => HELPER_WORD.test(w) && !repoWords.has(w))]));
  // 'mtp'가 든 이름은 둘 중 하나다: 따로 뗀 초안(한두 층)이거나, 초안 층까지 담은 본체(X-Q4_K_M-MTP.gguf). 조각을 합친 크기로 가른다.
  const setOf = (f) => { const p = ggufNameParts(f.rfilename); return [folderOf(f.rfilename), p.stem, p.tier].join('|'); };
  const sums = new Map();
  for (const f of ggufs) sums.set(setOf(f), (sums.get(setOf(f)) || 0) + f.size);
  const bodies = ggufs.filter((f) => !helpers.get(f).length).map((f) => sums.get(setOf(f)));
  const body = bodies.length ? Math.min(...bodies) / 2 : Math.max(0, ...sums.values()) / 8;
  const isHelper = (f) => helpers.get(f).length > 0 && !(helpers.get(f).every((w) => /^(?:mtp|nextn)$/.test(w)) && sums.get(setOf(f)) >= body);
  for (const f of ggufs) {
    if (isHelper(f)) continue;
    const { rfilename, size } = f;
    const p = ggufNameParts(rfilename);
    if (!p.tier) {
      if (p.parts === 1 && (!file || file === rfilename)) unnamed.push({ tier: p.stem, bytes: size + (table?.size || 0), names: [rfilename] });
      continue;
    }
    if (wanted !== null && (lettersOf(p.stem) !== wanted || (p.tier === ggufNameParts(file).tier && folderOf(rfilename) !== folderOf(file)))) continue;
    const key = [folderOf(rfilename), lettersOf(p.stem), p.tier, p.parts].join('|'); // 다른 폴더의 조각은 다른 벌이다
    if (!sets.has(key)) sets.set(key, { stem: lettersOf(p.stem), words: wordsOf(p.stem), tier: p.tier, parts: p.parts, files: new Map() });
    sets.get(key).files.set(p.part, { rfilename, size });
  }
  const whole = [...sets.values()].filter((s) => s.files.size === s.parts || (table && s.parts > 1 && s.files.size === s.parts - 1 && !s.files.has(s.parts)));
  const stems = new Set(whole.map((s) => s.stem));
  // 저장소 이름과 앞부분이 같거나 낱말이 거의 다 들어 있는 줄기만 — 여러 모델을 모아 둔 저장소에서 아무거나 고르지 않는다
  const shared = (stem) => { let n = 0; while (n < stem.length && stem[n] === target[n]) n += 1; return n; };
  const named = (words) => words.length > 0 && words.filter((w) => repoWords.has(w)).length >= words.length * 0.8;
  const related = (s) => stems.size === 1 || shared(s.stem) >= Math.min(8, s.stem.length, target.length) || named(s.words);
  const sizeOf = (s) => [...s.files.values()].reduce((a, f) => a + f.size, 0);
  const files = {};
  // 같은 단계가 둘이면 저장소 이름과 똑같은 줄기, 그다음 큰 파일(작게 세지 않는다)
  for (const s of whole.filter(related).sort((a, b) => (b.stem === target) - (a.stem === target) || sizeOf(b) - sizeOf(a))) {
    if (files[s.tier]) continue;
    const parts = [...s.files].sort((a, b) => a[0] - b[0]).map(([, f]) => f);
    files[s.tier] = { bytes: sizeOf(s) + (table?.size || 0), names: parts.map((f) => f.rfilename), ...(table && { tableBytes: table.size }) };
  }
  // 그런 파일이 하나뿐일 때만 그것이 본체다. 몇 비트인지 모르므로(anyBits) 원본과 견줄 때는 파라미터 수를 본다.
  if (!Object.keys(files).length && unnamed.length === 1) {
    const [{ tier, bytes, names }] = unnamed;
    files[tier] = { bytes, names, anyBits: true, ...(table && { tableBytes: table.size }) };
  }
  return files;
}

// 저장소의 이미지 인코더(mmproj) — llama.cpp의 -hf와 Ollama가 본체와 함께 받는다. 본체와 같은 폴더(또는 그 위)에 있고 이름의 비트 수가 가장 가까운 것, 같으면 앞에 있는 것:
//   https://github.com/ggml-org/llama.cpp/blob/v1.2.0/common/download.cpp#L637 (find_best_sibling)
const encodersOf = (list) => list.filter((f) => /\.gguf$/.test(f.rfilename) && f.rfilename.includes('mmproj')).map((f) => ({ name: f.rfilename, bytes: f.size }));
function encoderFor(encoders, modelFile) {
  const folder = (path) => path.slice(0, path.lastIndexOf('/') + 1);
  const bits = (path) => Number(/\d+/.exec(ggufNameParts(path).tier ?? '')?.[0] ?? 0);
  const distance = (e) => Math.abs(bits(e.name) - bits(modelFile));
  return encoders.filter((e) => folder(modelFile).startsWith(folder(e.name)))
    .reduce((best, e) => (!best || folder(e.name).length > folder(best.name).length || (folder(e.name) === folder(best.name) && distance(e) < distance(best)) ? e : best), undefined);
}

// 양자화한 safetensors 저장소의 단계 이름 — 저장소 이름에 적힌 것, 없으면 config의 비트 수·방식
function safetensorsTier(repo, q) {
  const named = [...repo.matchAll(/(?:^|[-_.])(MXFP4(?:-Q\d)?|NVFP4|FP8|INT[48]|AWQ|GPTQ|\d(?:\.\d+)?-?bit)(?=$|[-_.])/gi)].pop()?.[1];
  if (named) return /bit$/i.test(named) ? `${parseFloat(named)}-bit` : named.toUpperCase();
  return q.bits ? `${q.bits}-bit` : String(q.quant_method || 'quantized').toUpperCase();
}

// 저장소 목록(HF API의 metadata) → { kind: 'gguf' | 'mlx' | 'safetensors', baseId, files: { 단계: { bytes, names } } }.
// 양자화 저장소가 아니면(원본 가중치) null. config는 safetensors 저장소에만 필요하다. gguf: 링크가 GGUF 단계·파일(file)을 콕 집었다.
export function hfBuilds(metadata, config, { gguf = false, file = null } = {}) {
  const repo = String(metadata?.id || '').split('/').pop();
  const list = fileList(metadata?.siblings);
  const relation = (kinds) => [...new Set((metadata?.tags || []).map((t) => new RegExp(`^base_model:(?:${kinds}):(.+)$`).exec(t)?.[1]).filter(Boolean))];
  const only = (ids) => (ids.length === 1 && HF_ID.test(ids[0]) ? ids[0] : null); // 원본이 둘 이상(병합)이면 구조를 고를 수 없다
  const tagged = (metadata?.tags || []).some((t) => t.startsWith('base_model:'));
  const weights = list.some((f) => /^[^/]+\.safetensors$/i.test(f.rfilename));
  if (list.some((f) => /\.gguf$/i.test(f.rfilename)) && (gguf || !weights || wordsOf(repo).includes('gguf'))) {
    const files = ggufFilesOf(repo, list, file);
    const encoders = encodersOf(list);
    if (Object.keys(files).length || !weights) return { kind: 'gguf', baseId: only(relation('quantized|finetune|adapter')), tagged, files, paramCount: metadata?.gguf?.total ?? null, ...(encoders.length && { encoders }) };
  }
  const text = config?.text_config || config;
  const q = config?.quantization || config?.quantization_config || text?.quantization_config;
  // 같은 조직이 원본 옆에 올린 정밀도 판(zai-org/GLM-5.4-FP8)에는 태그가 없다 — 그 원본이 목록에 있을 때만 구조로 쓴다
  const official = String(metadata?.id || '').replace(/[-_.](?:FP8|INT[48]|NVFP4|MXFP[48]|AWQ|GPTQ)$/i, '');
  const baseId = only(relation('quantized')) ?? (!tagged && official !== metadata?.id && catalogRowOf(official) ? official : null);
  const mlx = Boolean(config?.quantization);
  if (!q || !(baseId || mlx)) return null; // 원본이 처음부터 양자화 형식인 출시본(gpt-oss·GLM FP8)은 보통 모델로 읽는다
  const bytes = safetensorsBytes(list);
  return {
    kind: mlx ? 'mlx' : 'safetensors', baseId, tagged,
    files: bytes ? { [safetensorsTier(repo, q)]: { bytes, names: [] } } : {},
    shape: { layers: text.num_hidden_layers, hidden: text.hidden_size },
  };
}

// 단계 고르기 — 말이 없으면 Q4_K_M(Ollama·llama.cpp -hf의 기본값), 그 이름이 없고 UD- 판만 있으면 그것, 그것도 없으면 4비트에 가장 가까운 큰 파일.
const tierBits = (tier) => Number(/^(?:UD-)?(?:F|BF|FP)(\d+)$/.exec(tier)?.[1] || /^([\d.]+)(?:BPW|-bit)$/.exec(tier)?.[1] || /(\d)/.exec(tier)?.[1] || 4);
export function pickHfBuild(files, want) {
  const names = Object.keys(files);
  const has = (tier) => names.find((n) => n.toUpperCase() === tier);
  if (want == null || want === '') {
    const rank = (t) => [Math.abs(tierBits(t) - 4), /^(?:UD-)?Q4_K/.test(t) ? 0 : 1, -files[t].bytes];
    return has('Q4_K_M') || has('UD-Q4_K_M') || names.sort((a, b) => { const [x, y] = [rank(a), rank(b)]; return x[0] - y[0] || x[1] - y[1] || x[2] - y[2]; })[0] || null;
  }
  const w = String(want).toUpperCase();
  const bits = /^(\d+(?:\.\d+)?)(?:-?BITS?)?$/.exec(w);
  if (bits) return has(`${bits[1]}-BIT`) || null;
  if (w === 'FP16' || w === 'F16') return has('F16') || has('BF16') || has('FP16') || null;
  return has(w) || has(`UD-${w}`) || null;
}

// 파일에 담긴 층의 수 — layerCount는 같은 층을 여러 번 도는 모델(Nanbeige · Inkling)에서 도는 횟수만큼 센 값이다
export const fileLayers = (model) => model.ggufFileSource?.config?.num_hidden_layers || model.layerCount / (model.layerLoops || 1);
const fileBpw = (model, tier) => (model.builds.files[tier].bytes * 8) / (model.totalParams * 1e9);
// 이 정밀도가 가리키는 저장소 파일 — 표준 단계의 bpw, 맥의 정수 비트, 또는 hfBuildFor가 준 파일 자신의 bpw
function buildOf(model, bits) {
  const files = model?.builds?.files;
  if (!files) return null;
  const q = GPU_QUANTS.find((x) => x.bpw === bits);
  const tier = q ? pickHfBuild(files, q.tier)
    : Object.keys(files).find((t) => fileBpw(model, t) === bits) ?? (Number.isInteger(bits) ? pickHfBuild(files, bits) : null);
  return tier ? files[tier] : null;
}

// 'ollama run <이름>'이 받는 파일로 센 같은 모델 → { model, tier, label }. tier = 말한 단계(없으면 null = 그 이름의 기본 파일).
// 이미지 인코더와 초안 모델은 사진을 주지 않아도 본체와 함께 카드에 올라간다(--mmproj · --spec-draft-model) → model.alsoLoaded
//   https://github.com/ollama/ollama/blob/v0.40.26/llm/llama_server.go#L824 (appendMMProjArgs · appendDraftArgs)
// 그 단계로 받는 파일의 크기를 모르면 tier가 null — 이름으로 물은 답(가장 많이 받는 파일)을 쓰되 그렇게 밝힌다. Ollama 목록에 없는 모델이면 null.
export function ollamaFile(model, tier = null) {
  const own = model.ollama;
  if (!own) return null;
  const also = [['image encoder', own.encoder], ['draft model', own.draft]].flatMap(([what, bytes]) => (bytes ? [{ what, bytes }] : []));
  const loaded = (m) => (also.length ? { ...m, alsoLoaded: also } : m);
  const same = (t) => t === own.tier || t === own.format || (model.nativeFp4Params && t !== 'FP16' && GPU_QUANTS.some((q) => q.tier === t)); // 4비트로 출시된 모델은 어느 단계로 불러도 그 파일이다
  if (tier && !same(tier)) return { model: loaded(model), tier: null, label: null };
  const { counted, smallest } = model.ggufFiles?.[own.tier] || {};
  const less = [smallest, counted].find((f) => f && f[0] !== own.file[0] && f[1] < own.file[1] * 0.99);
  const only = countedAs(model, own.tier, own.file, own.split);
  if (less) only.ggufFiles[own.tier].smallest = less;
  return { model: loaded(only), tier: own.tier, label: own.format ?? own.tier };
}
// 원본 가중치를 그대로 올리는 실행으로 센 같은 모델 — 출시 파일의 크기 그대로이고, llama.cpp처럼 카드 밖에 두는 표가 없다.
// totalSize = 저장소에서 읽은 크기. 없으면 행의 releasedBytes · fp4ReleaseBytes, 그것도 없으면 출시 형식별 파라미터 수에서 센다(공식 저장소 52개와 0.5% 안에서 같다, 2026-12-31).
// mac: mlx-lm은 4비트 출시본(MXFP4 · NVFP4)만 그대로 올리고 나머지는 16비트로 푼다 → 4비트가 아니면 null(16비트로 센다).
//   https://github.com/ml-explore/mlx-lm/blob/bd0c171d51c5791b9640688ae23b915cf3fdf4b5/mlx_lm/utils.py
const RELEASED_BYTES = { F32: 4, F8_E4M3: 1, I64: 8 }; // 그 밖은 BF16
export function releasedWeights(model, { totalSize = null, mac = false } = {}) {
  const params = model.totalParams * 1e9;
  const fp4 = (model.nativeFp4Params || 0) * 1e9;
  const counts = Object.entries(model.ggufFileSource?.parameters || {});
  const bytes = totalSize || model.releasedBytes || model.fp4ReleaseBytes || Math.round(fp4 ? (fp4 * FP4_STORAGE_BPW) / 8 + (params - fp4) * 2
    : counts.length ? counts.reduce((sum, [type, n]) => sum + n * (RELEASED_BYTES[type] || 2), 0) : params * 2);
  const tier = bytes < params * 0.85 ? 'FP4' : bytes < params * 1.5 ? 'FP8' : 'FP16';
  if (mac && tier !== 'FP4') return null;
  return { ...model, pleOffloadVerified: false, builds: { kind: mac ? 'mlx' : 'safetensors', baseId: model.sourceId ?? model.aliases?.[0], files: { [tier]: { bytes, names: [] } } } };
}
// 이 컴퓨터에 받아 둔 파일로 센 같은 모델(fitllm scan). 그 모델의 그 단계일 수 없는 크기면 null — 클라우드에서 도는 모델의 빈 껍데기, 이름만 같은 다른 모델.
// Ollama가 알려 주는 크기에는 이미지 인코더와 초안 모델이 들어 있다 — 함께 올라가므로 그대로 센다.
export function installedFile(model, tier, bytes, kind = 'gguf') {
  if (!(bytes > 0) || !plausibleFile(tier, bytes, model.totalParams * 1e9, (model.pleParams || 0) * 1e9, nativeFp4ParamsB(model) > 0)) return null;
  const own = model.ollama;
  const facts = listedFacts(model, bytes) ?? (own && Math.abs(bytes - own.file[1] - (own.encoder || 0) - (own.draft || 0)) < 1e6 ? listedFacts(model, own.file[1]) : undefined);
  return { ...model, ...(kind !== 'gguf' && { pleOffloadVerified: false }), builds: { kind, baseId: model.aliases?.[0], files: { [tier]: { bytes, names: [], ...(kind === 'gguf' && facts) } } } }; // 카드 밖에 두는 표는 llama.cpp의 것이다
}

// 이 장비에서 카드 밖(호스트 메모리)에 놓이는 표의 텐서 이름. 없으면 null — 있으면 그 크기를 읽어 files[단계].tableBytes에 넣어 준다(fetchTableBytes).
export function hostTableTensor(model, device) {
  return pleDeductionApplies(toDevice(device)) && guardedPleParamsB(model) ? 'per_layer_token_embd.weight' : null;
}

// 저장소에서 이 장비로 돌릴 파일 하나 → { tier, bytes, weightBpw, encoder }. weightBpw를 simulate에 그대로 넘긴다. encoder { name, bytes } = 그 파일과 함께 받는 이미지 인코더(없으면 undefined) — 세려면 withEncoder.
export function hfBuildFor(model, want, deviceOrRam) {
  const { kind, files, baseId } = model.builds;
  const device = toDevice(deviceOrRam);
  const mac = device.type !== 'gpu';
  if (kind === 'mlx' && !mac) throw hfError('mac_only', `${model.sourceId} is an MLX build, which runs on Macs. For a graphics card, use a GGUF repository or the original model ${baseId}.`);
  if (kind === 'safetensors' && mac) throw hfError('card_only', `${model.sourceId} is built for graphics cards (vLLM, SGLang). For a Mac, use an MLX or GGUF repository, or the original model ${baseId}.`);
  const tier = pickHfBuild(files, want);
  if (!tier) {
    const names = Object.keys(files).sort((a, b) => files[b].bytes - files[a].bytes);
    throw hfError('no_such_file', `no ${want || 'Q4_K_M'} file in ${model.sourceId} — it has: ${names.join(', ')}`);
  }
  const standard = GPU_QUANTS.find((x) => pickHfBuild(files, x.tier) === tier);
  if (hostTableTensor(model, device) && !(files[tier].tableBytes < files[tier].bytes) && !standard) {
    throw hfError('table_size_unknown', `${tier} of ${model.sourceId} holds a lookup table that stays outside the card, and its size could not be read from the file`);
  }
  return { tier, bytes: files[tier].bytes, weightBpw: standard ? standard.bpw : fileBpw(model, tier), encoder: model.builds.encoders && encoderFor(model.builds.encoders, files[tier].names[0] ?? '') };
}

// 원본과 맞는 파일인가 — 단계 이름의 비트 수로 본 크기. 이름만 같은 다른 모델(가지치기·초안)을 원본 구조로 계산하지 않는다.
// 낱말 표(table = 표의 파라미터 수)는 본체보다 높은 비트로 두는 배포자가 많아 16비트까지 인정한다.
function plausibleFile(tier, bytes, params, table, fp4) {
  const nominal = tierBits(tier);
  const low = 0.8 * (fp4 ? Math.min(nominal, 4) : nominal);
  const high = 1.5 * (nominal + 2);
  return bytes * 8 >= low * (params - table) + Math.min(low, 3.2) * table && bytes * 8 <= high * (params - table) + Math.max(high, 16.5) * table;
}

// 목록이 머리글까지 읽어 둔 바로 그 파일이면 카드 밖에 놓이는 두 표와 층별 크기를 안다 — 이름으로 물은 답과 같아진다. 모르는 파일이면 undefined.
function listedFacts(origin, bytes, repo) {
  const known = Object.entries(origin.ggufFiles || {}).flatMap(([tier, files]) => Object.entries(files).map(([kind, file]) => ({ file, split: origin.ggufRamSplit?.[tier]?.[kind] })));
  if (origin.ollama) known.push(origin.ollama);
  const hit = known.find(({ file }) => file[1] === bytes && (!repo || file[0] === repo));
  return hit && { inputTableBytes: hit.file[2] || 0, ...(hit.file[3] && { tableBytes: hit.file[3] }), ...(hit.split && { ramSplit: hit.split }) };
}

// 읽어 온 저장소(bin/hf-model.mjs fetchHfModel의 결과) → 엔진 모델. 양자화 저장소면 원본 구조에 파일 크기(builds)를 붙인다.
export function modelFromHfRepo({ id, config, totalSize, parameterEvidence, builds, base }) {
  if (!builds) return parseHfConfig(id, config, totalSize, parameterEvidence ?? undefined);
  if (!builds.baseId) throw hfError('no_base_model', `${id} does not name one original model (base_model), so its layer structure is unknown`);
  if (!Object.keys(builds.files).length) throw hfError('no_main_file', `${id} has no complete model file that can be told apart by its name — paste the link of the .gguf file you want`);
  const own = builds.declared; // GGUF 파일이 스스로 적은 구조 — null이면 못 읽은 것
  if (own?.complete && own.lacks.length) throw hfError('other_runtime', `${id} holds a file made for another program: its header lacks ${own.lacks[0]}, and the official llama.cpp refuses to open it without that`);
  const origin = catalogRowOf(builds.baseId)
    || (base && parseHfConfig(base.id, base.config, base.totalSize, base.parameterEvidence ?? undefined));
  if (!origin?.totalParams) throw hfError('base_model_unread', `the original model ${builds.baseId} could not be read`);
  const params = origin.totalParams * 1e9;
  const source = origin.ggufFileSource?.config;
  const hidden = origin.hiddenSize || source?.hidden_size;
  const vocab = origin.vocabSize || source?.vocab_size;
  const fp4 = nativeFp4ParamsB(origin) > 0;
  const mismatch = (why) => hfError('base_mismatch', `${id} does not match its original model ${builds.baseId} (${why}), so its layer structure is unknown`);
  // GGUF에는 이미지 인코더·MTP 층이 빠질 수 있고(−25%까지), 묶인 임베딩을 한 번 더 담을 수 있다(+어휘 × 폭).
  // 파라미터 수는 저장소의 보조 파일에서 읽힌 경우가 있어(LoRA 34M) 원본의 절반이 안 되면 근거로 쓰지 않는다 — 파일 크기가 대신 거른다.
  const most = params * 1.02 + (vocab && hidden ? vocab * hidden : params * 0.05);
  // 입력층 표를 따로 둔 저장소는 표가 없는 파일의 수가 읽힌다(agentionai/Qwen3.8-Flash-Next-Gyro-GGUF) — 표를 뺀 원본과 견준다
  const withoutTable = origin.pleParams ? params - origin.pleParams * 1e9 : 0;
  const tableApart = withoutTable > 0 && builds.paramCount >= withoutTable * 0.9 && builds.paramCount <= withoutTable * 1.02;
  const sameCount = tableApart || (builds.paramCount >= params * 0.75 && builds.paramCount <= most);
  if (builds.paramCount >= params / 2 && !sameCount) throw mismatch('its parameter count differs');
  const layers = fileLayers(origin);
  const arch = ggufArchOf(origin);
  if (own && arch && own.arch !== arch) throw mismatch(`the file says it is a ${own.arch} model`);
  if ((builds.shape?.layers && builds.shape.layers !== layers) || (builds.shape?.hidden && hidden && builds.shape.hidden !== hidden)) throw mismatch('its layers differ');
  const drafts = own?.drafts === null ? 3 : 0; // 초안 층을 더해 적고 몇 층이 초안인지는 뒤에 적은 파일이 있다
  if (own && ((own.layers.length && !own.layers.some((n) => n >= layers && n <= layers + drafts)) || (own.hidden && hidden && own.hidden !== hidden))) throw mismatch('the file itself describes other layers');
  const all = Object.entries(builds.files);
  if (all.some(([, f]) => f.anyBits) && !sameCount) throw mismatch('its file name does not say how it is compressed, and its parameter count is not known to be the same');
  const fits = ([tier, f]) => (f.anyBits ? f.bytes * 8 >= params * 0.75 && f.bytes * 8 <= most * 17 // 1비트 ~ 16비트
    : plausibleFile(tier, f.bytes, params, (origin.pleParams || 0) * 1e9, fp4));
  const files = Object.fromEntries(all.filter(fits).map(([tier, f]) => [tier, { ...f, ...listedFacts(origin, f.bytes, id) }]));
  if (Object.keys(files).length * 2 < all.length) throw mismatch('its file sizes differ'); // 섞여 든 파일 한둘은 빼고 답하지만, 절반이 안 맞으면 다른 모델이다
  return {
    ...rowAs(origin, id),
    ...(builds.kind === 'gguf' ? {} : { pleOffloadVerified: false }), // 표를 카드 밖에 두는 것은 llama.cpp 경로다
    ...(own?.context > 0 ? { maxContext: own.context } : {}), // llama.cpp는 파일에 적힌 한도를 쓴다
    builds: { kind: builds.kind, baseId: builds.baseId, files, ...(builds.encoders && { encoders: builds.encoders }), ...((own === null || own?.unread || (own && !own.layers.length && !own.hidden)) && { headUnread: true }) },
  };
}

// GGUF 머리글 조각에서 텐서 하나의 바이트를 읽는다 — 이름 길이(u64) · 이름 · 차원 수(u32) · 차원(u64) · 형식(u32). 없거나 끊겼으면 null.
// 형식별 [블록 원소 수, 블록 바이트]: https://github.com/ggml-org/llama.cpp/blob/46974534e211561782ef15fe145db495d09871de/ggml/include/ggml.h (enum ggml_type) · ggml/src/ggml-common.h (block_*)
const GGML_BLOCKS = {
  0: [1, 4], 1: [1, 2], 2: [32, 18], 3: [32, 20], 6: [32, 22], 7: [32, 24], 8: [32, 34], 10: [256, 84], 11: [256, 110], 12: [256, 144], 13: [256, 176], 14: [256, 210],
  16: [256, 66], 17: [256, 74], 18: [256, 98], 19: [256, 50], 20: [32, 18], 21: [256, 110], 22: [256, 82], 23: [256, 136], 29: [256, 56], 30: [1, 2], 39: [32, 17], 40: [64, 36], 43: [1, 1],
};
// 머리글 전체에서 텐서마다의 크기 → [{ name, bytes }]. 형식 표 대신 다음 텐서의 시작 위치와의 차이로 재므로 처음 보는 형식도 읽힌다(32바이트 맞춤까지 든다).
// head = 파일 앞부분, fileSize = 그 파일의 크기. GGUF가 아니거나 머리글이 끊겼으면 null — 더 읽어서 다시 부른다.
const GGUF_VALUE_BYTES = { 0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8 };
function ggufCursor(head) {
  const view = new DataView(head.buffer, head.byteOffset, head.byteLength);
  let at = 0;
  const take = (n) => { const from = at; at += n; if (!(at <= head.length)) throw new RangeError('cut'); return from; };
  const u32 = () => view.getUint32(take(4), true);
  const u64 = () => { const from = take(8); return view.getUint32(from, true) + view.getUint32(from + 4, true) * 2 ** 32; };
  const text = () => { const n = u64(); const from = take(n); return new TextDecoder().decode(head.subarray(from, from + n)); };
  const skip = (type) => {
    if (type === 8) take(u64());
    else if (type === 9) {
      const item = u32();
      const count = u64();
      if (item === 8 || item === 9) for (let i = 0; i < count; i += 1) skip(item);
      else take(GGUF_VALUE_BYTES[item] * count);
    } else take(GGUF_VALUE_BYTES[type]);
  };
  const value = (type) => { if (type === 4) return u32(); if (type === 8) return text(); skip(type); return true; }; // 정수 · 글자만 읽는다
  return { take, u32, u64, text, skip, value, at: () => at, isGguf: () => u32() === 0x46554747 && u32() >= 2 }; // 'GGUF' · 판
}
const cutIsNull = (read) => { try { return read(); } catch (error) { if (error instanceof RangeError) return null; throw error; } };
export function ggufTensorSizes(head, fileSize) {
  return cutIsNull(() => {
    const r = ggufCursor(head);
    if (!r.isGguf()) return null;
    const tensors = r.u64();
    let align = 32;
    for (let i = r.u64(); i > 0; i -= 1) {
      const key = r.text();
      const v = r.value(r.u32());
      if (key === 'general.alignment') align = v;
    }
    const list = [];
    for (let i = 0; i < tensors; i += 1) {
      const name = r.text();
      r.take(r.u32() * 8 + 4);
      list.push({ name, from: r.u64() });
    }
    const end = fileSize - Math.ceil(r.at() / align) * align;
    const starts = [...list.map((t) => t.from), end].sort((a, b) => a - b);
    const next = new Map(starts.map((from, i) => [from, starts[i + 1]]));
    const sizes = list.map(({ name, from }) => ({ name, bytes: next.get(from) - from }));
    return sizes.every((t) => t.bytes > 0) ? sizes : null;
  });
}
// 머리글에서 파일이 스스로 적은 구조를 읽는다. 공개 파일 52개에서 이 값들은 앞 10 KB 안에 있었고, 배포자가 고쳐 적은 값만 토크나이저(11~17 MB) 뒤에 있다.
// layers = 가능한 층 수(초안 층을 넣어 세는 파일과 빼고 세는 파일이 있다) · lacks = llama.cpp가 여는 데 필요한데 아직 안 보인 값 · complete = 값을 끝까지 읽었는가.
// GGUF가 아니거나 구조 이름까지도 못 읽었으면 null.
// GGUF 파일이 스스로 적는 구조 이름(general.architecture) → 목록의 행. 공개 파일 52개의 머리글에서 읽었다(test/fixtures/gguf-self-description-2026-12-31.json).
const GGUF_ARCH = {
  aion: ['Aion-1.0-Instruct-2.3B'],
  deepseek2: ['GLM-4.7-Flash', 'Sarvam-105B-1711-BF16'],
  deepseek4: ['DeepSeek-V4-Flash', 'DeepSeek-V4-Pro'],
  deepseek41: ['DeepSeek-V4.1-Flash-1017', 'DeepSeek-V4.1-Flash-1214'],
  flint: ['Flint', 'Flint v1.1'],
  gemma3: ['Gemma-3-1B-it'],
  gemma4: ['Gemma 4 e2b', 'Gemma 4 e4b', 'Gemma 4 12b', 'Gemma 4 26b A4B', 'Gemma 4 31b'],
  'glm-dsa': ['GLM-5.2', 'GLM-5.3'],
  'glm5-next': ['GLM-5.3-Flash'],
  'gpt-oss': ['gpt-oss-20b', 'gpt-oss-120b'],
  granite: ['Granite-4.2-30B'],
  hy_v3: ['Hy3'],
  hy_v4_flash: ['Hy4.1-flash'],
  inkling2_loop: ['Inkling 2 Mini'],
  laguna: ['Laguna XS 2.1', 'Laguna S 2.1'],
  llama: ['Llama-3.2-1B-Instruct', 'Llama-3.2-3B-Instruct', 'Llama-3.1-8B-Instruct', 'MiniCPM5-1B', 'MiniCPM5-2B'],
  mellum: ['Mellum2.1-12B-A2.5B-Thinking'],
  minicpm5_moe: ['MiniCPM5-15B-A2.5B'],
  'muse-glimmer': ['Muse-Glimmer-1.5-30B'],
  'muse-spark': ['Muse Spark Open'],
  nanbeige: ['Nanbeige4.3-3B'],
  nemochonk: ['NemoChonk Nano 95B'],
  nemotron_h_moe: ['Nemotron-Cascade-3-30B-A3B'],
  qwen3: ['Qwen3-0.6B', 'Qwen3-1.7B'],
  qwen35: ['Qwen 3.6 27B', 'Qwen 3.8 27B'],
  qwen35moe: ['Qwen 3.6 35B-A3B', 'Qwen-AgentWorld-35B-A3B', 'Qwen 3.8 2.4T-A95B', 'Nex-N2.5-mini', 'Nex-N2.5-Pro'],
  qwen4exp: ['Qwen4-35B-A3B', 'Qwen3.8-Flash-Next'],
  spark2_5: ['Spark-X2.5-4B', 'Spark-X2.6-4B'],
};
export const ggufArchOf = (model) => Object.keys(GGUF_ARCH).find((arch) => GGUF_ARCH[arch].includes(model.quantAdjustRow ?? model.name)) ?? null; // 읽어 본 파일이 없는 행은 null
const GGUF_REQUIRED = { deepseek41: ['attention.kv_source_layers'] }; // https://github.com/ggml-org/llama.cpp/blob/4a1463166047b40dcb533ef91d66d15a485e9f75/conversion/deepseek41.py
export function ggufStructure(head) {
  const r = ggufCursor(head);
  const values = {};
  const complete = cutIsNull(() => {
    if (!r.isGguf()) return null;
    r.u64();
    for (let i = r.u64(); i > 0; i -= 1) values[r.text()] = r.value(r.u32());
    return true;
  }) === true;
  const arch = values['general.architecture'];
  if (!arch) return null;
  const own = (key) => values[`${arch}.${key}`];
  const blocks = own('block_count');
  return {
    arch, layers: [blocks, blocks - own('nextn_predict_layers')].filter((n) => n > 0), drafts: own('nextn_predict_layers') ?? null, hidden: own('embedding_length') ?? null, context: own('context_length') ?? null,
    lacks: ['block_count', 'embedding_length', ...(GGUF_REQUIRED[arch] || [])].filter((key) => own(key) === undefined).map((key) => `${arch}.${key}`), complete,
  };
}
// 파일(조각이면 전부)의 머리글 → { ramSplit: [카드에 남는 몫, 가장 큰 전문가 텐서, 토큰 임베딩, [층 크기, 이어지는 층 수, …]], tableBytes }. 뜻은 행의 ggufRamSplit과 같다.
// 끊긴 머리글이 있거나 아는 이름의 전문가 텐서가 층마다 있지 않으면 null — 상한으로 센다.
const runsOf = (sizes) => sizes.reduce((runs, bytes) => { if (runs.at(-2) === bytes) runs[runs.length - 1] += 1; else runs.push(bytes, 1); return runs; }, []);
export function readRamSplit(model, parts) {
  const x = expertLayers(model);
  const lists = parts.map(({ head, size }) => ggufTensorSizes(head, size));
  if (!x || lists.includes(null)) return null;
  const blocks = fileLayers(model); // 그 뒤의 블록은 초안용(MTP)이라 켜지 않으면 어디에도 올라가지 않는다
  const layers = new Map(x.layers.map((i) => [i, 0]));
  let [others, embedding, table, largest] = [0, 0, 0, 0];
  const tensors = lists.flat();
  for (const { name, bytes } of tensors) {
    const block = Number(/^blk\.(\d+)\./.exec(name)?.[1] ?? -1);
    if (block >= blocks) { if (model.experts.draftOnCard) others += bytes; continue; }
    if (/^blk\.\d+\.ffn_\w*exps\b/.test(name)) {
      if (!layers.has(block)) return null;
      layers.set(block, layers.get(block) + bytes);
      largest = Math.max(largest, bytes);
    } else if (name.startsWith('per_layer_token_embd')) table += bytes;
    else if (name === 'token_embd.weight') embedding = bytes;
    else others += bytes;
  }
  const sizes = [...layers.values()];
  if (sizes.includes(0)) return null;
  const tied = !tensors.some((t) => t.name === 'output.weight'); // 출력층이 토큰 임베딩과 같은 텐서면 카드에도 있어야 한다
  return {
    ramSplit: [others + (tied ? embedding : 0), largest, embedding, runsOf(sizes)],
    ...(table ? { tableBytes: table } : {}),
  };
}
export function ggufTensorBytes(bytes, name) {
  const want = new TextEncoder().encode(name);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = bytes.indexOf(want[0], 8); i >= 0; i = bytes.indexOf(want[0], i + 1)) {
    const end = i + want.length;
    if (end + 4 > bytes.length) return null;
    if (!want.every((b, k) => bytes[i + k] === b) || view.getBigUint64(i - 8, true) !== BigInt(want.length)) continue;
    const dims = view.getUint32(end, true);
    if (dims < 1 || dims > 4 || end + 8 + dims * 8 > bytes.length) return null;
    let values = 1;
    for (let d = 0; d < dims; d += 1) values *= Number(view.getBigUint64(end + 4 + d * 8, true));
    const block = GGML_BLOCKS[view.getUint32(end + 4 + dims * 8, true)];
    return block && values % block[0] === 0 ? (values / block[0]) * block[1] : null;
  }
  return null;
}

// ============================================================================
//  교과서 식의 KV 추정 — 비교용
//  2 × 전체레이어 × KV헤드 × head_dim × 전체컨텍스트 × 바이트. 모든 층이 문맥 전체를
//  같은 모양으로 담는다고 본다: Llama 1·2에는 맞고, 슬라이딩 윈도우·하이브리드 linear·
//  글로벌 head_dim이 있는 최신 모델에서는 KV를 크게 부풀린다.
// ============================================================================
export function naiveKVCache(model, ctx, bits) {
  if (!model.kvHeads || !model.kvHeadDim || !model.layerCount) return 0;
  const bytes = 2 * model.kvHeads * model.kvHeadDim * (bits / 8) * model.layerCount * ctx;
  return bytes / 1024 ** 3;
}

// 내장 모델 데이터 기준일 (신선도 표시용). HF 붙여넣기는 항상 실시간이라 무관.
// ── 이름 해석 — 모든 표면의 단일 정본 ────────────────────────────────────────
// 표면마다 별도 matcher를 두면 같은 질의에 다른 답이 나온다(계획서 AC-1). 그리고 기존
// `.includes()` 첫-일치는 임의 선택이었다. 실측(2026-09-03 라이브 카탈로그):
//   'llama' → 후보 3개 중 Llama-3.2-3B (사용자가 8B를 의도했을 수 있다)
//   'gemma' → 후보 6개 중 가장 작은 Gemma 4 e2b
//   'qwen'  → 후보 7개 중 Qwen 3.6 27B
// 배열 순서에 따라 *작은 모델로 기우는* 편향이고, 작은 모델은 메모리를 덜 먹으니 판정이
// fits 쪽으로 틀린다 — 거짓 FITS와 같은 방향의 실패다. 그래서 모호하면 고르지 않고 후보를 돌려준다.
// ⚠ 카탈로그 배열 순서는 `?m=` 공유링크·OG 이미지가 인덱스로 참조한다(api/og.js) — 재정렬 금지.
export function normalizeNameTokens(value) {
  return String(value ?? '')
    .normalize('NFKC')
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter(Boolean);
}

const nameKey = (value) => normalizeNameTokens(value).join(' ');
// 별칭(aliases): 같은 칩·같은 메모리라 판정이 같은 다른 제품명(예: GB10 파트너 시스템, RTX PRO 6000 에디션).
// 별칭으로 찾아도 답은 정본 행(item.name) 하나다 — 별칭마다 행을 따로 두면 같은 기계가 표면마다 여러 줄로 늘어난다.
// ⚠ 별칭은 **이름 전체가 같을 때만** 해석한다(정확 일치·붙여 쓰기 정확 일치). 토큰 포함 일치에 별칭을 쓰면
//   'NVIDIA'·'ASUS'·'Dell' 같은 제조사 토큰 하나가 그 별칭을 가진 유일한 행으로 확정돼 거짓 FITS가 난다
//   (2026-10-16 Codex 리뷰 재현: --gpu NVIDIA → DGX Spark 128GB, exit 0). 부분 일치 후보 제시에는 써도 된다(해석은 안 함).
const namesOf = (item) => [item.name, ...(Array.isArray(item.aliases) ? item.aliases : [])];
// `org/repo` 별칭(공식 Hugging Face ID)은 토큰이 아니라 **ID 전체**로만 맞춘다(대소문자 무시). 토큰 키는 '/'·'-'·'_'를 모두 버려
// 'deepseek/ai-DeepSeek-V4-Flash'·'meta_models/Muse-…' 같은 **다른 레포**가 공식 별칭과 같은 키가 됐다(2.21.1 Codex 리뷰 재현:
// 확인 없는 레포가 카탈로그 행으로 둔갑해 exit 0). 일반 이름 별칭은 그대로 표기 차이를 흡수한다.
const isRepoId = (name) => String(name).includes('/');
const sameRepoId = (a, b) => String(a).trim().toLowerCase() === String(b ?? '').trim().toLowerCase();
const nameMatches = (name, query, key) => (isRepoId(name) ? sameRepoId(name, query) : nameKey(name) === key);

// -> { status: 'resolved',  match, canonicalName, matchedBy: 'exact'|'tokens'|'base-name' }
//  | { status: 'ambiguous', candidates: [{ name }], total }
//  | { status: 'unknown',   candidates: [{ name }], total }
//
// 확정 규칙(2026-12-31): 질의 토큰을 전부 품는 행이 유일해도, 그 행의 이름에서 **제품을 가르는 말**이 질의에 빠져 있으면
// 고르지 않고 후보로만 보여 준다. 카탈로그에 없는 형제 제품이 있기 때문이다 — 2.25.0까지 'RTX 4070 SUPER'(12GB)가
// 4070 Ti SUPER(16GB)로, 'GLM-4.7'(대형)이 GLM-4.7-Flash로, 'Gemma 3'이 1B로 해석돼 거짓 FITS가 났다.
const resolved = (item, matchedBy) => ({ status: 'resolved', match: item, canonicalName: item.name, matchedBy });
const unresolved = (status, items, limit) => ({ status, candidates: items.slice(0, limit).map((m) => ({ name: m.name })), total: items.length });

// 후보 full에서 하나를 확정한다. 여러 행이면 "나머지 전부가 확장하는 유일한 최소 이름"만 — 'RTX 4090'은 '2× RTX 4090'의
// 부분집합이라 gpu=4090은 카드 한 장이고, 'A100 40GB'와 'A100 80GB'는 서로 부분집합이 아니라 모호로 남는다.
// ⚠ 확정 자격(eligible)이 없는 행도 후보에서 빼지 않는다 — 빼면 남은 한 행이 모호성 없이 확정된다
//   (Codex 3차 리뷰: 'blackwell' → RTX PRO 6000 96GB로 확정).
function pickOne(full, tokensOf, eligible, limit) {
  if (full.length === 1) return eligible(full[0]) ? resolved(full[0], 'tokens') : unresolved('unknown', full, limit);
  const sets = full.map(tokensOf);
  const minimal = full.filter((_, i) => sets.every((other, j) => j === i || [...sets[i]].every((t) => other.has(t))));
  if (minimal.length === 1 && eligible(minimal[0])) return resolved(minimal[0], 'base-name');
  return unresolved('ambiguous', full, limit);
}
// 못 찾았을 때 보여 줄 이름 — 번호가 같은 것, 군더더기가 적은 것부터. 첫 항목을 답으로 승격하지 않는다.
function closest(list, tokens, tokensOf, limit) {
  const weight = (t) => (/\d/.test(t) && !CAPACITY_TOKEN.test(t) ? 4 : 1);
  const scored = list.map((item) => Math.max(...namesOf(item).map((n) => {
    const own = tokensOf(n);
    const shared = tokens.reduce((sum, t) => sum + (own.includes(t) ? weight(t) : 0), 0);
    return shared && shared - own.length / 100;
  })));
  const order = list.map((_, i) => i).filter((i) => scored[i] > 0).sort((x, y) => scored[y] - scored[x] || x - y);
  return unresolved('unknown', order.map((i) => list[i]), limit);
}
const CAPACITY_TOKEN = /^\d+(?:gb|tb)$/;

// ── 카드 이름 ──
// 드라이버·작업 관리자·판매점 표기('NVIDIA GeForce RTX 4060 Laptop GPU', 'Intel(R) Arc(TM) B580 Graphics', 'A100-SXM4-80GB')를
// 카탈로그 이름과 같은 토큰으로 맞춘다. 버리는 것은 제조사·꾸밈말·장착 방식뿐이고, 모르는 말은 남겨 일치하지 않게 한다.
const GPU_FILLER = /^(?:nvidia|geforce|amd|radeon|intel|tesla|r|tm|gpu|graphics|card|desktop|pc|generation|founders|edition|pcie|sxm\d*|oam|hbm\d?e?)$/;
// 질의에 빠져 있어도 같은 제품인 말(제품군 표시·용량). 여기 없는 말(번호·Ti·SUPER·XT·Laptop·SFF·Ada·장수)이 빠지면 확정하지 않는다.
const GPU_OPTIONAL = /^(?:rtx|gtx|rx|pro|ai|quadro|arc|blackwell|\d+(?:gb|tb))$/;
// 다른 글자로 적은 말(한국어 · 일본어 · 중국어 · 러시아어). 여기 없는 말은 버리지 않고 모르는 말로 남긴다 — 'RTX 4090 개조'는 RTX 4090이 아니다.
const GPU_FOREIGN_WORDS = [
  ['laptop', '노트북 랩탑 랩톱 모바일 ノート ノートパソコン ラップトップ モバイル 笔记本 笔记本电脑 筆記本 筆記型電腦 笔电 筆電 移动版 移動版 ноутбук ноутбука'],
  ['', '데스크탑 데스크톱 그래픽 그래픽카드 그래픽스 카드 글카 엔비디아 지포스 라데온 인텔 デスクトップ グラフィックボード グラフィックカード グラボ 台式 台式机 桌面 显卡 顯卡 顯示卡 видеокарта'],
  ['arc', '아크'], ['quadro', '쿼드로'], ['super', '슈퍼'],
];
const GPU_FOREIGN = new Map(GPU_FOREIGN_WORDS.flatMap(([to, words]) => words.split(' ').map((w) => [w, to])));
const inLatin = (value) => String(value ?? '').replace(/[™®©]/g, ' ').normalize('NFKC').toLowerCase()
  .replace(/[^\x00-\x7f]+/g, (run) => run.split(/[^\p{L}\p{M}\p{N}]+/u).filter(Boolean).map((w) => ` ${GPU_FOREIGN.get(w) ?? 'unknownword'} `).join('') || ' ');
function gpuNameTokens(value) {
  const out = [];
  for (const raw of normalizeNameTokens(inLatin(value))) {
    if (GPU_FILLER.test(raw)) continue;
    const glued = /^([a-z]{2,})(\d.*)$/.exec(raw); // 'rtx4090' → 'rtx','4090' (a100·b580처럼 한 글자 접두는 그대로)
    for (const t of glued ? [glued[1], glued[2]] : [raw]) {
      const last = out.length - 1;
      const variant = /^(\d{3,4})(ti)?(super|xtx|xt|gre)?$/.exec(t);
      if (/^g(?:i?b)?$/.test(t) && /^\d+$/.test(out[last] ?? '')) out[last] += 'gb'; // '24 GB'
      else if (/^\d+g(?:ib)?$/.test(t)) out.push(t.replace(/g(?:ib)?$/, 'gb'));       // '12G'
      else if (t === 'mobile' || t === 'notebook') out.push('laptop');
      else if (!out.length && /^\d+x$/.test(t)) out.push(t.slice(0, -1));             // '2x RTX 3090' = '2× RTX 3090'
      else if (variant) out.push(...variant.slice(1).filter(Boolean));                  // '4070ti' → '4070','ti'
      else out.push(t);
    }
  }
  return out;
}
function resolveGpu(list, query, { limit = 5 } = {}) {
  const tokens = gpuNameTokens(query);
  if (!tokens.length) return unresolved('unknown', [], limit);
  const key = tokens.join(' ');
  const exact = list.find((g) => namesOf(g).some((n) => gpuNameTokens(n).join(' ') === key));
  if (exact) return resolved(exact, 'exact');

  // 용량을 적었으면 그 카드의 실제 용량과 같아야 한다: 'RTX 4090 24GB'는 맞고 'RTX 4090 48GB'는 아니다. 여러 장 묶음의 합계에는
  // 쓰지 않는다('4090 48gb'는 개조 카드 한 장이지 두 장이 아니다). 용량만으로는 어떤 카드도 확정하지 않는다
  // (2026-10-16 Codex 2차 리뷰: --gpu 48gb → RTX PRO 5000 48GB).
  const withCapacity = tokens.some((t) => CAPACITY_TOKEN.test(t));
  const own = new Map(list.map((g) => {
    const t = gpuNameTokens(g.name);
    return [g, new Set(withCapacity && !g.count && !t.some((x) => CAPACITY_TOKEN.test(x)) ? [...t, `${g.vramGB}gb`] : t)];
  }));
  const full = tokens.every((t) => CAPACITY_TOKEN.test(t)) ? [] : list.filter((g) => tokens.every((t) => own.get(g).has(t)));
  // matchRequires: 확정하려면 질의에 꼭 있어야 하는 말(예: 'pro'+'4500' — NVIDIA는 같은 번호를 'PRO' 없이 Ada·Turing 카드에 썼다).
  const eligible = (g) => (g.matchRequires || []).every((t) => tokens.includes(t))
    && gpuNameTokens(g.name).every((t) => tokens.includes(t) || GPU_OPTIONAL.test(t));
  return full.length ? pickOne(full, (g) => own.get(g), eligible, limit) : closest(list, tokens, gpuNameTokens, limit);
}

// ── 모델 이름 ──
// 소수점 버전을 한 토큰('3.8')으로 남겨 'Qwen3-8.27B'와 'Qwen3.8-27B'를 가르고, 영문 2자 이상 접두에 붙은 숫자만 가른다
// ('qwen3.8' → 'qwen','3.8'). e2b·a3b 같은 한 글자 접두는 그대로 둔다. 점으로 시작·끝나거나 겹친 토큰('.27b' = 0.27B)은
// 뜻을 단정할 수 없어 null이다(2026-10-08 Codex 리뷰). ':latest'는 Ollama의 기본 태그라 버린다.
function modelNameTokens(value) {
  const tokens = String(value ?? '').normalize('NFKC').toLowerCase().replace(/:latest$/, '').split(/[^a-z0-9.]+/).filter(Boolean);
  if (tokens.some((t) => /^\.|\.$|\.\./.test(t))) return null;
  return tokens.flatMap((t) => {
    const m = /^([a-z]{2,})(\d.*)$/.exec(t);
    return m && !MODEL_OPTIONAL.test(t) ? [m[1], m[2]] : [t];
  });
}
// 빠져도 메모리가 같은 말. 그 밖의 낱말(Flash·Pro·mini·Cascade …)과 크기(8B·e2b)가 빠지면 확정하지 않는다. MoE 활성 크기(A3B)는
// 빠져도 되고('qwen 3.6 35b'), 버전은 크기를 적었을 때만 빠져도 된다('gemma 31b'는 되고 'nex mini'는 안 된다).
// 크기가 하나뿐인 계열은 그 행에 onlySize를 적는다('spark x2.5').
const MODEL_OPTIONAL = /^(?:instruct|it|chat|thinking|open|base|bf16)$/;
const MODEL_SIZE = /^e?\d+(?:\.\d+)?[bmt]$/;
const MODEL_ACTIVE_SIZE = /^a\d+(?:\.\d+)?b$/;
const MODEL_VERSION = /^[a-z]?\d+(?:\.\d+)*$/;
function resolveModel(list, query, { limit = 5 } = {}) {
  const split = normalizeNameTokens(query);
  if (!split.length) return unresolved('unknown', [], limit);
  const key = split.join(' ');
  const exact = list.find((item) => namesOf(item).some((n) => nameMatches(n, query, key)));
  if (exact) return resolved(exact, 'exact');

  const isRepo = String(query).includes('/');
  const tokens = modelNameTokens(query);
  if (tokens && !isRepo) {
    // 붙여 쓴 이름('Qwen3.8-27B')은 전체가 같을 때 정확 일치다. 저장소의 이름 부분('Meta-Llama-3.1-8B-Instruct')도 그렇다 — 내려받은 파일이 그 이름을 쓴다
    const glued = list.filter((item) => namesOf(item).some((n) => modelNameTokens(n.split('/').pop())?.join(' ') === tokens.join(' ')));
    if (glued.length === 1) return resolved(glued[0], 'exact');
  }
  const contains = (own, wanted) => wanted.length > 0 && wanted.every((t) => own.includes(t));
  const full = list.filter((item) => contains(normalizeNameTokens(item.name), split)
    || (tokens && !isRepo && contains(modelNameTokens(item.name), tokens)));
  const eligible = (item) => {
    const own = modelNameTokens(item.name);
    if (tokens === null || !contains(own, tokens)) return false;
    const sized = item.onlySize === true || tokens.some((t) => MODEL_SIZE.test(t));
    return own.every((t) => tokens.includes(t) || MODEL_OPTIONAL.test(t) || MODEL_ACTIVE_SIZE.test(t)
      || (MODEL_SIZE.test(t) ? item.onlySize === true : sized && MODEL_VERSION.test(t)));
  };
  if (full.length) return pickOne(full, (item) => new Set(normalizeNameTokens(item.name)), eligible, limit);
  // 공식 이름의 꾸밈말('gemma-4-31b-it')이 카탈로그 이름에 없을 뿐이면 떼고 다시 본다
  const bare = tokens && !isRepo ? tokens.filter((t) => !/^(?:instruct|it|chat)$/.test(t)) : [];
  if (bare.length && bare.length < tokens.length) {
    const again = resolveModel(list, bare.join(' '), { limit });
    if (again.status !== 'unknown') return again;
  }
  return closest(list, split, normalizeNameTokens, limit);
}

export const resolveByName = (list, query, opts) => (list.some((item) => Number.isFinite(item.vramGB)) ? resolveGpu : resolveModel)(list, query, opts);
export const resolveLocalModel = (query, opts) => resolveModel(LOCAL_MODELS, query, opts);
export const resolveGpuByName = (query, opts) => resolveGpu(GPUS, query, opts);

export const DATA_UPDATED = '2026-12';

// 이 엔진 스냅샷의 버전 — package.json version과 같이 올린다.
// 소비처(v2 영수증 /api/r 등)가 자기 package.json 버전을 엔진 버전으로 표시하던 드리프트를 막는 단일 출처.
export const ENGINE_VERSION = '2.26.0';
