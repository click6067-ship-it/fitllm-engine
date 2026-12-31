// 하드웨어 카탈로그 게이트 — 출처 없는 숫자는 머지 불가(AGENTS.md 규칙 1).
// v2(src/lib/engine.gpu.test.js)에 있던 무결성 검사를 공개 엔진에도 둔다: 하드웨어 숫자는 여기서 먼저 들어온다.
import test from 'node:test';
import assert from 'node:assert/strict';
import { GPUS, LOCAL_MODELS, gpuDevice, resolveGpuByName, suggestFixGpu } from '../engine.js';

const host = (u) => new URL(u).hostname.replace(/^www\./, '');

test('GPUS 전 행: 수치 > 0 · 출처 ≥2 독립 도메인 · VERIFIED · verifiedAt', () => {
  for (const g of GPUS) {
    assert.ok(g.vramGB > 0 && g.bandwidthGBs > 0, g.name);
    assert.equal(g.status, 'VERIFIED', g.name);
    assert.match(g.verifiedAt, /^\d{4}-\d{2}-\d{2}$/, g.name);
    for (const field of ['vramGB', 'bandwidthGBs']) {
      const srcs = g.sources?.[field] || [];
      assert.ok(new Set(srcs.map(host)).size >= 2, `${g.name} ${field}: needs 2 independent domains`);
    }
  }
});

// 2026-10-16 추가분 — 두 트랙(Claude hw-crawler ∥ Codex) 블라인드 리콘실 값. 바뀌면 출처부터 다시 본다.
const ADDED_2026_10 = {
  'RTX 5060 Ti 8GB': [8, 448],
  'RTX 5060': [8, 448],
  'RTX 5050': [8, 320],
  'RTX PRO 5000 Blackwell 48GB': [48, 1344],
  'RTX PRO 5000 Blackwell 72GB': [72, 1344],
  'RTX PRO 4500 Blackwell': [32, 896],
  'RTX PRO 4000 Blackwell': [24, 672],
  'RTX PRO 2000 Blackwell': [16, 288],
  'DGX Spark 128GB': [128, 273],
  '2× DGX Spark 128GB': [256, 273], // 2026-10-16 클러스터 행(대당 값 × 대수)
  '4× DGX Spark 128GB': [512, 273],
};

test('2026-10 추가 하드웨어: VRAM·대역폭 앵커', () => {
  for (const [name, [vram, bw]] of Object.entries(ADDED_2026_10)) {
    const g = GPUS.find((x) => x.name === name);
    assert.ok(g, name);
    assert.equal(g.vramGB, vram, `${name} vram`);
    assert.equal(g.bandwidthGBs, bw, `${name} bandwidth`);
    assert.equal(g.verifiedAt, '2026-10-16', name);
  }
});

test('출시 전·루머 제품은 카탈로그에 없다 (RTX 50 SUPER · PRO 5500 · DGX Spark 64GB)', () => {
  for (const q of ['RTX 5080 SUPER', 'RTX 5070 Ti SUPER', 'RTX 5070 SUPER', 'RTX PRO 5500', 'DGX Spark 64GB']) {
    assert.notEqual(resolveGpuByName(q).status, 'resolved', q);
  }
});

test('용량만 다른 신규 SKU는 모호로 남고, 기반 이름은 그 제품으로 해석된다', () => {
  const ambiguous = {
    '5060 ti': ['RTX 5060 Ti 16GB', 'RTX 5060 Ti 8GB'],
    'pro 5000': ['RTX PRO 5000 Blackwell 48GB', 'RTX PRO 5000 Blackwell 72GB'],
  };
  for (const [q, names] of Object.entries(ambiguous)) {
    const r = resolveGpuByName(q);
    assert.equal(r.status, 'ambiguous', q);
    assert.deepEqual(r.candidates.map((c) => c.name).sort(), names, q);
  }
  // 'RTX 5060'은 Ti 행들이 확장하는 최소 이름 → 그 카드(예전에는 유일 후보였던 5060 Ti 16GB로 해석됐다)
  assert.equal(resolveGpuByName('5060').canonicalName, 'RTX 5060');
  assert.equal(resolveGpuByName('rtx5050').canonicalName, 'RTX 5050');
});

test('같은 VRAM 에디션은 별칭으로 정본 행에 해석된다', () => {
  const cases = {
    'RTX PRO 6000 Blackwell Max-Q': 'RTX PRO 6000 Blackwell',
    'rtx pro 6000 server edition': 'RTX PRO 6000 Blackwell',
    'RTX PRO 6000 Blackwell Workstation Edition': 'RTX PRO 6000 Blackwell',
    'RTX PRO 4500 Blackwell Server Edition': 'RTX PRO 4500 Blackwell',
    'RTX PRO 4000 SFF': 'RTX PRO 4000 Blackwell',
    'rtx pro 6000 max-q': 'RTX PRO 6000 Blackwell',
    'RTX PRO 4500 Server Edition': 'RTX PRO 4500 Blackwell',
  };
  for (const [q, want] of Object.entries(cases)) {
    const r = resolveGpuByName(q);
    assert.equal(r.status, 'resolved', q);
    assert.equal(r.canonicalName, want, q);
  }
  // 별칭이 있어도 기존 모호성은 그대로다
  assert.equal(resolveGpuByName('6000').status, 'ambiguous');
  assert.equal(resolveGpuByName('a100').status, 'ambiguous');
});

// Codex 2차 리뷰(2026-10-16) 회귀: 이름 일부만으로 다른 세대·다른 기기를 확정하면 거짓 FITS가 난다.
test('세대 식별자 없는 번호·용량만·제조사 계열명만으로는 확정하지 않는다', () => {
  // 'RTX 4500/4000/2000/5000'은 Ada·Quadro 카드 이름이다(24/20·8/16/32GB) — PRO Blackwell로 끌려오면 안 된다
  // 용량 토큰만('48gb'·'128gb'·'141gb')·'dgx'만으로도 고르지 않는다
  for (const q of ['RTX 4500', 'rtx 4000', 'rtx 2000', 'rtx 5000', '4500', '48gb', '72gb', '128gb', '141gb', '40gb', 'dgx', 'dgx 128gb',
    // Codex 3차: 확정 자격(matchRequires)이 후보를 지우면 남은 한 행이 확정된다 — 계열명·용량만으로는 모호/unknown이어야 한다
    'blackwell', 'rtx blackwell', 'pro blackwell', 'rtx pro', 'pro 48gb', 'rtx pro 48gb', 'pro blackwell 72gb']) {
    assert.notEqual(resolveGpuByName(q).status, 'resolved', q);
  }
  assert.equal(resolveGpuByName('blackwell').status, 'ambiguous');
  assert.ok(resolveGpuByName('blackwell').total >= 6);
  // 세대를 밝히면 해석된다
  const ok = {
    'pro 4500': 'RTX PRO 4500 Blackwell',
    'rtx pro 4000': 'RTX PRO 4000 Blackwell',
    'pro 2000 blackwell': 'RTX PRO 2000 Blackwell',
    'pro 5000 72gb': 'RTX PRO 5000 Blackwell 72GB',
    'dgx spark': 'DGX Spark 128GB',
    'RTX 5060 8GB': 'RTX 5060', // 판매점 표기 — Ti가 아니다
    '5060 8gb': 'RTX 5060',
    '5060 ti 8gb': 'RTX 5060 Ti 8GB',
    'h200': 'H200 141GB',
  };
  for (const [q, want] of Object.entries(ok)) assert.equal(resolveGpuByName(q).canonicalName, want, q);
});

// 2026-12-31 추가분 — 스팀 조사에 나오는 카드와 로컬 LLM용 작업·서버 카드. 숫자는 출처 두 곳이 일치한 값이다.
const ADDED_2026_12 = {
  'RTX 4070 SUPER': [12, 504],
  'RTX 4060': [8, 272],
  'RTX 3080 Ti': [12, 912],
  'RTX 3070 Ti': [8, 608],
  'RTX 3070': [8, 448],
  'RTX 3060 Ti': [8, 448],
  'RTX 3050 8GB': [8, 224],
  'RTX 3050 6GB': [6, 168],
  'RTX 2080 SUPER': [8, 496],
  'RTX 2080': [8, 448],
  'RTX 2070 SUPER': [8, 448],
  'RTX 2070': [8, 448],
  'RTX 2060 SUPER': [8, 448],
  'RTX 2060 6GB': [6, 336],
  'RTX 2060 12GB': [12, 336],
  'GTX 1660 Ti': [6, 288],
  'GTX 1660 SUPER': [6, 336],
  'GTX 1660': [6, 192],
  'GTX 1650 SUPER': [4, 192],
  'GTX 1650': [4, 128],
  'GTX 1080 Ti': [11, 484],
  'GTX 1080': [8, 320],
  'GTX 1070 Ti': [8, 256],
  'GTX 1070': [8, 256],
  'GTX 1060 6GB': [6, 192],
  'GTX 1060 3GB': [3, 192],
  'GTX 1050 Ti': [4, 112],
  'RTX 5090 Laptop': [24, 896],
  'RTX 5080 Laptop': [16, 896],
  'RTX 5070 Ti Laptop': [12, 672],
  'RTX 5070 Laptop 12GB': [12, 384],
  'RTX 5070 Laptop 8GB': [8, 384],
  'RTX 5060 Laptop': [8, 384],
  'RTX 5050 Laptop': [8, 384],
  'RTX 4090 Laptop': [16, 576],
  'RTX 4080 Laptop': [12, 432],
  'RTX 4070 Laptop': [8, 256],
  'RTX 4060 Laptop': [8, 256],
  'RTX 4050 Laptop': [6, 192],
  'RTX 3080 Ti Laptop': [16, 512],
  'RTX 3080 Laptop 16GB': [16, 448],
  'RTX 3080 Laptop 8GB': [8, 448],
  'RTX 3070 Ti Laptop': [8, 448],
  'RTX 3070 Laptop': [8, 448],
  'RTX 3060 Laptop': [6, 336],
  'RTX 3050 Ti Laptop': [4, 192],
  'RTX 3050 Laptop 4GB': [4, 192],
  'RTX 3050 Laptop 6GB': [6, 144],
  'RTX 2050': [4, 112],
  'RX 9070 GRE': [12, 432],
  'RX 9060 XT 16GB': [16, 320],
  'RX 9060 XT 8GB': [8, 320],
  'RX 7900 GRE': [16, 576],
  'RX 7700 XT': [12, 432],
  'RX 7600 XT': [16, 288],
  'RX 7600': [8, 288],
  'RX 6950 XT': [16, 576],
  'RX 6900 XT': [16, 512],
  'RX 6800 XT': [16, 512],
  'RX 6800': [16, 512],
  'RX 6750 XT': [12, 432],
  'RX 6700 XT': [12, 384],
  'RX 6650 XT': [8, 280],
  'RX 6600 XT': [8, 256],
  'RX 6600': [8, 224],
  'RX 5700 XT': [8, 448],
  'RX 580 8GB': [8, 256],
  'Radeon AI PRO R9700': [32, 640],
  'Radeon PRO W7800': [32, 576],
  'Radeon PRO W6800': [32, 512],
  'Arc B580': [12, 456],
  'Arc B570': [10, 380],
  'Arc A770 16GB': [16, 560],
  'Arc A770 8GB': [8, 512],
  'Arc A750': [8, 512],
  'Arc Pro B70': [32, 608],
  'Arc Pro B60': [24, 456],
  'Arc Pro B50': [16, 224],
  'RTX 5000 Ada': [32, 576],
  'RTX 4500 Ada': [24, 432],
  'RTX 4000 Ada': [20, 360],
  'RTX 4000 SFF Ada': [20, 280],
  'RTX 2000 Ada': [16, 224],
  'RTX A6000': [48, 768],
  'RTX A5000': [24, 768],
  'RTX A4500': [20, 640],
  'RTX A4000': [16, 448],
  'RTX A2000 12GB': [12, 288],
  'RTX A2000 6GB': [6, 288],
  'Quadro RTX 8000': [48, 672],
  'Quadro RTX 6000': [24, 672],
  'L40S': [48, 864],
  'L4': [24, 300],
  'A10': [24, 600],
  'Tesla P40': [24, 346],
  'Tesla P100 16GB': [16, 732],
  'Tesla V100 32GB': [32, 900],
  'Tesla V100 16GB': [16, 900],
  'Tesla T4': [16, 320],
};

test('2026-12 추가 하드웨어: VRAM·대역폭 앵커, 기존 순서 불변', () => {
  for (const [name, [vram, bw]] of Object.entries(ADDED_2026_12)) {
    const g = GPUS.find((x) => x.name === name);
    assert.ok(g, name);
    assert.deepEqual([g.vramGB, g.bandwidthGBs, g.verifiedAt], [vram, bw, '2026-12-31'], name);
  }
  assert.equal(GPUS.length, 47 + Object.keys(ADDED_2026_12).length);
  assert.equal(GPUS[46].name, '4× DGX Spark 128GB'); // 공유 링크가 순서를 쓴다 — 새 행은 뒤에만 붙인다
  assert.equal(new Set(GPUS.map((g) => g.name)).size, GPUS.length);
});

test('노트북 카드는 같은 번호의 데스크톱 카드로 해석되지 않고, 메모리도 따로 적혀 있다', () => {
  const laptops = GPUS.filter((g) => g.series === 'laptop');
  assert.ok(laptops.length >= 20);
  for (const g of laptops) assert.equal(resolveGpuByName(`NVIDIA GeForce ${g.name} GPU`).canonicalName, g.name, g.name);
  for (const [desktop, laptop] of [['RTX 4090', 'RTX 4090 Laptop'], ['RTX 5090', 'RTX 5090 Laptop'], ['RTX 4070', 'RTX 4070 Laptop'], ['RTX 3080 10GB', 'RTX 3080 Laptop 16GB']]) {
    const mem = (n) => GPUS.find((g) => g.name === n).vramGB;
    assert.notEqual(mem(desktop), mem(laptop), laptop);
  }
});

test('"더 큰 카드면 들어가요"는 지금 살 수 있는 세대만 말한다 — 노트북용·단종 세대(GTX·RTX 20·30)는 추천하지 않는다', () => {
  const named = new Set();
  const sizes = [...new Map(GPUS.map((g) => [g.vramGB, g])).values()]; // 추천은 지금 카드의 메모리 크기에만 달려 있다
  for (const m of LOCAL_MODELS) for (const g of sizes) for (const ctx of [8192, 131072]) {
    const fix = suggestFixGpu(m, gpuDevice(g), ctx, { weightBpw: 4.8944, kvBits: 16 });
    if (fix?.kind === 'gpu') named.add(fix.gpu);
  }
  const series = new Set([...named].map((n) => GPUS.find((g) => g.name === n).series));
  assert.ok(named.has('RTX 5090') && named.size >= 8, [...named].join(', '));
  assert.deepEqual([...series].filter((x) => ['laptop', 'gtx', '20', '30', 'multi', 'unified'].includes(x)), [], [...named].join(', '));
});
