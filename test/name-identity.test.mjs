// 이름이 가리키는 제품이 아닌 다른 제품으로 답하지 않는다 — 카드와 모델 공통 게이트(2026-12-31).
// 계기(2.25.0 실측): 'RTX 4070 SUPER'(12GB)가 'RTX 4070 Ti SUPER'(16GB)로, 'RTX 2080'이 'RTX 2080 Ti'로,
// 'GLM-4.7'(대형)이 'GLM-4.7-Flash'(소형)로, 'Gemma 3'이 1B로 해석됐다. 카탈로그에 그 제품이 없으면
// 이름을 품는 유일한 행이 답이 되던 탓이고, 대개 더 큰 카드·더 작은 모델로 기울어 거짓 FITS가 된다.
// 반대로 드라이버가 알려 주는 정식 이름('NVIDIA GeForce RTX 4090')은 unknown이었다.
import test from 'node:test';
import assert from 'node:assert/strict';
import { GPUS, LOCAL_MODELS, resolveGpuByName, resolveLocalModel } from '../engine.js';

const gpu = (q) => resolveGpuByName(q);
const model = (q) => resolveLocalModel(q);
const names = (r) => r.candidates.map((c) => c.name);

test('카드: 드라이버·작업 관리자·판매점이 쓰는 정식 이름이 그 카드로 해석된다', () => {
  const cases = {
    'NVIDIA GeForce RTX 4090': 'RTX 4090',
    'GeForce RTX 4080 SUPER': 'RTX 4080 SUPER',
    'NVIDIA GeForce RTX 4070 SUPER': 'RTX 4070 SUPER',
    'NVIDIA GeForce RTX 4060 Laptop GPU': 'RTX 4060 Laptop',
    'NVIDIA GeForce RTX 5070 Ti Laptop GPU': 'RTX 5070 Ti Laptop',
    'RTX 4060 Mobile': 'RTX 4060 Laptop',
    'AMD Radeon RX 7900 XTX': 'RX 7900 XTX',
    'AMD Radeon™ RX 6700 XT': 'RX 6700 XT',
    'AMD Radeon(TM) RX 7600 Graphics': 'RX 7600',
    'Intel(R) Arc(TM) B580 Graphics': 'Arc B580',
    'NVIDIA RTX 6000 Ada Generation': 'RTX 6000 Ada',
    'NVIDIA RTX A4000': 'RTX A4000',
    'Tesla P40': 'Tesla P40',
    'NVIDIA A100-SXM4-80GB': 'A100 80GB',
    'Tesla V100-SXM2-32GB': 'Tesla V100 32GB',
    'NVIDIA H100 80GB HBM3': 'H100 80GB',
    'NVIDIA GeForce RTX 4090 Founders Edition': 'RTX 4090',
    'NVIDIA GeForce RTX 3060 12GB': 'RTX 3060 12GB',
    'NVIDIA RTX PRO 6000 Blackwell Workstation Edition': 'RTX PRO 6000 Blackwell',
    '2x RTX 3090': '2× RTX 3090',
  };
  for (const [q, want] of Object.entries(cases)) assert.equal(gpu(q).canonicalName, want, q);
});

test('카드: 제조사 이름을 붙여도 모든 행이 자기 자신으로 해석된다', () => {
  for (const g of GPUS) {
    const maker = /^(?:RX|Radeon)/.test(g.name) ? 'AMD Radeon ' : /^Arc/.test(g.name) ? 'Intel ' : 'NVIDIA ';
    assert.equal(gpu(maker + g.name).canonicalName, g.name, maker + g.name);
    assert.equal(gpu(`${maker}${g.name} GPU`).canonicalName, g.name, g.name);
  }
});

test('카드: 적은 용량이 그 카드의 메모리와 같을 때만 해석된다', () => {
  const ok = {
    'RTX 4090 24GB': 'RTX 4090', 'rtx 4090 24 gb': 'RTX 4090', 'RTX 4060 8GB': 'RTX 4060', 'RTX 4070 12G': 'RTX 4070',
    '5060 8gb': 'RTX 5060', '3060 8gb': 'RTX 3060 8GB', 'RX 9060 XT 16 GB': 'RX 9060 XT 16GB', 'RTX 5060 Ti 8GB': 'RTX 5060 Ti 8GB',
  };
  for (const [q, want] of Object.entries(ok)) assert.equal(gpu(q).canonicalName, want, q);
  // 개조 4090 48GB는 카드 한 장이지 '2× RTX 4090'이 아니고, 4080 12GB는 출시되지 않았다
  for (const q of ['RTX 4090 48GB', 'RTX 4080 12GB', 'RTX 4060 16GB', 'RTX 4090 16GB']) {
    assert.notEqual(gpu(q).status, 'resolved', q);
  }
  assert.deepEqual(names(gpu('RTX 4090 16GB')), ['RTX 4090 Laptop']); // 어떤 카드인지 짚어 준다
});

test('카드: 이름에서 제품을 가르는 말이 빠지면 그 카드로 답하지 않는다', () => {
  // 카탈로그에 형제 제품이 없어도 다른 제품으로 넘어가지 않는다
  for (const [q, wrong] of [['RX 7700', 'RX 7700 XT'], ['RX 5700', 'RX 5700 XT'], ['RX 6700', 'RX 6700 XT'], ['RTX 4500', 'RTX 4500 Ada'], ['spark', 'DGX Spark 128GB']]) {
    const r = gpu(q);
    assert.notEqual(r.status, 'resolved', q);
    assert.ok(names(r).includes(wrong), `${q}: 후보로는 보여 준다`);
  }
  // 전 행: 이름의 낱말을 하나씩 뺐을 때, 빠져도 되는 말(제품군 표시·용량)이 아니면 그 행으로 해석되면 안 된다
  const optional = /^(?:rtx|gtx|rx|pro|quadro|arc|ai|blackwell|tesla|radeon|dgx|\d+gb)$/i;
  for (const g of GPUS) {
    const words = g.name.split(/[\s×]+/).filter(Boolean);
    words.forEach((w, i) => {
      if (optional.test(w)) return;
      const q = words.filter((_, j) => j !== i).join(' ');
      const r = gpu(q);
      assert.ok(r.status !== 'resolved' || r.canonicalName !== g.name, `'${q}' → ${g.name}`);
    });
  }
});

test('카드: 제조사·제품군·용량만으로는 고르지 않는다', () => {
  for (const q of ['NVIDIA', 'NVIDIA GeForce', 'AMD Radeon', 'Intel Arc', 'GeForce GPU', 'gtx 3gb', 'rtx 48gb', 'laptop', 'super', 'ti', 'xt', 'laptop gpu 8gb']) {
    assert.notEqual(gpu(q).status, 'resolved', q);
  }
});

test('카드: 못 찾으면 가장 가까운 이름부터 보여 준다', () => {
  assert.equal(names(gpu('RTX 5070 SUPER'))[0], 'RTX 5070');
  assert.ok(names(gpu('RTX 3090 SUPER')).slice(0, 2).includes('RTX 3090'));
});

test('모델: 크기나 제품을 가르는 말이 빠지면 다른 모델로 답하지 않는다', () => {
  // 실제로 다른 크기가 있는 이름들 — 카탈로그에는 작은 쪽만 있다
  for (const [q, wrong] of [['GLM-4.7', 'GLM-4.7-Flash'], ['Llama 3.1', 'Llama-3.1-8B-Instruct'], ['Gemma 3', 'Gemma-3-1B-it'],
    ['Nemotron 3', 'Nemotron-Cascade-3-30B-A3B'], ['Granite 4.2', 'Granite-4.2-30B'], ['Sarvam', 'Sarvam-105B-1711-BF16'], ['Qwen4', 'Qwen4-35B-A3B']]) {
    const r = model(q);
    assert.notEqual(r.status, 'resolved', q);
    assert.ok(names(r).includes(wrong), `${q}: 후보로는 보여 준다`);
  }
  // 크기가 이름에 없는 모델은 버전이 곧 크기다
  for (const q of ['nex mini', 'glm flash', 'laguna xs']) assert.notEqual(model(q).status, 'resolved', q);
  assert.equal(model('gemma 31b').canonicalName, 'Gemma 4 31b');
  for (const q of ['Gemma-3-27B', 'Llama-3.1-70B', 'Qwen3-32B', 'DeepSeek-V4.1-Pro', 'GLM-4.7-Air']) assert.notEqual(model(q).status, 'resolved', q);
});

test('모델: 전 행에서 크기·제품명을 하나라도 빼면 그 행으로 해석되지 않는다 (크기가 하나뿐인 계열은 표시가 있다)', () => {
  const words = (n) => n.toLowerCase().split(/[\s_-]+/).filter(Boolean);
  const isSize = (w) => /^e?\d+(?:\.\d+)?[bmt]$/.test(w);
  const harmless = /^(?:instruct|it|chat|thinking|open|base|bf16|a\d.*)$/;
  const isVersion = (w) => /^[a-z]*\d+(?:\.\d+)*$/.test(w);
  for (const m of LOCAL_MODELS) {
    const own = words(m.name);
    own.forEach((w, i) => {
      if (i === 0 || harmless.test(w) || (isSize(w) && m.onlySize)) return;
      if (isVersion(w) && own.some(isSize)) return; // 'gemma 31b': 크기를 적었으면 버전은 빠져도 된다
      const q = own.filter((_, j) => j !== i).join(' ');
      if ((m.aliases || []).some((a) => words(a).join(' ') === q)) return; // 공식 짧은 이름은 별칭으로 적혀 있다
      const r = model(q);
      assert.ok(r.status !== 'resolved' || r.canonicalName !== m.name, `'${q}' → ${m.name}`);
    });
  }
});

test('모델: Ollama 이름과 공식 이름의 꾸밈말(-it, -instruct)이 같은 모델로 해석된다', () => {
  const cases = {
    'llama3.1:8b': 'Llama-3.1-8B-Instruct', 'llama3.2:3b': 'Llama-3.2-3B-Instruct', 'gemma3:1b': 'Gemma-3-1B-it', 'gemma4:12b': 'Gemma 4 12b',
    'qwen3.6:35b': 'Qwen 3.6 35B-A3B', 'qwen3.6 35b': 'Qwen 3.6 35B-A3B', 'qwen3.8:27b': 'Qwen 3.8 27B', 'gpt-oss:20b': 'gpt-oss-20b',
    'glm-4.7-flash:latest': 'GLM-4.7-Flash', 'gemma-4-31b-it': 'Gemma 4 31b', 'Gemma 4 12B it': 'Gemma 4 12b',
  };
  for (const [q, want] of Object.entries(cases)) assert.equal(model(q).canonicalName, want, q);
  // 다른 크기·버전은 그대로 모른다고 한다
  for (const q of ['llama3.1:70b', 'gemma3:27b', 'qwen3:32b', 'qwen3.6:latest', 'llama3.1']) assert.notEqual(model(q).status, 'resolved', q);
});

test('the name of a listed repository without its owner is the same model: downloaded files are called that way', () => {
  for (const m of LOCAL_MODELS) {
    for (const id of (m.aliases || []).filter((a) => a.includes('/'))) assert.equal(resolveLocalModel(id.split('/').pop()).match?.name, m.name, id);
  }
  assert.equal(resolveLocalModel('NemoChonk-Nano-95B').match?.name, 'NemoChonk Nano 95B');
});
