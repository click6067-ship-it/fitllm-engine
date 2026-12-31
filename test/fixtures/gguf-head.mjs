// 시험용 GGUF 머리글: 값(정수 · 글자 · 정수 배열) → 토크나이저 → 텐서 목록 [이름, 모양, 형식 번호, 바이트]. { head, size } — size는 텐서까지 든 파일의 크기
export function ggufHead({ arch = 'test', values = {}, tokens = 3, tensors = [] } = {}) {
  const parts = [];
  const u32 = (n) => { const b = Buffer.alloc(4); b.writeUInt32LE(n); parts.push(b); };
  const u64 = (n) => { const b = Buffer.alloc(8); b.writeBigUInt64LE(BigInt(n)); parts.push(b); };
  const str = (s) => { u64(Buffer.byteLength(s)); parts.push(Buffer.from(s)); };
  const all = Object.entries({ 'general.architecture': arch, ...Object.fromEntries(Object.entries(values).filter(([, v]) => v !== undefined).map(([k, v]) => [`${arch}.${k}`, v])) });
  parts.push(Buffer.from('GGUF')); u32(3); u64(tensors.length); u64(all.length + 2);
  for (const [key, value] of all) {
    str(key);
    if (typeof value === 'string') { u32(8); str(value); } else if (Array.isArray(value)) { u32(9); u32(4); u64(value.length); value.forEach(u32); } else { u32(4); u32(value); }
  }
  str('tokenizer.ggml.tokens'); u32(9); u32(8); u64(tokens); for (let i = 0; i < tokens; i += 1) str(`token-${i}`);
  str('tokenizer.ggml.scores'); u32(9); u32(6); u64(tokens); parts.push(Buffer.alloc(4 * tokens));
  let offset = 0;
  for (const [name, dims, type, bytes] of tensors) { str(name); u32(dims.length); dims.forEach(u64); u32(type); u64(offset); offset += Math.ceil(bytes / 32) * 32; }
  const head = Buffer.concat(parts);
  return { head: new Uint8Array(head), size: Math.ceil(head.length / 32) * 32 + offset };
}
