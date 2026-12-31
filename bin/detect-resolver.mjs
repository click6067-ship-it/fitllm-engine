// --detect GPU 신원 해석(순수 함수) — vendor/generic 토큰만 벗긴 **exact token identity**.
// 종전 결함(Sol P1): 부분문자열 매치라 "RTX 4090 Laptop GPU"(16GB)→데스크톱 4090, Ti 변형이
// 비-Ti로 오인될 수 있었다. 규칙:
//   ① vendor 토큰(NVIDIA/GeForce/Tesla …), generic 토큰(GPU/Generation), 장착 방식(PCIe/SXM2)만 제거
//   ② 남은 토큰이 카탈로그 이름·별칭과 **정확히 일치**해야 확정 — Ti/SUPER/Laptop/Mobile 등 변형
//      토큰은 벗기지 않으므로, 카탈로그에 그 변형의 정확 엔트리가 없으면 절대 다른 엔트리로
//      승격되지 않는다(예: "RTX 3090 Ti"는 RTX 3090이 될 수 없음 — Ti 엔트리에만 매치 가능)
//   ③ 감지 VRAM(반올림 GB)이 카탈로그와 정확히 일치해야 확정. 이름이 같고 용량만 다른 카드(RTX 3060 12GB·8GB)는 이 값으로
//      가르고, 용량을 모르는 경로(Windows 이름만)는 고르지 않는다
// 불일치/변형 잔존 → null: 호출부는 감지된 실제 이름·VRAM으로 계산하고 영수증은 n/a.
export function normalizeDetectedGpuName(detectedName) {
  return String(detectedName || '')
    .toLowerCase()
    .replace(/\b(nvidia|geforce|amd|radeon|intel|tesla|gpu|generation|pcie|sxm\d*)\b|\((?:r|tm)\)|[™®]/g, ' ')
    .replace(/[^a-z0-9]+/g, ' ')
    .trim()
    .replace(/\s+/g, ' ');
}

// 드라이버는 용량을 이름 가운데 쓰기도 한다('RTX 3050 6GB Laptop GPU') — 순서만 다른 같은 토큰은 같은 이름이다.
const key = (normalized) => normalized.split(' ').sort().join(' ');
const withoutCapacity = (normalized) => normalized.replace(/\s+\d+\s*gb\b/, '').trim();
const namesOf = (gpu) => [gpu.name, ...(gpu.aliases || [])].map(normalizeDetectedGpuName);

export function resolveDetectedGpuByName(detectedName, catalog) {
  const core = normalizeDetectedGpuName(detectedName);
  if (!core) return null;
  const matches = catalog.filter((x) => namesOf(x).some((n) => key(n) === key(core)));
  if (matches.length !== 1) return null;

  // A name-only API cannot distinguish a base card from a same-name VRAM variant.
  // If the catalog contains both, require a memory-reporting source such as nvidia-smi.
  if (withoutCapacity(core) === core) {
    const family = catalog.filter((x) => withoutCapacity(normalizeDetectedGpuName(x.name)) === core);
    if (family.length > 1) return null;
  }
  return matches[0];
}

export function resolveDetectedGpu(detectedName, detectedVramGB, catalog) {
  const core = normalizeDetectedGpuName(detectedName);
  if (!core || !Number.isFinite(detectedVramGB)) return null;
  const matches = catalog.filter((x) => x.vramGB === detectedVramGB
    && namesOf(x).some((n) => key(n) === key(core) || withoutCapacity(n) === core));
  return matches.length === 1 ? matches[0] : null;
}
