import type { AttentionHeadSample } from '../types/lab';

/**
 * DETERMINISTIC SAMPLE DATA — NOT LIVE MODEL OUTPUT.
 * Used solely to preview UI matrix visualizations before backend
 * inspection endpoints (/inspect/forward, /inspect/attention) exist.
 */

export const SAMPLE_TOKENS = ['A', 'l', 'i', 'c', 'e', ' ', 'w', 'a'];

function pseudoRand(seed: number): number {
  const x = Math.sin(seed * 127.1 + 311.7) * 43758.5453123;
  return (x - Math.floor(x)) * 2 - 1;
}

function softmaxRow(row: (number | null)[]): number[] {
  const valid = row.filter((v): v is number => v !== null);
  const maxVal = Math.max(...valid);
  const exps = row.map((v) => (v === null ? 0 : Math.exp(v - maxVal)));
  const sum = exps.reduce((acc, v) => acc + v, 0);
  return exps.map((v) => (sum === 0 ? 0 : v / sum));
}

export function buildSampleMatrix(
  rows: number,
  cols: number,
  seedOffset: number,
  options?: { relu?: boolean; scale?: number }
): number[][] {
  const scale = options?.scale ?? 1;
  const relu = options?.relu ?? false;
  return Array.from({ length: rows }, (_, r) =>
    Array.from({ length: cols }, (_, c) => {
      const raw = Number(
        (pseudoRand(r * 31 + c * 17 + seedOffset * 101) * scale).toFixed(3)
      );
      return relu ? Math.max(0, raw) : raw;
    })
  );
}

export function buildSampleAttentionHead(
  layerIndex: number,
  headIndex: number,
  tokenCount: number
): AttentionHeadSample {
  const headSize = 16;
  const seed = layerIndex * 10 + headIndex + 1;

  // Deterministic illustrative Q, K, V matrices of shape (T, head_size)
  const q = buildSampleMatrix(tokenCount, headSize, seed * 3, { scale: 1.4 });
  const k = buildSampleMatrix(tokenCount, headSize, seed * 5 + 7, { scale: 1.4 });
  const v = buildSampleMatrix(tokenCount, headSize, seed * 7 + 13, { scale: 1.1 });

  // Compute mathematically consistent Q @ K^T and scaling by 1 / sqrt(16)
  // on the SAMPLE Q, K, V tensors so matrix math checks out exactly.
  const scoresRaw: number[][] = Array.from({ length: tokenCount }, (_, i) =>
    Array.from({ length: tokenCount }, (_, j) => {
      let dot = 0;
      for (let d = 0; d < headSize; d += 1) {
        dot += q[i][d] * k[j][d];
      }
      return Number(dot.toFixed(3));
    })
  );

  const scaleFactor = Math.sqrt(headSize); // 4.0
  const scoresScaled: number[][] = scoresRaw.map((row) =>
    row.map((val) => Number((val / scaleFactor).toFixed(3)))
  );

  const scoresMasked: (number | null)[][] = scoresScaled.map((row, i) =>
    row.map((val, j) => (j <= i ? val : null))
  );

  const weightsMasked: number[][] = scoresMasked.map((row) => softmaxRow(row));
  const weightsUnmasked: number[][] = scoresScaled.map((row) => softmaxRow(row));

  const output: number[][] = Array.from({ length: tokenCount }, (_, i) =>
    Array.from({ length: headSize }, (_, d) => {
      let sum = 0;
      for (let j = 0; j < tokenCount; j += 1) {
        sum += weightsMasked[i][j] * v[j][d];
      }
      return Number(sum.toFixed(3));
    })
  );

  return {
    headIndex,
    layerIndex,
    headSize,
    q,
    k,
    v,
    scoresRaw,
    scoresScaled,
    scoresMasked,
    weightsMasked,
    weightsUnmasked,
    output,
  };
}
