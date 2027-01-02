import { useState } from 'react';
import { HeatmapMatrix } from '../../components/matrices/HeatmapMatrix';
import { Panel } from '../../components/ui/Panel';
import type { AttentionHeadSample } from '../../types/lab';

export type AttentionStageKey =
  | 'q'
  | 'k'
  | 'v'
  | 'scores_raw'
  | 'scores_scaled'
  | 'weights'
  | 'output';

interface AttentionPipelineProps {
  headData: AttentionHeadSample;
  tokens: string[];
  stage: AttentionStageKey;
  causalMask: boolean;
  onSelectStage: (stage: AttentionStageKey) => void;
}

const STAGE_META: Record<
  AttentionStageKey,
  { label: string; formula: string; note: string; isAttentionWeights: boolean }
> = {
  q: {
    label: 'Query (Q)',
    formula: 'Q = self.query(x)  ·  shape (T, 16)',
    note: 'Projects each token into the query subspace describing what context it seeks.',
    isAttentionWeights: false,
  },
  k: {
    label: 'Key (K)',
    formula: 'K = self.key(x)  ·  shape (T, 16)',
    note: 'Projects each token into the key subspace matched against incoming queries.',
    isAttentionWeights: false,
  },
  v: {
    label: 'Value (V)',
    formula: 'V = self.value(x)  ·  shape (T, 16)',
    note: 'Information payload aggregated after softmax attention weights are computed.',
    isAttentionWeights: false,
  },
  scores_raw: {
    label: 'Q @ Kᵀ',
    formula: 'scores = Q @ K.transpose(-2, -1)  ·  shape (T, T)',
    note: 'Raw dot-product similarity between query position i and key position j.',
    isAttentionWeights: false,
  },
  scores_scaled: {
    label: 'Scaled + Mask',
    formula: 'scores = (Q @ Kᵀ / √16).masked_fill(tril == 0, −inf)',
    note: 'Dividing by √16 stabilizes gradient variance; causal tril masking sets future positions j > i to −∞.',
    isAttentionWeights: false,
  },
  weights: {
    label: 'Softmax Weights',
    formula: 'weights = torch.softmax(scores, dim=-1)  ·  row sum = 1.0',
    note: 'Normalized attention probabilities. Under causal masking, each row t attends strictly to positions ≤ t.',
    isAttentionWeights: true,
  },
  output: {
    label: 'Head Output',
    formula: 'output = weights @ V  ·  shape (T, 16)',
    note: 'Weighted sum of Value vectors passed forward to MultiHeadAttention concatenation.',
    isAttentionWeights: false,
  },
};

export function AttentionPipeline({
  headData,
  tokens,
  stage,
  causalMask,
  onSelectStage,
}: AttentionPipelineProps) {
  const [hoverInfo, setHoverInfo] = useState<{
    row: number;
    col: number;
    value: number | null;
  } | null>(null);

  const meta = STAGE_META[stage];

  const matrixValues: (number | null)[][] =
    stage === 'q'
      ? headData.q
      : stage === 'k'
      ? headData.k
      : stage === 'v'
      ? headData.v
      : stage === 'scores_raw'
      ? headData.scoresRaw
      : stage === 'scores_scaled'
      ? causalMask
        ? headData.scoresMasked
        : headData.scoresScaled
      : stage === 'weights'
      ? causalMask
        ? headData.weightsMasked
        : headData.weightsUnmasked
      : headData.output;

  const isSquareTokenMatrix =
    stage === 'scores_raw' || stage === 'scores_scaled' || stage === 'weights';

  const rowLabels = tokens.map((tok, i) => `${i}:${tok}`);
  const colLabels = isSquareTokenMatrix
    ? tokens.map((tok, i) => `${i}:${tok}`)
    : Array.from({ length: headData.headSize }, (_, i) => `d${i}`);

  const rowSums =
    stage === 'weights'
      ? (matrixValues as number[][]).map((row) =>
          row.reduce((acc, v) => acc + v, 0)
        )
      : null;

  return (
    <Panel
      title={`Block ${headData.layerIndex + 1} · Head ${headData.headIndex} — ${meta.label}`}
      subtitle={`shape (${tokens.length}, ${isSquareTokenMatrix ? tokens.length : headData.headSize})`}
      badge="sample"
    >
      <div className="stack-md">
        <div className="equation-flow" role="tablist" aria-label="Attention step">
          {(Object.keys(STAGE_META) as AttentionStageKey[]).map((key, idx) => (
            <button
              key={key}
              type="button"
              className={`eq-step ${stage === key ? 'active' : ''}`}
              onClick={() => onSelectStage(key)}
            >
              {idx + 1}. {STAGE_META[key].label}
            </button>
          ))}
        </div>

        <div className="formula-box">{meta.formula}</div>

        <p style={{ margin: 0, fontSize: 13.5, color: 'var(--text-secondary)' }}>
          {meta.note}
        </p>

        <HeatmapMatrix
          values={matrixValues}
          rowLabels={rowLabels}
          colLabels={colLabels}
          colorMode={meta.isAttentionWeights ? 'attention' : 'diverging'}
          min={meta.isAttentionWeights ? 0 : undefined}
          max={meta.isAttentionWeights ? 1 : undefined}
          cellSize={isSquareTokenMatrix ? 48 : 34}
          onCellHover={setHoverInfo}
        />

        <div className="hover-readout">
          <span>
            {hoverInfo
              ? isSquareTokenMatrix
                ? `Query pos ${hoverInfo.row} ("${tokens[hoverInfo.row]}") → Key pos ${hoverInfo.col} ("${tokens[hoverInfo.col]}") = ${
                    hoverInfo.value === null
                      ? '−inf (masked)'
                      : hoverInfo.value.toFixed(4)
                  }`
                : `Token ${hoverInfo.row} ("${tokens[hoverInfo.row]}"), dim d${hoverInfo.col} = ${
                    hoverInfo.value === null ? '−inf' : hoverInfo.value.toFixed(4)
                  }`
              : 'Hover any cell in the heatmap to inspect exact values.'}
          </span>
          {rowSums && (
            <span style={{ color: 'var(--accent-primary)' }}>
              Softmax row-sum range: [{Math.min(...rowSums).toFixed(4)},{' '}
              {Math.max(...rowSums).toFixed(4)}]
            </span>
          )}
        </div>
      </div>
    </Panel>
  );
}
