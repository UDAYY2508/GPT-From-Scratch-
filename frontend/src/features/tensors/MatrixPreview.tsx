import { useMemo, useState } from 'react';
import { HeatmapMatrix } from '../../components/matrices/HeatmapMatrix';
import { Panel } from '../../components/ui/Panel';
import { SAMPLE_TOKENS, buildSampleMatrix } from '../../data/sampleTensors';
import type { TensorStage } from '../../types/lab';

interface MatrixPreviewProps {
  stage: TensorStage;
  batchSize: number;
  seqLen: number;
}

export function MatrixPreview({ stage, batchSize, seqLen }: MatrixPreviewProps) {
  const [hoverInfo, setHoverInfo] = useState<{
    row: number;
    col: number;
    value: number | null;
  } | null>(null);

  const shape = stage.getShape(batchSize, seqLen);
  const totalElements = shape.reduce((acc, d) => acc * d, 1);
  const approxFloat32Bytes = totalElements * 4;

  const matrix = useMemo(() => {
    const computedShape = stage.getShape(batchSize, seqLen);
    const colsCount = computedShape[computedShape.length - 1];
    const rows = Math.min(stage.sampleRows, seqLen);
    const cols = Math.min(stage.sampleCols, colsCount);
    return buildSampleMatrix(rows, cols, stage.step * 7, {
      relu: stage.id === 'ffn_hidden',
      scale: stage.id === 'attn_scores' ? 0.5 : 1.25,
    });
  }, [stage, batchSize, seqLen]);

  const rowLabels =
    stage.id === 'idx'
      ? ['b₀']
      : SAMPLE_TOKENS.slice(0, matrix.length).map((t, i) => `${i}:${t}`);
  const colLabels =
    stage.id === 'attn_scores'
      ? SAMPLE_TOKENS.slice(0, matrix[0]?.length ?? 0).map((t, i) => `${i}:${t}`)
      : Array.from({ length: matrix[0]?.length ?? 0 }, (_, i) => `d${i}`);

  const maxDim = Math.max(batchSize, seqLen, 256);

  return (
    <div className="split-2">
      <Panel
        title={stage.name}
        subtitle={stage.modulePath}
        badge="structural"
      >
        <div className="stack-md">
          <p style={{ margin: 0, color: 'var(--text-secondary)', fontSize: 13.5 }}>
            {stage.explanation}
          </p>

          <div className="formula-box">
            {stage.operation} → {stage.formatShape(batchSize, seqLen)}
          </div>

          {stage.broadcastNote && (
            <div className="notice">
              <strong>Broadcast:</strong>
              <span className="mono">{stage.broadcastNote}</span>
            </div>
          )}

          <div className="kv-grid">
            <div className="kv-box">
              <div className="kv-label">Tensor Elements</div>
              <div className="kv-val">{totalElements.toLocaleString()}</div>
            </div>
            <div className="kv-box">
              <div className="kv-label">Float32 Memory</div>
              <div className="kv-val">
                {approxFloat32Bytes >= 1024 * 1024
                  ? `${(approxFloat32Bytes / (1024 * 1024)).toFixed(2)} MB`
                  : `${(approxFloat32Bytes / 1024).toFixed(2)} KB`}
              </div>
            </div>
          </div>

          <div>
            <div className="kv-label" style={{ marginBottom: 8 }}>
              Dimension Proportions
            </div>
            <div className="dim-bars">
              {shape.map((dimVal, axis) => {
                const label =
                  shape.length === 2 && stage.id === 'pos_emb'
                    ? axis === 0
                      ? 'Seq (T)'
                      : 'Embed (d)'
                    : axis === 0
                    ? 'Batch (B)'
                    : axis === 1
                    ? 'Seq (T)'
                    : stage.id === 'attn_scores'
                    ? 'Key Pos (T)'
                    : stage.id === 'logits'
                    ? 'Vocab (V)'
                    : 'Channel (C)';
                const pct = Math.max(4, (dimVal / maxDim) * 100);
                return (
                  <div className="dim-bar-row" key={`${stage.id}-axis-${axis}`}>
                    <span style={{ color: 'var(--text-secondary)' }}>{label}</span>
                    <div className="dim-bar-track">
                      <div
                        className={`dim-bar-fill ${axis === shape.length - 1 ? 'violet' : ''}`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                    <span style={{ textAlign: 'right', color: 'var(--text-primary)' }}>
                      {dimVal}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      </Panel>

      <Panel
        title="Matrix Slice Preview (Batch 0)"
        subtitle={`${matrix.length}×${matrix[0]?.length ?? 0} slice of ${stage.formatShape(batchSize, seqLen)}`}
        badge="sample"
      >
        <div className="stack-md">
          <HeatmapMatrix
            values={matrix}
            rowLabels={rowLabels}
            colLabels={colLabels}
            colorMode={stage.id === 'attn_scores' ? 'attention' : 'diverging'}
            cellSize={36}
            onCellHover={setHoverInfo}
          />
          <div className="hover-readout">
            <span>
              {hoverInfo
                ? `Cell [row ${hoverInfo.row}, col ${hoverInfo.col}] = ${
                    hoverInfo.value === null ? '−inf' : hoverInfo.value.toFixed(3)
                  }`
                : 'Hover any cell to inspect slice value.'}
            </span>
            <span style={{ color: 'var(--status-sample-text)' }}>
              SAMPLE DATA · awaits POST /inspect/forward
            </span>
          </div>
        </div>
      </Panel>
    </div>
  );
}
