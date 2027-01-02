import { useState } from 'react';
import { MetricCard } from '../../components/ui/MetricCard';
import { Panel } from '../../components/ui/Panel';
import { MODEL_CONFIG, TENSOR_STAGES } from '../../data/modelSpec';
import { MatrixPreview } from './MatrixPreview';

export function TensorVisualizer() {
  const [batchSize, setBatchSize] = useState(2);
  const [seqLen, setSeqLen] = useState(8);
  const [selectedStageId, setSelectedStageId] = useState<string>('qkv_head');

  const selectedStage =
    TENSOR_STAGES.find((s) => s.id === selectedStageId) ?? TENSOR_STAGES[0];

  return (
    <div className="stack-lg">
      <header className="page-header">
        <div>
          <div className="page-eyebrow">Dimensions & Transformations</div>
          <h1 className="page-title">Tensor Visualizer</h1>
          <p className="page-desc">
            Inspect tensor names, input/output shape transitions, broadcasting,
            and matrix representations across every layer of{' '}
            <code className="mono">GPTLanguageModel</code>.
          </p>
        </div>
      </header>

      <div className="notice sample">
        <div>
          <strong>Data Provenance:</strong> Shapes, element counts, and
          float32 footprints are exact structural calculations from{' '}
          <code className="mono">app/model.py</code>. Matrix heatmap values are
          clearly marked <strong>SAMPLE DATA</strong> until a backend{' '}
          <code className="mono">POST /inspect/forward</code> endpoint is added.
        </div>
      </div>

      <Panel
        title="Input Dimensions"
        subtitle="Fixed model geometry: d=64, H=4, L=4, V=98"
        badge="structural"
      >
        <div className="dim-controls">
          <div>
            <div className="field-label">
              <span>Batch Size (B)</span>
              <span style={{ color: 'var(--accent-primary)', fontWeight: 600 }}>
                {batchSize}
              </span>
            </div>
            <input
              type="range"
              min={1}
              max={32}
              value={batchSize}
              onChange={(e) => setBatchSize(Number(e.target.value))}
              className="range-input"
            />
          </div>

          <div>
            <div className="field-label">
              <span>Sequence Length (T ≤ {MODEL_CONFIG.block_size})</span>
              <span style={{ color: 'var(--accent-primary)', fontWeight: 600 }}>
                {seqLen}
              </span>
            </div>
            <input
              type="range"
              min={1}
              max={MODEL_CONFIG.block_size}
              value={seqLen}
              onChange={(e) => setSeqLen(Number(e.target.value))}
              className="range-input"
            />
          </div>
        </div>
      </Panel>

      <div className="metric-grid">
        <MetricCard label="Batch Size (B)" value={batchSize} />
        <MetricCard
          label="Sequence Length (T)"
          value={seqLen}
          sub={`block_size max = ${MODEL_CONFIG.block_size}`}
        />
        <MetricCard
          label="Embedding Dim (d)"
          value={MODEL_CONFIG.embedding_dim}
          sub="head_size = 16"
        />
        <MetricCard
          label="Output Logits"
          value={`(${batchSize}, ${seqLen}, ${MODEL_CONFIG.vocab_size})`}
          sub={`Vocab V = ${MODEL_CONFIG.vocab_size}`}
        />
      </div>

      <Panel
        title="Layer-by-Layer Tensor Transformations"
        subtitle="Select a stage to inspect shape and sample slice"
        badge="structural"
      >
        <div className="stage-rail">
          {TENSOR_STAGES.map((stage) => (
            <button
              key={stage.id}
              type="button"
              className={`stage-card ${selectedStageId === stage.id ? 'active' : ''}`}
              onClick={() => setSelectedStageId(stage.id)}
            >
              <div className="stage-card-top">
                <span>STEP {String(stage.step).padStart(2, '0')}</span>
                <span>{stage.category.toUpperCase()}</span>
              </div>
              <div className="stage-card-name">{stage.name}</div>
              <div className="stage-card-shape">
                {stage.formatShape(batchSize, seqLen)}
              </div>
            </button>
          ))}
        </div>
      </Panel>

      <MatrixPreview
        stage={selectedStage}
        batchSize={batchSize}
        seqLen={seqLen}
      />
    </div>
  );
}
