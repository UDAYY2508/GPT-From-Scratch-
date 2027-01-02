import { useMemo, useState } from 'react';
import { HeatmapMatrix } from '../../components/matrices/HeatmapMatrix';
import { Panel } from '../../components/ui/Panel';
import { MODEL_CONFIG } from '../../data/modelSpec';
import {
  SAMPLE_TOKENS,
  buildSampleAttentionHead,
} from '../../data/sampleTensors';
import {
  AttentionPipeline,
  type AttentionStageKey,
} from './AttentionPipeline';

export function AttentionExplorer() {
  const [layerIndex, setLayerIndex] = useState(0);
  const [headIndex, setHeadIndex] = useState(0);
  const [causalMask, setCausalMask] = useState(true);
  const [stage, setStage] = useState<AttentionStageKey>('weights');

  const tokens = SAMPLE_TOKENS;

  const allHeads = useMemo(
    () =>
      Array.from({ length: MODEL_CONFIG.num_heads }, (_, h) =>
        buildSampleAttentionHead(layerIndex, h, tokens.length)
      ),
    [layerIndex, tokens.length]
  );

  const activeHead = allHeads[headIndex];

  return (
    <div className="stack-lg">
      <header className="page-header">
        <div>
          <div className="page-eyebrow">Self-Attention Mechanics</div>
          <h1 className="page-title">Attention Explorer</h1>
          <p className="page-desc">
            Examine <code className="mono">Q</code>, <code className="mono">K</code>,
            and <code className="mono">V</code> projections, raw and scaled dot
            products, causal <code className="mono">tril</code> masking, softmax
            weights, and head outputs across blocks and heads.
          </p>
        </div>
      </header>

      <div className="notice sample">
        <div>
          <strong>Sample Visualization Notice:</strong> Matrix entries are
          deterministic illustrative <strong>SAMPLE DATA</strong> whose{' '}
          <code className="mono">Q@Kᵀ / √16</code>, causal mask, softmax, and{' '}
          <code className="mono">weights@V</code> math are computed consistently
          in-browser. They are <strong>not</strong> live telemetry from{' '}
          <code className="mono">minigpt_64d_4layer.pt</code> yet — awaiting{' '}
          <code className="mono">POST /inspect/attention</code>.
        </div>
      </div>

      <Panel
        title="Head & Mask Controls"
        subtitle="4 Transformer blocks × 4 attention heads (head_size = 16)"
        badge="sample"
      >
        <div className="stack-md">
          <div className="attention-toolbar">
            <div className="control-inline">
              <span>Block</span>
              <div className="segmented">
                {Array.from({ length: MODEL_CONFIG.num_layers }, (_, idx) => (
                  <button
                    key={idx}
                    type="button"
                    className={layerIndex === idx ? 'active' : ''}
                    onClick={() => setLayerIndex(idx)}
                  >
                    B{idx + 1}
                  </button>
                ))}
              </div>
            </div>

            <div className="control-inline">
              <span>Head</span>
              <div className="segmented">
                {Array.from({ length: MODEL_CONFIG.num_heads }, (_, idx) => (
                  <button
                    key={idx}
                    type="button"
                    className={headIndex === idx ? 'active' : ''}
                    onClick={() => setHeadIndex(idx)}
                  >
                    H{idx}
                  </button>
                ))}
              </div>
            </div>

            <label className="checkbox-toggle">
              <input
                type="checkbox"
                checked={causalMask}
                onChange={(e) => setCausalMask(e.target.checked)}
              />
              Apply causal tril mask (j ≤ i)
            </label>
          </div>

          <div>
            <div className="kv-label" style={{ marginBottom: 6 }}>
              Sample Character Sequence (T = {tokens.length} of max {MODEL_CONFIG.block_size})
            </div>
            <div className="token-strip">
              {tokens.map((tok, i) => (
                <div className="token-chip" key={`tok-${i}`}>
                  <span className="tok-char">{tok === ' ' ? '␣' : tok}</span>
                  <span className="tok-pos">pos {i}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </Panel>

      <AttentionPipeline
        headData={activeHead}
        tokens={tokens}
        stage={stage}
        causalMask={causalMask}
        onSelectStage={setStage}
      />

      <Panel
        title={`Block ${layerIndex + 1} · All 4 Heads Overview`}
        subtitle={`Softmax weights (${causalMask ? 'causal' : 'unmasked'}) · click a head to focus`}
        badge="sample"
      >
        <div className="head-mini-grid">
          {allHeads.map((head) => (
            <div
              key={head.headIndex}
              className={`head-mini-card ${
                headIndex === head.headIndex ? 'active' : ''
              }`}
              onClick={() => {
                setHeadIndex(head.headIndex);
                setStage('weights');
              }}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  e.preventDefault();
                  setHeadIndex(head.headIndex);
                  setStage('weights');
                }
              }}
            >
              <div className="head-mini-title">
                <span style={{ fontWeight: 600 }}>Head {head.headIndex}</span>
                <span style={{ color: 'var(--accent-blue)' }}>head_size=16</span>
              </div>
              <HeatmapMatrix
                values={causalMask ? head.weightsMasked : head.weightsUnmasked}
                rowLabels={tokens}
                colLabels={tokens}
                colorMode="attention"
                min={0}
                max={1}
                cellSize={21}
                showNumbers={false}
              />
            </div>
          ))}
        </div>
      </Panel>
    </div>
  );
}
