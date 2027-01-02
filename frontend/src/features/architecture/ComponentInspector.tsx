import { MathExplainer } from '../../components/education/MathExplainer';
import { Panel } from '../../components/ui/Panel';
import { TOTAL_TRAINABLE_PARAMS } from '../../data/modelSpec';
import type { ArchNodeSpec } from '../../types/lab';

interface ComponentInspectorProps {
  spec: ArchNodeSpec;
  batchSize: number;
  seqLen: number;
  actionButton?: {
    label: string;
    onClick: () => void;
  };
}

export function ComponentInspector({
  spec,
  batchSize,
  seqLen,
  actionButton,
}: ComponentInspectorProps) {
  const paramShare =
    spec.paramCount !== null && spec.paramCount > 0
      ? `${((spec.paramCount / TOTAL_TRAINABLE_PARAMS) * 100).toFixed(1)}% of trainable`
      : 'No learned weights';

  const liveShapes = spec.getDynamicShapes
    ? spec.getDynamicShapes(batchSize, seqLen)
    : { input: spec.inputShape, output: spec.outputShape };

  return (
    <div className="inspector-sticky">
      <Panel
        title={spec.label}
        subtitle={spec.modulePath}
        badge="structural"
        actions={
          actionButton && (
            <button
              type="button"
              className="btn"
              onClick={actionButton.onClick}
            >
              {actionButton.label}
            </button>
          )
        }
      >
        <div className="stack-md">
          {/* 1. Definition */}
          <div className="definition-callout">
            <div className="definition-label">1. Definition</div>
            <p className="prose-body" style={{ fontSize: 13.5, color: 'var(--text-primary)' }}>
              {spec.summary}
            </p>
          </div>

          {/* 2. Intuition */}
          <div>
            <div className="kv-label" style={{ marginBottom: 4 }}>
              2. Intuition — Why We Need It
            </div>
            <p className="prose-body" style={{ fontSize: 13.5 }}>
              {spec.intuition}
            </p>
          </div>

          {/* 3. Mathematics */}
          <div>
            <div className="kv-label" style={{ marginBottom: 6 }}>
              3. Mathematical Operation & Variables
            </div>
            <MathExplainer
              formula={spec.formula}
              variables={spec.variables}
              defaultOpen
            />
          </div>

          {/* 4. Tensor Dimensions */}
          <div>
            <div className="kv-label" style={{ marginBottom: 6 }}>
              4. Tensor Dimensions (for B={batchSize}, T={seqLen})
            </div>
            <div className="kv-grid">
              <div className="kv-box">
                <div className="kv-label">Input Tensor</div>
                <div className="kv-val">{liveShapes.input}</div>
              </div>
              <div className="kv-box">
                <div className="kv-label">Output Tensor</div>
                <div className="kv-val" style={{ color: 'var(--accent-blue)' }}>
                  {liveShapes.output}
                </div>
              </div>
              <div className="kv-box">
                <div className="kv-label">Trainable Parameters</div>
                <div className="kv-val">
                  {spec.paramCount === null
                    ? '—'
                    : spec.paramCount.toLocaleString()}
                </div>
                <div className="tech-annotation" style={{ marginTop: 2 }}>
                  {paramShare}
                </div>
              </div>
              <div className="kv-box">
                <div className="kv-label">Registered Buffers</div>
                <div className="kv-val">
                  {(spec.bufferCount ?? 0).toLocaleString()}
                  {spec.bufferCount ? ' (tril)' : ''}
                </div>
              </div>
            </div>
            <p className="tech-annotation" style={{ marginTop: 6, marginBottom: 0 }}>
              Transformation: {spec.transformation}
            </p>
          </div>

          {/* 5. Implementation Code */}
          {spec.codeLines.length > 0 && (
            <div>
              <div className="kv-label" style={{ marginBottom: 6 }}>
                5. PyTorch Implementation ({spec.codeRef})
              </div>
              <div className="code-walkthrough-list">
                {spec.codeLines.map((line) => (
                  <div
                    key={`${spec.id}-line-${line.lineNumber}-${line.code}`}
                    style={{
                      padding: '8px 10px',
                      borderBottom: '1px solid var(--border-subtle)',
                      background: 'var(--bg-surface)',
                    }}
                  >
                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'baseline',
                        gap: 8,
                        fontSize: 12,
                      }}
                    >
                      <span className="code-line-num">L{line.lineNumber}</span>
                      <code className="mono" style={{ color: 'var(--accent-primary)' }}>
                        {line.code}
                      </code>
                    </div>
                    <div
                      style={{
                        fontSize: 12,
                        color: 'var(--text-secondary)',
                        marginTop: 4,
                      }}
                    >
                      {line.explanation}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Notes */}
          {spec.details.length > 0 && (
            <div>
              <div className="kv-label" style={{ marginBottom: 6 }}>
                Implementation Details
              </div>
              <ul className="inspector-list">
                {spec.details.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
          )}
        </div>
      </Panel>
    </div>
  );
}
