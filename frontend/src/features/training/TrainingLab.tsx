import { useState } from 'react';
import {
  FinalLossComparisonChart,
  LossChart,
} from '../../components/charts/LossChart';
import { MetricCard } from '../../components/ui/MetricCard';
import { Panel } from '../../components/ui/Panel';
import {
  CORPUS_STATS,
  RECORDED_EXPERIMENTS,
} from '../../data/recordedExperiments';

export function TrainingLab() {
  const [selectedIds, setSelectedIds] = useState<string[]>([
    'gpt-64d-4l',
    'gpt-32d-2l',
    'bigram-baseline',
  ]);

  const toggleRun = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id)
        ? prev.length > 1
          ? prev.filter((item) => item !== id)
          : prev
        : [...prev, id]
    );
  };

  const activeRun = RECORDED_EXPERIMENTS[0];

  return (
    <div className="stack-lg">
      <header className="page-header">
        <div>
          <div className="page-eyebrow">Experiment History & Metrics</div>
          <h1 className="page-title">Training Lab</h1>
          <p className="page-desc">
            Recorded training trajectories, final train/validation cross-entropy
            losses, model configurations, and corpus splits extracted verbatim
            from{' '}
            <code className="mono">
              notebooks/02_transformer_from_scratch.ipynb
            </code>
            .
          </p>
        </div>
      </header>

      <div className="notice recorded">
        <div>
          <strong>Recorded Log:</strong> Live training endpoints are not part
          of <code className="mono">app/main.py</code> yet. All curves and
          metrics below come directly from saved notebook outputs with zero
          synthetic measurements.
        </div>
      </div>

      <div className="metric-grid">
        <MetricCard
          label="Active Train Loss"
          value={activeRun.finalTrainLoss.toFixed(4)}
          sub="64d / 4L @ 10,000 steps"
        />
        <MetricCard
          label="Active Val Loss"
          value={activeRun.finalValLoss.toFixed(4)}
          sub="Δ vs Bigram: −0.8880"
        />
        <MetricCard
          label="Dataset Characters"
          value={CORPUS_STATS.totalCharacters.toLocaleString()}
          sub={`${CORPUS_STATS.uniqueBooks} books · ${CORPUS_STATS.records} records`}
        />
        <MetricCard
          label="Train / Val Split"
          value="81% / 19%"
          sub={`${CORPUS_STATS.trainCharacters.toLocaleString()} / ${CORPUS_STATS.valCharacters.toLocaleString()}`}
        />
      </div>

      <Panel
        title="Training Loss Trajectory"
        subtitle="Cross-entropy loss (steps 0 → 10,000)"
        badge="recorded"
        actions={
          <div style={{ display: 'flex', gap: 12, flexWrap: 'wrap' }}>
            {RECORDED_EXPERIMENTS.map((run) => (
              <label key={run.id} className="checkbox-toggle">
                <input
                  type="checkbox"
                  checked={selectedIds.includes(run.id)}
                  onChange={() => toggleRun(run.id)}
                />
                <span>{run.name}</span>
              </label>
            ))}
          </div>
        }
      >
        <LossChart runs={RECORDED_EXPERIMENTS} selectedIds={selectedIds} />
      </Panel>

      <div className="split-2">
        <Panel
          title="Final Train vs. Validation Loss"
          subtitle="estimate_loss() comparison across saved runs"
          badge="recorded"
        >
          <FinalLossComparisonChart runs={RECORDED_EXPERIMENTS} />
        </Panel>

        <Panel
          title="Future Training Telemetry Contract"
          subtitle="Planned endpoint (requires backend approval)"
          badge="structural"
          badgeLabel="Planned API"
        >
          <div className="stack-md">
            <p style={{ margin: 0, color: 'var(--text-secondary)', fontSize: 13 }}>
              Ready to bind to live backend training runs when you expose a
              read-only experiment endpoint in{' '}
              <code className="mono">app/main.py</code>:
            </p>
            <pre className="schema-block">
{`GET /training/experiments
→ 200 OK:
{
  "runs": [
    {
      "id": "minigpt_64d_4layer",
      "config": { "vocab_size": 98, "embedding_dim": 64, "block_size": 64, "num_heads": 4, "num_layers": 4, "learning_rate": 0.001 },
      "iterations": 10000,
      "final_train_loss": 1.4181,
      "final_val_loss": 1.4892
    }
  ]
}`}
            </pre>
          </div>
        </Panel>
      </div>

      <Panel
        title="Experiment Comparison Matrix"
        subtitle="All recorded configurations"
        badge="recorded"
        tight
      >
        <div className="lab-table-wrap">
          <table className="lab-table">
            <thead>
              <tr>
                <th>Experiment</th>
                <th>Status</th>
                <th>d / H / L</th>
                <th>Trainable Params</th>
                <th>LR · Steps</th>
                <th>Final Train</th>
                <th>Final Val</th>
              </tr>
            </thead>
            <tbody>
              {RECORDED_EXPERIMENTS.map((run) => (
                <tr
                  key={run.id}
                  className={selectedIds.includes(run.id) ? 'active-row' : ''}
                >
                  <td>
                    <div style={{ fontWeight: 600 }}>{run.name}</div>
                    <div
                      className="mono"
                      style={{ fontSize: 11, color: 'var(--text-muted)' }}
                    >
                      {run.checkpointFile ?? run.architecture}
                    </div>
                  </td>
                  <td>
                    <span className={`status-pill ${run.status}`}>
                      {run.status === 'active_checkpoint'
                        ? 'active ckpt'
                        : run.status}
                    </span>
                  </td>
                  <td className="mono">
                    {run.embeddingDim
                      ? `${run.embeddingDim} / ${run.numHeads} / ${run.numLayers}`
                      : '—'}
                  </td>
                  <td className="mono">
                    {run.trainableParams.toLocaleString()}
                  </td>
                  <td className="mono" style={{ color: 'var(--text-secondary)' }}>
                    {run.learningRate} · {run.iterations ?? '—'}
                  </td>
                  <td className="mono" style={{ color: 'var(--accent-primary)', fontWeight: 600 }}>
                    {run.finalTrainLoss.toFixed(4)}
                  </td>
                  <td className="mono" style={{ color: 'var(--accent-blue)', fontWeight: 600 }}>
                    {run.finalValLoss.toFixed(4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}
