import { ArrowRight, BookOpen } from 'lucide-react';
import { MetricCard } from '../../components/ui/MetricCard';
import { Panel } from '../../components/ui/Panel';
import { CURRICULUM_CHAPTERS } from '../../data/curriculumSpec';
import {
  FFN_HIDDEN_DIM,
  HEAD_SIZE,
  MODEL_CONFIG,
  TOTAL_STATE_DICT_VALUES,
  TOTAL_TRAINABLE_PARAMS,
  TRIL_BUFFER_ELEMENTS,
} from '../../data/modelSpec';
import { CORPUS_STATS, RECORDED_EXPERIMENTS } from '../../data/recordedExperiments';
import type { ApiHealthStatus, SectionId } from '../../types/lab';

interface OverviewPageProps {
  apiStatus: ApiHealthStatus;
  onNavigate: (section: SectionId) => void;
}

export function OverviewPage({ apiStatus, onNavigate }: OverviewPageProps) {
  const activeRun = RECORDED_EXPERIMENTS[0];

  return (
    <div className="stack-lg">
      <header className="page-header">
        <div>
          <div className="page-eyebrow">Interactive Engineering Textbook</div>
          <h1 className="page-title">MiniGPT Learning & Research Platform</h1>
          <p className="page-desc">
            A progressive 7-chapter curriculum combined with interactive
            visualizers and live PyTorch inference. Follow information from
            neurons and character embeddings through self-attention, Transformer
            blocks, training curves, and autoregressive generation.
          </p>
        </div>
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => onNavigate('chapter-1')}
          >
            Begin Chapter 01
            <ArrowRight size={15} />
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => onNavigate('architecture')}
          >
            Open Architecture Explorer
          </button>
        </div>
      </header>

      <div className="metric-grid">
        <MetricCard
          label="Trainable Parameters"
          value={TOTAL_TRAINABLE_PARAMS.toLocaleString()}
          sub={`${TOTAL_STATE_DICT_VALUES.toLocaleString()} state_dict entries`}
        />
        <MetricCard
          label="Model Geometry"
          value={`${MODEL_CONFIG.embedding_dim}d · ${MODEL_CONFIG.num_heads}H · ${MODEL_CONFIG.num_layers}L`}
          sub={`head_size=${HEAD_SIZE} · FFN=${FFN_HIDDEN_DIM}`}
        />
        <MetricCard
          label="Context & Vocabulary"
          value={`${MODEL_CONFIG.block_size} / ${MODEL_CONFIG.vocab_size}`}
          sub={`${TRIL_BUFFER_ELEMENTS.toLocaleString()} causal tril buffers`}
        />
        <MetricCard
          label="Final Val Loss"
          value={activeRun.finalValLoss.toFixed(4)}
          sub={`Train ${activeRun.finalTrainLoss.toFixed(4)} @ ${MODEL_CONFIG.iteration.toLocaleString()} steps`}
        />
      </div>

      {/* Complete 7-Chapter Curriculum */}
      <Panel
        title="Curriculum Chapters (01–07)"
        subtitle="Definition · Intuition · Mathematics · Visualization · Shapes · PyTorch Code · Experiments"
        badge="structural"
        badgeLabel="7 Chapters"
      >
        <div className="chapter-roadmap-grid">
          {CURRICULUM_CHAPTERS.map((ch) => (
            <div
              key={ch.number}
              className={`chapter-card ${ch.number === 6 ? 'complete' : ''}`}
            >
              <div className="stack-sm">
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: 8,
                  }}
                >
                  <span
                    className="mono"
                    style={{
                      fontSize: 12,
                      fontWeight: 700,
                      color: 'var(--accent-primary)',
                    }}
                  >
                    CHAPTER 0{ch.number}
                  </span>
                  <span className="data-badge structural">Interactive</span>
                </div>

                <h3
                  style={{
                    margin: 0,
                    fontSize: 17,
                    fontWeight: 700,
                    color: 'var(--text-primary)',
                  }}
                >
                  {ch.title}
                </h3>

                <p
                  style={{
                    margin: 0,
                    fontSize: 13.5,
                    color: 'var(--text-secondary)',
                    lineHeight: 1.5,
                  }}
                >
                  {ch.subtitle}
                </p>

                <ul
                  style={{
                    margin: '4px 0 0',
                    paddingLeft: 18,
                    fontSize: 13,
                    color: 'var(--text-muted)',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: 3,
                  }}
                >
                  {ch.topics.map((topic) => (
                    <li key={topic}>{topic}</li>
                  ))}
                </ul>
              </div>

              <button
                type="button"
                className="btn"
                style={{ justifyContent: 'space-between', marginTop: 6 }}
                onClick={() => onNavigate(ch.sectionId)}
              >
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <BookOpen size={14} />
                  Read Chapter 0{ch.number}
                </span>
                <ArrowRight size={14} />
              </button>
            </div>
          ))}
        </div>
      </Panel>

      {/* Interactive Laboratories */}
      <div>
        <h2 className="chapter-section-heading" style={{ marginBottom: 12 }}>
          Interactive Laboratories
        </h2>
        <div className="overview-cards">
          <button
            type="button"
            className="module-link-card featured"
            onClick={() => onNavigate('architecture')}
          >
            <div className="stack-sm">
              <div className="module-link-top">
                <h3 className="module-link-title">Architecture Explorer</h3>
                <span className="data-badge structural">React Flow</span>
              </div>
              <p className="module-link-desc">
                Zoomable 11-step computational graph with expandable Transformer
                blocks, 10-step attention trace, and code-to-diagram jumps.
              </p>
            </div>
            <span className="module-link-cta">
              Open Architecture Explorer <ArrowRight size={14} />
            </span>
          </button>

          <button
            type="button"
            className="module-link-card"
            onClick={() => onNavigate('tensors')}
          >
            <div className="stack-sm">
              <div className="module-link-top">
                <h3 className="module-link-title">Tensor Visualizer</h3>
                <span className="data-badge structural">Shapes</span>
              </div>
              <p className="module-link-desc">
                Vary batch size (B) and sequence length (T ≤ 64) to track exact
                tensor shapes, broadcasting rules, and matrix slice previews.
              </p>
            </div>
            <span className="module-link-cta">
              Open Tensor Visualizer <ArrowRight size={14} />
            </span>
          </button>

          <button
            type="button"
            className="module-link-card"
            onClick={() => onNavigate('attention')}
          >
            <div className="stack-sm">
              <div className="module-link-top">
                <h3 className="module-link-title">Attention Explorer</h3>
                <span className="data-badge sample">Sample Data</span>
              </div>
              <p className="module-link-desc">
                Step through Q, K, V projections, scaled dot-products, causal
                masking, softmax probability distributions, and per-head outputs.
              </p>
            </div>
            <span className="module-link-cta">
              Open Attention Explorer <ArrowRight size={14} />
            </span>
          </button>

          <button
            type="button"
            className="module-link-card"
            onClick={() => onNavigate('training')}
          >
            <div className="stack-sm">
              <div className="module-link-top">
                <h3 className="module-link-title">Training Lab</h3>
                <span className="data-badge recorded">Recorded Log</span>
              </div>
              <p className="module-link-desc">
                Compare recorded Bigram, 32d/2L, and 64d/4L runs from your
                PyTorch training notebook with interactive Recharts curves.
              </p>
            </div>
            <span className="module-link-cta">
              Open Training Lab <ArrowRight size={14} />
            </span>
          </button>

          <button
            type="button"
            className="module-link-card"
            onClick={() => onNavigate('generation')}
          >
            <div className="stack-sm">
              <div className="module-link-top">
                <h3 className="module-link-title">Generation Playground</h3>
                <span className="data-badge live">Live API</span>
              </div>
              <p className="module-link-desc">
                Run autoregressive character generation directly against the
                FastAPI backend (<code className="mono">POST /generate</code>).
              </p>
            </div>
            <span className="module-link-cta">
              Open Generation Playground <ArrowRight size={14} />
            </span>
          </button>
        </div>
      </div>

      <div className="split-2">
        <Panel
          title="Checkpoint & Runtime Summary"
          subtitle={MODEL_CONFIG.checkpoint_name}
          badge="structural"
        >
          <div className="kv-grid">
            <div className="kv-box">
              <div className="kv-label">Model Class</div>
              <div className="kv-val">GPTLanguageModel</div>
            </div>
            <div className="kv-box">
              <div className="kv-label">Normalization</div>
              <div className="kv-val">Pre-LayerNorm (ε = 1e-5)</div>
            </div>
            <div className="kv-box">
              <div className="kv-label">FFN Nonlinearity</div>
              <div className="kv-val">ReLU (64 → 256 → 64)</div>
            </div>
            <div className="kv-box">
              <div className="kv-label">FastAPI Endpoint</div>
              <div className="kv-val">
                {apiStatus.baseUrl} ({apiStatus.state})
              </div>
            </div>
          </div>
        </Panel>

        <Panel
          title="Training Corpus Summary"
          subtitle="notebooks/02_transformer_from_scratch.ipynb"
          badge="recorded"
        >
          <div className="kv-grid">
            <div className="kv-box">
              <div className="kv-label">Corpus Size</div>
              <div className="kv-val">
                {CORPUS_STATS.totalCharacters.toLocaleString()} chars
              </div>
            </div>
            <div className="kv-box">
              <div className="kv-label">Source Texts</div>
              <div className="kv-val">
                {CORPUS_STATS.uniqueBooks} books ({CORPUS_STATS.records} records)
              </div>
            </div>
            <div className="kv-box">
              <div className="kv-label">Train Split</div>
              <div className="kv-val">
                {CORPUS_STATS.trainCharacters.toLocaleString()} chars
              </div>
            </div>
            <div className="kv-box">
              <div className="kv-label">Validation Split</div>
              <div className="kv-val">
                {CORPUS_STATS.valCharacters.toLocaleString()} chars
              </div>
            </div>
          </div>
        </Panel>
      </div>
    </div>
  );
}
