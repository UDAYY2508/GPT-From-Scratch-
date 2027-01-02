import { useMemo, useState } from 'react';
import { ChapterCodeBlock } from '../../components/education/ChapterCodeBlock';
import { ChapterLayout } from '../../components/education/ChapterLayout';
import { KnowledgeCheck } from '../../components/education/KnowledgeCheck';
import { MathExplainer } from '../../components/education/MathExplainer';
import { HeatmapMatrix } from '../../components/matrices/HeatmapMatrix';
import { MetricCard } from '../../components/ui/MetricCard';
import { Panel } from '../../components/ui/Panel';
import { MODEL_CONFIG } from '../../data/modelSpec';
import {
  SAMPLE_TOKENS,
  buildSampleAttentionHead,
} from '../../data/sampleTensors';
import type { KnowledgeQuestion, SectionId } from '../../types/lab';

interface Chapter4MultiHeadProps {
  onNavigate: (section: SectionId) => void;
}

const QUESTIONS: KnowledgeQuestion[] = [
  {
    id: 'ch4-q1',
    question:
      'In MultiHeadAttention with embedding_dim=64 and num_heads=4, why does torch.cat(head_outputs, dim=-1) restore width 64?',
    options: [
      'Because 4 heads × head_size (16) concatenated along the last dimension equals 64.',
      'Because torch.cat averages the 4 heads together.',
      'Because each head outputs 64 dimensions and torch.cat crops them.',
      'Because self.projection expands 16 dimensions to 64.',
    ],
    correctIndex: 0,
    explanation:
      'head_size = 64 // 4 = 16. Concatenating 4 tensors of shape (B, T, 16) along dim=-1 produces (B, T, 64), matching the residual stream.',
  },
  {
    id: 'ch4-q2',
    question:
      'What role does self.projection = nn.Linear(64, 64) play right after concatenating the 4 heads?',
    options: [
      'It drops the causal mask.',
      'It linearly mixes information discovered independently across all 4 attention heads before adding back to x.',
      'It maps 64 channels to the 98 vocabulary classes.',
      'It converts logits into probabilities.',
    ],
    correctIndex: 1,
    explanation:
      'Without self.projection, each 16-d slice from heads 0..3 would remain isolated. The (64 → 64) linear layer lets features across heads interact.',
  },
];

export function Chapter4MultiHead({ onNavigate }: Chapter4MultiHeadProps) {
  const [simHeads, setSimHeads] = useState<number>(4);

  const heads = useMemo(
    () =>
      Array.from({ length: MODEL_CONFIG.num_heads }, (_, h) =>
        buildSampleAttentionHead(0, h, SAMPLE_TOKENS.length)
      ),
    []
  );

  const simHeadSize = MODEL_CONFIG.embedding_dim / simHeads;
  const qkvParamsPerHead = 3 * (MODEL_CONFIG.embedding_dim * simHeadSize + simHeadSize);
  const totalQkvParams = simHeads * qkvParamsPerHead;
  const projParams = MODEL_CONFIG.embedding_dim * MODEL_CONFIG.embedding_dim + MODEL_CONFIG.embedding_dim;

  return (
    <ChapterLayout
      chapterNumber={4}
      title="Multi-Head Attention"
      description="Why MiniGPT splits 64 channels across 4 independent 16-d attention heads, concatenates their outputs, and blends them with a learned projection."
      linkedLab="attention"
      linkedLabLabel="Attention Explorer"
      onNavigate={onNavigate}
    >
      {/* 1. Definition & Intuition */}
      <section id="sec-definition" className="chapter-section-block">
        <div className="chapter-step-tag">1 & 2 · Definition & Intuition</div>
        <div className="split-2">
          <div className="definition-callout">
            <div className="definition-label">Definition</div>
            <p className="prose-body">
              <strong>Multi-Head Attention</strong> runs{' '}
              <code className="mono">H = 4</code> parallel{' '}
              <code className="mono">SelfAttentionHead</code> instances on the
              same input, concatenates their outputs along the channel axis, and
              applies a linear output projection.
            </p>
          </div>
          <div className="definition-callout" style={{ borderLeftColor: 'var(--accent-blue)' }}>
            <div className="definition-label" style={{ color: 'var(--accent-blue)' }}>
              Intuition — Multiple Subspaces in Parallel
            </div>
            <p className="prose-body">
              One attention head computes a single probability weighting per
              token, forcing different patterns to compete inside one softmax.
              Four parallel heads allow the block to simultaneously track
              immediate preceding letters, word boundaries, and punctuation cues.
            </p>
          </div>
        </div>
      </section>

      {/* 2. Mathematics */}
      <section id="sec-math" className="chapter-section-block">
        <div className="chapter-step-tag">3 · Mathematics</div>
        <Panel
          title="Head Splitting, Concatenation & Output Projection"
          subtitle="MultiHeadAttention equations"
          badge="structural"
        >
          <MathExplainer
            formula="MHA(x) = Concat(head₀, head₁, head₂, head₃) W_Oᵀ + b_O,   d_head = d / H = 16"
            variables={[
              { symbol: 'head_h', shape: '(B, T, 16)', meaning: 'Output of SelfAttentionHead h ∈ {0, 1, 2, 3}.' },
              { symbol: 'Concat', shape: '(B, T, 64)', meaning: 'torch.cat(head_outputs, dim=-1) joining 4 × 16 = 64 dims.' },
              { symbol: 'W_O, b_O', shape: '(64, 64), (64,)', meaning: 'self.projection parameters (4,160) mixing across all 4 heads.' },
            ]}
          />
        </Panel>
      </section>

      {/* 3. Visualization */}
      <section id="sec-visual" className="chapter-section-block">
        <div className="chapter-step-tag">4 & 5 · Parallel Head Subspaces & Dimensions</div>
        <Panel
          title="Block 1 — All 4 Attention Heads Side-by-Side"
          subtitle="Each head learns its own Q, K, V projections and softmax pattern"
          badge="sample"
        >
          <div className="head-mini-grid">
            {heads.map((head) => (
              <div className="head-mini-card" key={head.headIndex}>
                <div className="head-mini-title">
                  <span style={{ fontWeight: 700, color: 'var(--text-primary)' }}>
                    Head {head.headIndex}
                  </span>
                  <span style={{ color: 'var(--accent-blue)' }}>
                    (B, T, 16)
                  </span>
                </div>
                <HeatmapMatrix
                  values={head.weightsMasked}
                  rowLabels={SAMPLE_TOKENS}
                  colLabels={SAMPLE_TOKENS}
                  colorMode="attention"
                  min={0}
                  max={1}
                  cellSize={22}
                  showNumbers={false}
                />
              </div>
            ))}
          </div>
        </Panel>
      </section>

      {/* 4. PyTorch Code */}
      <section id="sec-code" className="chapter-section-block">
        <div className="chapter-step-tag">6 & 7 · PyTorch Implementation & Line-by-Line Explanation</div>
        <ChapterCodeBlock
          title="MultiHeadAttention Class"
          filePath="app/model.py"
          lineRange="L40–L58"
          lines={[
            {
              lineNumber: 44,
              code: 'head_size = embedding_dim // num_heads',
              explanation: 'Divides 64 channels evenly across 4 heads → head_size = 16.',
            },
            {
              lineNumber: 46,
              code: 'self.heads = nn.ModuleList([SelfAttentionHead(...) for _ in range(num_heads)])',
              explanation: 'Registers 4 independent SelfAttentionHead modules.',
            },
            {
              lineNumber: 48,
              code: 'self.projection = nn.Linear(embedding_dim, embedding_dim)',
              explanation: 'Adds 64 × 64 + 64 = 4,160 parameters to mix concatenated heads.',
            },
            {
              lineNumber: 51,
              code: 'head_outputs = [head(x) for head in self.heads]',
              explanation: 'Runs all 4 heads on input x → four (B, T, 16) tensors.',
            },
            {
              lineNumber: 53,
              code: 'combined_output = torch.cat(head_outputs, dim=-1)',
              explanation: 'Concatenates channels back to (B, T, 64).',
            },
            {
              lineNumber: 55,
              code: 'output = self.projection(combined_output)',
              explanation: 'Applies output mixing linear layer → (B, T, 64).',
            },
          ]}
        />
      </section>

      {/* 5. Experiment & Quiz */}
      <section id="sec-experiment" className="chapter-section-block">
        <div className="chapter-step-tag">8 · Head Split Experiment & Knowledge Check</div>
        <Panel
          title="Head Allocation Explorer (Fixed d = 64)"
          subtitle="Compare how head count H trades off against per-head subspace width"
          badge="structural"
        >
          <div className="stack-md">
            <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
              <span className="mono" style={{ fontSize: 13, fontWeight: 600 }}>
                Select Head Count H:
              </span>
              <div className="segmented">
                {[1, 2, 4, 8].map((h) => (
                  <button
                    key={h}
                    type="button"
                    className={simHeads === h ? 'active' : ''}
                    onClick={() => setSimHeads(h)}
                  >
                    {h} {h === 4 ? '(MiniGPT)' : h === 1 ? 'head' : 'heads'}
                  </button>
                ))}
              </div>
            </div>

            <div className="metric-grid">
              <MetricCard label="head_size (64 / H)" value={simHeadSize} sub={`√d_k = ${Math.sqrt(simHeadSize).toFixed(2)}`} />
              <MetricCard label="Q/K/V Params per Head" value={qkvParamsPerHead.toLocaleString()} sub="3 × (64·d_h + d_h)" />
              <MetricCard label="Total Q/K/V Params" value={totalQkvParams.toLocaleString()} sub={`${simHeads} heads combined`} />
              <MetricCard label="Output Projection" value={projParams.toLocaleString()} sub="Linear(64, 64) constant" />
            </div>
          </div>
        </Panel>

        <KnowledgeCheck questions={QUESTIONS} />
      </section>
    </ChapterLayout>
  );
}
