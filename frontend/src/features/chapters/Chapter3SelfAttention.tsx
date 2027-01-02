import { useMemo, useState } from 'react';
import { ChapterCodeBlock } from '../../components/education/ChapterCodeBlock';
import { ChapterLayout } from '../../components/education/ChapterLayout';
import { KnowledgeCheck } from '../../components/education/KnowledgeCheck';
import { MathExplainer } from '../../components/education/MathExplainer';
import { HeatmapMatrix } from '../../components/matrices/HeatmapMatrix';
import { MetricCard } from '../../components/ui/MetricCard';
import { Panel } from '../../components/ui/Panel';
import {
  SAMPLE_TOKENS,
  buildSampleAttentionHead,
} from '../../data/sampleTensors';
import type { KnowledgeQuestion, SectionId } from '../../types/lab';

interface Chapter3SelfAttentionProps {
  onNavigate: (section: SectionId) => void;
}

type StepKey = 'q' | 'k' | 'v' | 'raw' | 'scaled' | 'weights' | 'output';

const QUESTIONS: KnowledgeQuestion[] = [
  {
    id: 'ch3-q1',
    question:
      'In SelfAttentionHead.forward, why is K transposed via K.transpose(-2, -1) before multiplying Q @ Kᵀ?',
    options: [
      'To turn (B, T, 16) into (B, 16, T) so multiplying with Q (B, T, 16) yields pairwise token scores (B, T, T).',
      'To reduce the embedding dimension from 64 to 16.',
      'To replace missing values in tril with zeros.',
      'Because PyTorch only supports matrix multiplication on 2D tensors.',
    ],
    correctIndex: 0,
    explanation:
      'Matrix multiplication contracts the trailing axis of Q (16) with the penultimate axis of Kᵀ (16), producing a T × T matrix of query-key dot products.',
  },
  {
    id: 'ch3-q2',
    question:
      'Under causal masking, what values appear in row 2 (0-indexed, 3rd token) of the softmax attention weights matrix?',
    options: [
      'Non-zero probabilities at columns 0, 1, 2 (summing to 1.0) and exact 0.0 for columns ≥ 3.',
      'Uniform probabilities across all columns 0..T−1.',
      'Negative weights for future tokens.',
      'Only column 2 is allowed to be non-zero.',
    ],
    correctIndex: 0,
    explanation:
      'Token t=2 can attend to t=0, 1, and 2 (j ≤ 2). Future positions j ≥ 3 were masked to −inf before softmax, so exp(−inf) = 0.0.',
  },
];

export function Chapter3SelfAttention({
  onNavigate,
}: Chapter3SelfAttentionProps) {
  const [step, setStep] = useState<StepKey>('weights');
  const [causalMask, setCausalMask] = useState(true);
  const [hoverInfo, setHoverInfo] = useState<{
    row: number;
    col: number;
    value: number | null;
  } | null>(null);

  const head = useMemo(
    () => buildSampleAttentionHead(0, 0, SAMPLE_TOKENS.length),
    []
  );

  const isSquare = step === 'raw' || step === 'scaled' || step === 'weights';
  const values: (number | null)[][] =
    step === 'q'
      ? head.q
      : step === 'k'
      ? head.k
      : step === 'v'
      ? head.v
      : step === 'raw'
      ? head.scoresRaw
      : step === 'scaled'
      ? causalMask
        ? head.scoresMasked
        : head.scoresScaled
      : step === 'weights'
      ? causalMask
        ? head.weightsMasked
        : head.weightsUnmasked
      : head.output;

  const rowLabels = SAMPLE_TOKENS.map((t, i) => `${i}:${t}`);
  const colLabels = isSquare
    ? SAMPLE_TOKENS.map((t, i) => `${i}:${t}`)
    : Array.from({ length: head.headSize }, (_, i) => `d${i}`);

  return (
    <ChapterLayout
      chapterNumber={3}
      title="Self-Attention"
      description="How a causal attention head lets each token query earlier positions in the sequence, weight their relevance with scaled dot-products and softmax, and aggregate Value vectors."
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
              <strong>Causal Self-Attention</strong> transforms a sequence of
              token vectors <code className="mono">x (B, T, 64)</code> into
              contextualized vectors <code className="mono">(B, T, 16)</code>{' '}
              where each position computes a data-dependent weighted average of
              current and earlier Value vectors.
            </p>
          </div>
          <div className="definition-callout" style={{ borderLeftColor: 'var(--accent-blue)' }}>
            <div className="definition-label" style={{ color: 'var(--accent-blue)' }}>
              Intuition — Query, Key & Value
            </div>
            <p className="prose-body">
              Think of each token projecting three specialized views: a{' '}
              <strong>Query</strong> ("what pattern am I looking for?"), a{' '}
              <strong>Key</strong> ("what pattern do I represent?"), and a{' '}
              <strong>Value</strong> ("what information do I pass along if
              matched?").
            </p>
          </div>
        </div>
      </section>

      {/* 2. Mathematics */}
      <section id="sec-math" className="chapter-section-block">
        <div className="chapter-step-tag">3 · Mathematics</div>
        <Panel
          title="Scaled Causal Dot-Product Attention"
          subtitle="Exact equation implemented in SelfAttentionHead.forward"
          badge="structural"
        >
          <MathExplainer
            formula="Attention(Q, K, V) = softmax( mask_tril( Q Kᵀ / √d_k ) ) V"
            variables={[
              { symbol: 'Q, K, V', shape: '(B, T, 16)', meaning: 'Linear projections of normalized input x (64 → 16 per head).' },
              { symbol: 'Q Kᵀ', shape: '(B, T, T)', meaning: 'Pairwise dot-product scores measuring Query-Key alignment.' },
              { symbol: '√d_k', shape: '√16 = 4.0', meaning: 'Variance stabilizer keeping score magnitudes moderate before softmax.' },
              { symbol: 'mask_tril', shape: '(T, T)', meaning: 'Sets future upper-triangle entries (j > i) to −∞ so exp(−∞) = 0.' },
              { symbol: 'weights', shape: '(B, T, T)', meaning: 'Row-wise probability distribution summing to 1.0 over j ≤ i.' },
              { symbol: 'weights · V', shape: '(B, T, 16)', meaning: 'Weighted blend of past/present Value vectors.' },
            ]}
            intuition="Dividing by √d_k keeps pre-softmax variance ~1 regardless of head width, preventing tiny softmax gradients during training."
          />
        </Panel>
      </section>

      {/* 3. Visualization & Tensor Shapes */}
      <section id="sec-visual" className="chapter-section-block">
        <div className="chapter-step-tag">4 & 5 · Interactive Attention Matrix & Dimensions</div>

        <div className="metric-grid">
          <MetricCard label="Input Stream x" value="(B, T, 64)" sub="From layer_norm1" />
          <MetricCard label="Q, K, V Projections" value="(B, T, 16)" sub="head_size = 64 // 4" />
          <MetricCard label="Score & Weight Matrix" value="(B, T, T)" sub="Causal tril[:T, :T]" />
          <MetricCard label="Single Head Output" value="(B, T, 16)" sub="weights @ V" />
        </div>

        <Panel
          title="Step-by-Step Self-Attention Matrix Explorer"
          subtitle="Block 1 · Head 0 · Sequence 'Alice wa'"
          badge="sample"
          actions={
            <label className="checkbox-toggle">
              <input
                type="checkbox"
                checked={causalMask}
                onChange={(e) => setCausalMask(e.target.checked)}
              />
              Apply causal tril mask (j ≤ i)
            </label>
          }
        >
          <div className="stack-md">
            <div className="segmented">
              {(
                [
                  ['q', '1. Q'],
                  ['k', '2. K'],
                  ['v', '3. V'],
                  ['raw', '4. Q@Kᵀ'],
                  ['scaled', '5. Scaled+Mask'],
                  ['weights', '6. Softmax'],
                  ['output', '7. weights@V'],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  className={step === key ? 'active' : ''}
                  onClick={() => setStep(key)}
                >
                  {label}
                </button>
              ))}
            </div>

            <HeatmapMatrix
              values={values}
              rowLabels={rowLabels}
              colLabels={colLabels}
              colorMode={step === 'weights' ? 'attention' : 'diverging'}
              min={step === 'weights' ? 0 : undefined}
              max={step === 'weights' ? 1 : undefined}
              cellSize={isSquare ? 44 : 34}
              onCellHover={setHoverInfo}
            />

            <div className="hover-readout">
              <span>
                {hoverInfo
                  ? isSquare
                    ? `Query "${SAMPLE_TOKENS[hoverInfo.row]}" (pos ${hoverInfo.row}) → Key "${SAMPLE_TOKENS[hoverInfo.col]}" (pos ${hoverInfo.col}) = ${
                        hoverInfo.value === null
                          ? '−inf (future masked)'
                          : hoverInfo.value.toFixed(4)
                      }`
                    : `Pos ${hoverInfo.row} ("${SAMPLE_TOKENS[hoverInfo.row]}"), dim d${hoverInfo.col} = ${
                        hoverInfo.value === null ? '−inf' : hoverInfo.value.toFixed(4)
                      }`
                  : 'Hover any cell to trace query-to-key alignment or vector channel values.'}
              </span>
              <span style={{ color: 'var(--status-sample-text)' }}>
                SAMPLE DATA · consistent in-browser math
              </span>
            </div>
          </div>
        </Panel>
      </section>

      {/* 4. PyTorch Code */}
      <section id="sec-code" className="chapter-section-block">
        <div className="chapter-step-tag">6 & 7 · PyTorch Implementation & Line-by-Line Explanation</div>
        <ChapterCodeBlock
          title="SelfAttentionHead Implementation"
          filePath="app/model.py"
          lineRange="L6–L38"
          lines={[
            {
              lineNumber: 23,
              code: 'K = self.key(x); Q = self.query(x); V = self.value(x)',
              explanation: 'Projects input (B, T, 64) into Key, Query, and Value tensors of shape (B, T, 16).',
            },
            {
              lineNumber: 27,
              code: 'scores = Q @ K.transpose(-2, -1)',
              explanation: 'Computes pairwise dot products → raw score matrix (B, T, T).',
            },
            {
              lineNumber: 28,
              code: 'scores = scores / (K.shape[-1] ** 0.5)',
              explanation: 'Divides by √16 = 4.0 to normalize variance before softmax.',
            },
            {
              lineNumber: 30,
              code: 'scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))',
              explanation: 'Sets upper-triangular future entries (j > i) to −inf.',
            },
            {
              lineNumber: 35,
              code: 'weights = torch.softmax(scores, dim=-1)',
              explanation: 'Normalizes each query row into causal probabilities summing to 1.0.',
            },
            {
              lineNumber: 37,
              code: 'output = weights @ V',
              explanation: 'Weighted sum of Value vectors → contextual output (B, T, 16).',
            },
          ]}
        />
      </section>

      {/* 5. Experiment & Quiz */}
      <section id="sec-experiment" className="chapter-section-block">
        <div className="chapter-step-tag">8 · Knowledge Check</div>
        <KnowledgeCheck questions={QUESTIONS} />
      </section>
    </ChapterLayout>
  );
}
