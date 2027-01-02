import { useState } from 'react';
import { LossChart } from '../../components/charts/LossChart';
import { ChapterCodeBlock } from '../../components/education/ChapterCodeBlock';
import { ChapterLayout } from '../../components/education/ChapterLayout';
import { KnowledgeCheck } from '../../components/education/KnowledgeCheck';
import { MathExplainer } from '../../components/education/MathExplainer';
import { MetricCard } from '../../components/ui/MetricCard';
import { Panel } from '../../components/ui/Panel';
import {
  MODEL_CONFIG,
  TOTAL_TRAINABLE_PARAMS,
} from '../../data/modelSpec';
import {
  CORPUS_STATS,
  RECORDED_EXPERIMENTS,
} from '../../data/recordedExperiments';
import type { KnowledgeQuestion, SectionId } from '../../types/lab';

interface Chapter6Props {
  onNavigate: (section: SectionId) => void;
}

const QUESTIONS: KnowledgeQuestion[] = [
  {
    id: 'ch6-q1',
    question:
      'Before training (step 0), if the model predicts near-uniform probability 1/98 for every character in the vocabulary, roughly what cross-entropy loss do we expect?',
    options: [
      '−ln(1/98) = ln(98) ≈ 4.585',
      '0.0',
      '98.0',
      '1 / 98 ≈ 0.0102',
    ],
    correctIndex: 0,
    explanation:
      'Cross-entropy of a uniform distribution over 98 classes is −ln(1/98) ≈ 4.585. MiniGPT’s actual notebook log recorded Step 0 = 4.7043, right around random initialization.',
  },
  {
    id: 'ch6-q2',
    question:
      'Why does the training loop reshape logits (B, T, 98) into (B·T, 98) before calling F.cross_entropy?',
    options: [
      'Because PyTorch F.cross_entropy expects 2D (N, C) class scores paired with 1D (N,) integer target indices.',
      'To discard the batch dimension during training.',
      'Because AdamW only optimizes 2D tensors.',
      'To convert logits into character strings.',
    ],
    correctIndex: 0,
    explanation:
      'Every (b, t) slot predicts the next character y[b, t]. Flattening B and T computes the average cross-entropy across all B × T predictions in one call.',
  },
];

export function Chapter6ArchitectureTraining({ onNavigate }: Chapter6Props) {
  const [targetProb, setTargetProb] = useState(0.242);

  const crossEntropy = -Math.log(targetProb);
  const activeRun = RECORDED_EXPERIMENTS[0];

  return (
    <ChapterLayout
      chapterNumber={6}
      title="GPT Architecture and Training"
      description="Putting embeddings, four Transformer blocks, final LayerNorm, and the language head together — and training all 216,802 parameters with cross-entropy loss and AdamW."
      linkedLab="architecture"
      linkedLabLabel="Full Architecture Explorer"
      onNavigate={onNavigate}
    >
      {/* 1. Definition & Intuition */}
      <section id="sec-definition" className="chapter-section-block">
        <div className="chapter-step-tag">1 & 2 · Definition & Intuition</div>
        <div className="split-2">
          <div className="definition-callout">
            <div className="definition-label">Definition</div>
            <p className="prose-body">
              <strong>GPTLanguageModel</strong> stacks Token/Position
              Embeddings, 4 sequential <code className="mono">TransformerBlock</code>{' '}
              layers, a <code className="mono">final_norm</code>, and a linear{' '}
              <code className="mono">language_head</code> to output next-character
              logits <code className="mono">(B, T, 98)</code> trained by minimizing
              cross-entropy over shifted target sequences.
            </p>
          </div>
          <div className="definition-callout" style={{ borderLeftColor: 'var(--accent-blue)' }}>
            <div className="definition-label" style={{ color: 'var(--accent-blue)' }}>
              Intuition — Next-Character Prediction as Self-Supervision
            </div>
            <p className="prose-body">
              Every position <code className="mono">t</code> in a 64-character
              window predicts character <code className="mono">t + 1</code>. That
              gives <code className="mono">B × T</code> simultaneous supervised
              training signals per batch without manual labeling, driving loss
              from <code className="mono">4.7043</code> down to{' '}
              <code className="mono">1.4181</code> (train) /{' '}
              <code className="mono">1.4892</code> (val).
            </p>
          </div>
        </div>
      </section>

      {/* 2. Mathematics */}
      <section id="sec-math" className="chapter-section-block">
        <div className="chapter-step-tag">3 · Mathematics</div>
        <Panel
          title="Language Head Logits & Cross-Entropy Loss"
          subtitle="Objective minimized over 10,000 AdamW steps"
          badge="structural"
        >
          <MathExplainer
            formula="logits = LN_final(Blocks(E_tok + E_pos)) W_lmᵀ + b_lm   →   L = −(1 / BT) ∑ ln softmax(logits)_{b, t, y_{b,t}}"
            variables={[
              { symbol: 'logits', shape: '(B, T, 98)', meaning: 'Unnormalized next-character scores at each sequence position.' },
              { symbol: 'y_{b,t}', shape: 'int ∈ [0, 97]', meaning: 'True next character shifted by +1 relative to input idx.' },
              { symbol: 'L', shape: 'scalar', meaning: 'Mean negative log-likelihood (cross-entropy) across all B·T predictions.' },
            ]}
          />
        </Panel>
      </section>

      {/* 3. Visualization & Tensor Shapes */}
      <section id="sec-visual" className="chapter-section-block">
        <div className="chapter-step-tag">4 & 5 · Recorded Training Progress & Model Specs</div>

        <div className="metric-grid">
          <MetricCard
            label="Trainable Parameters"
            value={TOTAL_TRAINABLE_PARAMS.toLocaleString()}
            sub="64d · 4H · 4L · V=98"
          />
          <MetricCard
            label="Training Iterations"
            value={MODEL_CONFIG.iteration.toLocaleString()}
            sub="AdamW · lr = 0.001"
          />
          <MetricCard
            label="Final Train Loss"
            value={activeRun.finalTrainLoss.toFixed(4)}
            sub="Step 0: 4.7043"
          />
          <MetricCard
            label="Final Val Loss"
            value={activeRun.finalValLoss.toFixed(4)}
            sub={`${CORPUS_STATS.valCharacters.toLocaleString()} val chars`}
          />
        </div>

        <Panel
          title="Recorded Notebook Loss Trajectory (0 → 10,000 Steps)"
          subtitle="Verbatim metrics from notebooks/02_transformer_from_scratch.ipynb"
          badge="recorded"
          actions={
            <button
              type="button"
              className="btn"
              onClick={() => onNavigate('architecture')}
            >
              Inspect Full React Flow Graph
            </button>
          }
        >
          <LossChart
            runs={RECORDED_EXPERIMENTS}
            selectedIds={['gpt-64d-4l', 'gpt-32d-2l', 'bigram-baseline']}
          />
        </Panel>
      </section>

      {/* 4. PyTorch Code */}
      <section id="sec-code" className="chapter-section-block">
        <div className="chapter-step-tag">6 & 7 · PyTorch Implementation & Line-by-Line Explanation</div>
        <div className="split-2">
          <ChapterCodeBlock
            title="GPTLanguageModel.forward"
            filePath="app/model.py"
            lineRange="L136–L152"
            onJumpToArchitecture={() => onNavigate('architecture')}
            lines={[
              {
                lineNumber: 139,
                code: 'token_embeddings = self.token_embedding_table(idx)',
                explanation: 'Maps (B, T) token IDs → (B, T, 64).',
                targetNodeId: 'token_emb',
              },
              {
                lineNumber: 145,
                code: 'x = token_embeddings + position_embeddings',
                explanation: 'Adds positional embeddings (T, 64) → (B, T, 64).',
                targetNodeId: 'emb_add',
              },
              {
                lineNumber: 147,
                code: 'x = self.blocks(x)',
                explanation: 'Passes through 4 stacked TransformerBlock modules.',
                targetNodeId: 'block_0',
              },
              {
                lineNumber: 149,
                code: 'x = self.final_norm(x)',
                explanation: 'Final LayerNorm across 64 channels.',
                targetNodeId: 'final_norm',
              },
              {
                lineNumber: 151,
                code: 'logits = self.language_head(x)',
                explanation: 'Projects hidden states → (B, T, 98) vocabulary logits.',
                targetNodeId: 'lm_head',
              },
            ]}
          />

          <ChapterCodeBlock
            title="Training Loop & Loss Calculation"
            filePath="notebooks/02_transformer_from_scratch.ipynb"
            lineRange="Cell 72 & 77"
            lines={[
              {
                lineNumber: 1,
                code: 'optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)',
                explanation: 'Initializes AdamW adaptive optimizer with decoupled weight decay.',
              },
              {
                lineNumber: 2,
                code: 'xb, yb = get_batch(train_data, block_size, batch_size)',
                explanation: 'Samples random 64-char windows xb and +1 shifted targets yb.',
              },
              {
                lineNumber: 3,
                code: 'logits = model(xb)',
                explanation: 'Runs forward pass producing (B, T, 98) predictions.',
              },
              {
                lineNumber: 4,
                code: 'loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))',
                explanation: 'Flattens predictions and targets to compute mean cross-entropy.',
              },
              {
                lineNumber: 5,
                code: 'optimizer.zero_grad(); loss.backward(); optimizer.step()',
                explanation: 'Clears stale gradients, computes ∂L/∂θ, and updates parameters.',
              },
            ]}
          />
        </div>
      </section>

      {/* 5. Experiment & Quiz */}
      <section id="sec-experiment" className="chapter-section-block">
        <div className="chapter-step-tag">8 · Cross-Entropy Loss Experiment & Knowledge Check</div>
        <Panel
          title="Interactive Cross-Entropy Calculator (−ln p_target)"
          subtitle="Compare random 98-class guessing (p=1/98) against MiniGPT’s final train loss (1.4181)"
          badge="sample"
          badgeLabel="Conceptual Demo"
        >
          <div className="stack-md">
            <div>
              <div className="field-label">
                <span>Model probability assigned to true next character p_target</span>
                <span className="mono">{(targetProb * 100).toFixed(2)}% (p = {targetProb.toFixed(4)})</span>
              </div>
              <input
                type="range"
                className="range-input"
                min={0.01}
                max={0.99}
                step={0.005}
                value={targetProb}
                onChange={(e) => setTargetProb(Number(e.target.value))}
              />
            </div>

            <div className="metric-grid">
              <MetricCard
                label="Computed Loss −ln(p)"
                value={crossEntropy.toFixed(4)}
                sub="Lower = higher confidence on true char"
              />
              <MetricCard
                label="Uniform 98-Char Baseline"
                value="4.5850"
                sub="p = 1/98 = 1.02%"
              />
              <MetricCard
                label="Trained Model Mean"
                value="1.4181"
                sub="Corresponds to geometric mean p ≈ 24.2%"
              />
            </div>
          </div>
        </Panel>

        <KnowledgeCheck questions={QUESTIONS} />
      </section>
    </ChapterLayout>
  );
}
