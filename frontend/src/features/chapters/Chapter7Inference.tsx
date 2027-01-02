import { useMemo, useState } from 'react';
import { Play } from 'lucide-react';
import { ChapterCodeBlock } from '../../components/education/ChapterCodeBlock';
import { ChapterLayout } from '../../components/education/ChapterLayout';
import { KnowledgeCheck } from '../../components/education/KnowledgeCheck';
import { MathExplainer } from '../../components/education/MathExplainer';
import { MetricCard } from '../../components/ui/MetricCard';
import { Panel } from '../../components/ui/Panel';
import { generateText } from '../../services/api';
import type { ApiHealthStatus, KnowledgeQuestion, SectionId } from '../../types/lab';

interface Chapter7Props {
  apiStatus: ApiHealthStatus;
  onNavigate: (section: SectionId) => void;
  onRefreshApi: () => void;
}

const SAMPLE_NEXT_LOGITS: { char: string; logit: number }[] = [
  { char: '␣', logit: 3.1 },
  { char: 'e', logit: 2.5 },
  { char: 't', logit: 1.9 },
  { char: 'a', logit: 1.3 },
  { char: 's', logit: 0.8 },
  { char: 'n', logit: 0.2 },
];

const QUESTIONS: KnowledgeQuestion[] = [
  {
    id: 'ch7-q1',
    question:
      'In GPTLanguageModel.generate(), why does the loop slice idx_cond = idx[:, -self.block_size:] before calling self(idx_cond)?',
    options: [
      'Because position_embedding_table and tril buffers have fixed maximum length block_size = 64.',
      'To reverse the prompt order.',
      'To remove all spaces from the prompt.',
      'To increase max_new_tokens automatically.',
    ],
    correctIndex: 0,
    explanation:
      'position_embedding_table has 64 rows (0..63) and tril has shape (64, 64). Cropping to the trailing 64 tokens lets MiniGPT keep generating indefinitely beyond 64 characters.',
  },
  {
    id: 'ch7-q2',
    question:
      'Conceptually, what does dividing logits by temperature T < 1.0 before softmax do to the sampling distribution?',
    options: [
      'Flattens probabilities toward uniform random selection.',
      'Amplifies logit gaps, concentrating probability mass on the highest-scoring tokens (more conservative/deterministic output).',
      'Doubles the sequence length T.',
      'Eliminates the language_head bias.',
    ],
    correctIndex: 1,
    explanation:
      'Dividing logits by T < 1 increases differences between logits before exponentiation, making softmax sharper. (Note: app/model.py currently samples with unscaled logits, equivalent to T = 1.0.)',
  },
];

export function Chapter7Inference({
  apiStatus,
  onNavigate,
  onRefreshApi,
}: Chapter7Props) {
  const [temperature, setTemperature] = useState(1.0);
  const [topK, setTopK] = useState(6);

  // Live POST /generate mini runner
  const [prompt, setPrompt] = useState('Alice was');
  const [output, setOutput] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const samplingView = useMemo(() => {
    const scaled = SAMPLE_NEXT_LOGITS.map((item, idx) => ({
      ...item,
      allowed: idx < topK,
      scaledLogit: item.logit / temperature,
    }));
    const valid = scaled.filter((s) => s.allowed);
    const maxL = Math.max(...valid.map((s) => s.scaledLogit));
    const exps = scaled.map((s) =>
      s.allowed ? Math.exp(s.scaledLogit - maxL) : 0
    );
    const sum = exps.reduce((a, b) => a + b, 0);
    return scaled.map((s, idx) => ({
      ...s,
      prob: sum > 0 ? exps[idx] / sum : 0,
    }));
  }, [temperature, topK]);

  const handleQuickGenerate = async () => {
    setLoading(true);
    setError('');
    try {
      const res = await generateText({ prompt, max_new_tokens: 120 });
      setOutput(res.generatedText);
      if (apiStatus.state === 'offline') onRefreshApi();
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Request failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <ChapterLayout
      chapterNumber={7}
      title="Inference and Text Generation"
      description="How MiniGPT generates characters autoregressively one step at a time, manages its 64-character context window, and how sampling strategies like temperature and top-k work."
      linkedLab="generation"
      linkedLabLabel="Generation Playground"
      onNavigate={onNavigate}
    >
      {/* 1. Definition & Intuition */}
      <section id="sec-definition" className="chapter-section-block">
        <div className="chapter-step-tag">1 & 2 · Definition & Intuition</div>
        <div className="split-2">
          <div className="definition-callout">
            <div className="definition-label">Definition</div>
            <p className="prose-body">
              <strong>Autoregressive generation</strong> runs the model in a
              loop: feed the current context window <code className="mono">idx[:, -64:]</code>,
              read the final time-step logits <code className="mono">logits[:, -1, :]</code>,
              apply <code className="mono">softmax</code>, sample one next
              character ID, and append it back to the sequence.
            </p>
          </div>
          <div className="definition-callout" style={{ borderLeftColor: 'var(--accent-blue)' }}>
            <div className="definition-label" style={{ color: 'var(--accent-blue)' }}>
              Intuition — Implemented vs. Conceptual Extensions
            </div>
            <p className="prose-body">
              Your current <code className="mono">app/model.py</code> uses pure
              multinomial sampling (<code className="mono">T = 1.0</code>).
              Techniques such as <strong>temperature scaling</strong>,{' '}
              <strong>top-k</strong>, and <strong>top-p (nucleus)</strong>{' '}
              filtering reshape the probability distribution prior to sampling
              to balance creativity vs. repetition.
            </p>
          </div>
        </div>
      </section>

      {/* 2. Mathematics */}
      <section id="sec-math" className="chapter-section-block">
        <div className="chapter-step-tag">3 · Mathematics</div>
        <Panel
          title="Next-Token Sampling & Conceptual Temperature Scaling"
          subtitle="Implemented in GPTLanguageModel.generate() (T = 1.0)"
          badge="structural"
        >
          <MathExplainer
            formula="P(x_{t+1} = v | x_{\le t}) = softmax( logits[:, -1, :] / T )_v     →     x_{t+1} ~ Multinomial(P)"
            variables={[
              { symbol: 'idx_cond', shape: '(B, min(t, 64))', meaning: 'Trailing context window sliced to respect block_size = 64.' },
              { symbol: 'logits[:, -1, :]', shape: '(B, 98)', meaning: 'Scores predicting the character right after the end of idx_cond.' },
              { symbol: 'T (conceptual)', shape: 'scalar > 0', meaning: 'Temperature: T=1.0 (MiniGPT default); T<1 sharpens peaks, T>1 flattens.' },
              { symbol: 'Top-k / Top-p', shape: 'conceptual', meaning: 'Restricts sampling pool to top k tokens or smallest set summing to ≥ p.' },
            ]}
          />
        </Panel>
      </section>

      {/* 3. Visualization & Tensor Shapes */}
      <section id="sec-visual" className="chapter-section-block">
        <div className="chapter-step-tag">4 & 5 · Autoregressive Shapes & Conceptual Sampling Demo</div>

        <div className="metric-grid">
          <MetricCard label="Context Crop" value="idx[:, -64:]" sub="Max block_size = 64" />
          <MetricCard label="Step Logits" value="(B, T, 98) → (B, 98)" sub="Last token slice" />
          <MetricCard label="Current Backend Strategy" value="Multinomial (T=1.0)" sub="torch.multinomial(probs, 1)" />
          <MetricCard label="Output Append" value="torch.cat(..., dim=1)" sub="Grows sequence by +1 per step" />
        </div>

        <div className="split-2">
          <Panel
            title="Conceptual Temperature & Top-K Explorer"
            subtitle="Not yet enabled in app/model.py — conceptual extension"
            badge="sample"
            badgeLabel="Conceptual Demo"
          >
            <div className="stack-md">
              <div>
                <div className="field-label">
                  <span>Temperature T</span>
                  <span className="mono">{temperature.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  className="range-input"
                  min={0.2}
                  max={2.0}
                  step={0.1}
                  value={temperature}
                  onChange={(e) => setTemperature(Number(e.target.value))}
                />
              </div>

              <div>
                <div className="field-label">
                  <span>Top-K Cutoff</span>
                  <span className="mono">
                    {topK === 6 ? 'All (no cutoff)' : `Top ${topK}`}
                  </span>
                </div>
                <input
                  type="range"
                  className="range-input"
                  min={1}
                  max={6}
                  step={1}
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                />
              </div>

              <div className="stack-sm">
                {samplingView.map((row) => (
                  <div className="prob-bar-row" key={row.char}>
                    <span>
                      <code className="mono" style={{ fontWeight: 700 }}>
                        {row.char}
                      </code>{' '}
                      <span style={{ color: 'var(--text-muted)', fontSize: 11 }}>
                        ({row.logit.toFixed(1)})
                      </span>
                    </span>
                    <div className="prob-bar-track">
                      <div
                        className={`prob-bar-fill ${row.allowed ? '' : 'filtered'}`}
                        style={{ width: `${(row.prob * 100).toFixed(1)}%` }}
                      />
                    </div>
                    <span style={{ textAlign: 'right', fontWeight: 600 }}>
                      {row.allowed ? `${(row.prob * 100).toFixed(1)}%` : 'masked'}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </Panel>

          <Panel
            title="Live FastAPI Inference Test"
            subtitle="Real output from POST /generate (T=1.0 multinomial)"
            badge="live"
          >
            <div className="stack-md">
              <div>
                <div className="field-label">
                  <label htmlFor="ch7-prompt">Prompt (characters from checkpoint vocab)</label>
                  <span>{prompt.length} chars</span>
                </div>
                <input
                  id="ch7-prompt"
                  type="text"
                  className="text-input"
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                />
              </div>

              <div style={{ display: 'flex', gap: 10 }}>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={loading || !prompt.trim()}
                  onClick={() => void handleQuickGenerate()}
                >
                  <Play size={14} />
                  {loading ? 'Generating 120 chars…' : 'Run Live Generation'}
                </button>
                <button
                  type="button"
                  className="btn"
                  onClick={() => onNavigate('generation')}
                >
                  Full Playground
                </button>
              </div>

              {error && <div className="notice error">{error}</div>}

              <div className="output-console" style={{ minHeight: 150 }}>
                {output || (
                  <span className="output-placeholder">
                    Click "Run Live Generation" to invoke your FastAPI backend ({apiStatus.state}).
                  </span>
                )}
              </div>
            </div>
          </Panel>
        </div>
      </section>

      {/* 4. PyTorch Code */}
      <section id="sec-code" className="chapter-section-block">
        <div className="chapter-step-tag">6 & 7 · PyTorch Implementation & Line-by-Line Explanation</div>
        <ChapterCodeBlock
          title="Autoregressive Generate Loop"
          filePath="app/model.py"
          lineRange="L154–L175"
          lines={[
            {
              lineNumber: 155,
              code: '@torch.no_grad()',
              explanation: 'Disables gradient tracking during inference to save memory and speed up CPU execution.',
            },
            {
              lineNumber: 158,
              code: 'for _ in range(max_new_tokens):',
              explanation: 'Generates one new character per iteration.',
            },
            {
              lineNumber: 160,
              code: 'idx_cond = idx[:, -self.block_size:]',
              explanation: 'Crops context to the latest 64 characters to fit positional embeddings and tril.',
            },
            {
              lineNumber: 162,
              code: 'logits = self(idx_cond)',
              explanation: 'Runs the full GPT forward pass → shape (B, T_cond, 98).',
            },
            {
              lineNumber: 164,
              code: 'logits = logits[:, -1, :]',
              explanation: 'Extracts predictions for the last character slot only → (B, 98).',
            },
            {
              lineNumber: 166,
              code: 'probs = torch.softmax(logits, dim=-1)',
              explanation: 'Converts raw logits into next-character probabilities summing to 1.',
            },
            {
              lineNumber: 168,
              code: 'idx_next = torch.multinomial(probs, num_samples=1)',
              explanation: 'Draws 1 next character token ID according to probs.',
            },
            {
              lineNumber: 170,
              code: 'idx = torch.cat((idx, idx_next), dim=1)',
              explanation: 'Appends the sampled character onto the sequence for the next loop step.',
            },
          ]}
        />
      </section>

      {/* 5. Quiz */}
      <section id="sec-experiment" className="chapter-section-block">
        <div className="chapter-step-tag">8 · Knowledge Check</div>
        <KnowledgeCheck questions={QUESTIONS} />
      </section>
    </ChapterLayout>
  );
}
