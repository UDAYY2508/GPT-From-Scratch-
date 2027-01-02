import { useState } from 'react';
import { ChapterCodeBlock } from '../../components/education/ChapterCodeBlock';
import { ChapterLayout } from '../../components/education/ChapterLayout';
import { KnowledgeCheck } from '../../components/education/KnowledgeCheck';
import { MathExplainer } from '../../components/education/MathExplainer';
import { MetricCard } from '../../components/ui/MetricCard';
import { Panel } from '../../components/ui/Panel';
import type { KnowledgeQuestion, SectionId } from '../../types/lab';

interface Chapter1FoundationsProps {
  onNavigate: (section: SectionId) => void;
}

const QUESTIONS: KnowledgeQuestion[] = [
  {
    id: 'ch1-q1',
    question:
      'In MiniGPT’s FeedForward network, what happens to gradient flow through nn.ReLU() when a pre-activation value z ≤ 0?',
    options: [
      'The output is 0 and the local derivative ∂ReLU/∂z is 0, stopping gradient flow through that unit.',
      'ReLU doubles negative gradients to speed up learning.',
      'Weights automatically flip sign during the forward pass.',
      'LayerNorm converts negative values to 1.0.',
    ],
    correctIndex: 0,
    explanation:
      'ReLU(z) = max(0, z). For z ≤ 0, output is flat at 0, so its derivative is 0 and no gradient flows backward through that neuron for that example.',
  },
  {
    id: 'ch1-q2',
    question:
      'Why does the training loop call optimizer.zero_grad() before loss.backward() at each iteration?',
    options: [
      'To erase model weights back to random initialization.',
      'Because PyTorch accumulates gradients into param.grad by default across backward() calls.',
      'To clear the validation dataset cache.',
      'Because AdamW requires zero learning rate on odd steps.',
    ],
    correctIndex: 1,
    explanation:
      'In PyTorch, loss.backward() adds new gradients onto existing param.grad buffers. Calling optimizer.zero_grad() clears the previous step’s gradients first.',
  },
];

export function Chapter1Foundations({ onNavigate }: Chapter1FoundationsProps) {
  const [inputX, setInputX] = useState(1.2);
  const [weightW, setWeightW] = useState(0.8);
  const [biasB, setBiasB] = useState(-0.4);
  const [targetY, setTargetY] = useState(1.0);
  const [lr, setLr] = useState(0.1);

  const z = weightW * inputX + biasB;
  const activation = Math.max(0, z);
  const reluGrad = z > 0 ? 1 : 0;
  const mseLoss = 0.5 * (activation - targetY) ** 2;
  const dLossDAct = activation - targetY;
  const dLossDW = dLossDAct * reluGrad * inputX;
  const nextWeightW = weightW - lr * dLossDW;

  // Map ReLU curve coordinates in SVG (x in [-3, 3], y in [0, 3])
  const clampedZ = Math.max(-3, Math.min(3, z));
  const dotX = 40 + ((clampedZ + 3) / 6) * 260;
  const dotY = 140 - (Math.min(3, activation) / 3) * 110;

  return (
    <ChapterLayout
      chapterNumber={1}
      title="Neural Network Foundations"
      description="How parameterized linear layers, non-linear activations, loss functions, backpropagation, and gradient descent combine to form the building blocks used inside MiniGPT."
      linkedLab="training"
      linkedLabLabel="Training Lab"
      onNavigate={onNavigate}
    >
      {/* 1. Definition & Intuition */}
      <section id="sec-definition" className="chapter-section-block">
        <div className="chapter-step-tag">1 & 2 · Definition & Intuition</div>
        <div className="split-2">
          <div className="definition-callout">
            <div className="definition-label">Definition</div>
            <p className="prose-body">
              A <strong>neural network</strong> is a composition of differentiable
              functions built from linear transformations (weights and biases)
              alternating with element-wise non-linear activations. Parameters
              are adjusted iteratively to minimize a scalar loss function on
              training examples.
            </p>
          </div>
          <div className="definition-callout" style={{ borderLeftColor: 'var(--accent-blue)' }}>
            <div className="definition-label" style={{ color: 'var(--accent-blue)' }}>
              Intuition — Why Not Just Linear Layers?
            </div>
            <p className="prose-body">
              Stacking two linear layers without an activation collapses into a
              single matrix multiplication: <code className="mono">W₂(W₁x) = (W₂W₁)x</code>.
              Non-linearities such as <code className="mono">ReLU</code> break
              linearity so stacked layers can learn conditional features and complex
              decision boundaries.
            </p>
          </div>
        </div>
      </section>

      {/* 2. Mathematics */}
      <section id="sec-math" className="chapter-section-block">
        <div className="chapter-step-tag">3 · Mathematics</div>
        <Panel
          title="Forward Pass, Loss & Gradient Descent Update"
          subtitle="Core scalar & vector update equations"
          badge="structural"
        >
          <div className="stack-md">
            <MathExplainer
              formula="z = Wx + b   →   a = ReLU(z) = max(0, z)   →   θ_{t+1} = θ_t − η · ∇_θ L"
              variables={[
                { symbol: 'x', shape: '(..., d_in)', meaning: 'Input feature vector entering a linear neuron or layer.' },
                { symbol: 'W, b', shape: '(d_out, d_in), (d_out,)', meaning: 'Trainable weight matrix and bias offset initialized randomly and learned via optimization.' },
                { symbol: 'ReLU(z)', shape: 'same as z', meaning: 'Rectified Linear Unit: passes positive values unchanged and clamps negatives to 0.' },
                { symbol: 'L', shape: 'scalar', meaning: 'Loss measuring prediction error (MiniGPT uses cross-entropy over 98 characters).' },
                { symbol: 'η, ∇_θ L', shape: 'scalar, same as θ', meaning: 'Learning rate (0.001 in MiniGPT) and parameter gradients computed by backpropagation.' },
              ]}
              intuition="Backpropagation applies the calculus chain rule backward from the scalar loss L to compute ∂L/∂θ for every weight and bias in one backward pass."
            />
          </div>
        </Panel>
      </section>

      {/* 3. Visualization & Tensor Shapes */}
      <section id="sec-visual" className="chapter-section-block">
        <div className="chapter-step-tag">4 & 5 · Visualization & Tensor Dimensions</div>
        <div className="metric-grid">
          <MetricCard
            label="Linear Layer Shape"
            value="(B, T, 64) → (B, T, 256)"
            sub="MiniGPT FFN layer 1"
          />
          <MetricCard
            label="Activation"
            value="ReLU(z) = max(0, z)"
            sub="0 trainable parameters"
          />
          <MetricCard
            label="Optimizer"
            value="AdamW (lr = 0.001)"
            sub="Used in notebook training"
          />
          <MetricCard
            label="Initial Uniform Loss"
            value="ln(98) ≈ 4.5850"
            sub="Step 0 logged at 4.7043"
          />
        </div>
      </section>

      {/* 4. Implementation & Line Notes */}
      <section id="sec-code" className="chapter-section-block">
        <div className="chapter-step-tag">6 & 7 · PyTorch Implementation & Line-by-Line Explanation</div>
        <div className="split-2">
          <ChapterCodeBlock
            title="Linear + ReLU MLP in MiniGPT"
            filePath="app/model.py"
            lineRange="L60–L71"
            summary="MiniGPT’s FeedForward module puts two nn.Linear layers around nn.ReLU()."
            lines={[
              {
                lineNumber: 64,
                code: 'nn.Linear(embedding_dim, 4 * embedding_dim),',
                explanation: 'Computes xW₁ᵀ + b₁ expanding width from 64 to 256.',
              },
              {
                lineNumber: 65,
                code: 'nn.ReLU(),',
                explanation: 'Applies element-wise max(0, z) non-linearity.',
              },
              {
                lineNumber: 66,
                code: 'nn.Linear(4 * embedding_dim, embedding_dim)',
                explanation: 'Projects back from 256 to 64 channels.',
              },
            ]}
          />

          <ChapterCodeBlock
            title="Backpropagation & Optimizer Step"
            filePath="notebooks/02_transformer_from_scratch.ipynb"
            lineRange="Cell 77"
            summary="The standard 5-line PyTorch optimization cycle recorded in your training notebook."
            lines={[
              {
                lineNumber: 1,
                code: 'logits = model(xb)',
                explanation: 'Forward pass computes predictions (B, T, 98).',
              },
              {
                lineNumber: 2,
                code: 'loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))',
                explanation: 'Computes scalar next-character cross-entropy loss.',
              },
              {
                lineNumber: 3,
                code: 'optimizer.zero_grad()',
                explanation: 'Resets accumulated gradients from the previous iteration.',
              },
              {
                lineNumber: 4,
                code: 'loss.backward()',
                explanation: 'Runs backpropagation to populate .grad on all 216,802 trainable parameters.',
              },
              {
                lineNumber: 5,
                code: 'optimizer.step()',
                explanation: 'Updates weights using AdamW (lr = 0.001) along negative gradients.',
              },
            ]}
          />
        </div>
      </section>

      {/* 5. Experiment & Knowledge Check */}
      <section id="sec-experiment" className="chapter-section-block">
        <div className="chapter-step-tag">8 · Interactive Experiment & Knowledge Check</div>
        <Panel
          title="Single Neuron + ReLU + Gradient Step Sandbox"
          subtitle="Adjust x, w, b, target, and learning rate to inspect forward output & ∂L/∂w"
          badge="sample"
          badgeLabel="Conceptual Demo"
        >
          <div className="split-2">
            <div className="stack-md">
              <div>
                <div className="field-label">
                  <span>Input x</span>
                  <span className="mono">{inputX.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  className="range-input"
                  min={-2}
                  max={2}
                  step={0.1}
                  value={inputX}
                  onChange={(e) => setInputX(Number(e.target.value))}
                />
              </div>
              <div>
                <div className="field-label">
                  <span>Weight w</span>
                  <span className="mono">{weightW.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  className="range-input"
                  min={-2}
                  max={2}
                  step={0.1}
                  value={weightW}
                  onChange={(e) => setWeightW(Number(e.target.value))}
                />
              </div>
              <div>
                <div className="field-label">
                  <span>Bias b</span>
                  <span className="mono">{biasB.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  className="range-input"
                  min={-2}
                  max={2}
                  step={0.1}
                  value={biasB}
                  onChange={(e) => setBiasB(Number(e.target.value))}
                />
              </div>
              <div>
                <div className="field-label">
                  <span>Target y & Learning Rate η</span>
                  <span className="mono">
                    y={targetY.toFixed(1)}, η={lr.toFixed(2)}
                  </span>
                </div>
                <div style={{ display: 'flex', gap: 10 }}>
                  <input
                    type="range"
                    className="range-input"
                    min={0}
                    max={2.5}
                    step={0.1}
                    value={targetY}
                    onChange={(e) => setTargetY(Number(e.target.value))}
                  />
                  <input
                    type="range"
                    className="range-input"
                    min={0.01}
                    max={0.5}
                    step={0.01}
                    value={lr}
                    onChange={(e) => setLr(Number(e.target.value))}
                  />
                </div>
              </div>
            </div>

            <div className="stack-md">
              <svg
                viewBox="0 0 340 165"
                style={{
                  width: '100%',
                  background: 'var(--bg-muted)',
                  border: '1px solid var(--border-subtle)',
                  borderRadius: 6,
                }}
                role="img"
                aria-label="ReLU activation plot"
              >
                <line x1="40" y1="140" x2="310" y2="140" stroke="#94a3b8" strokeWidth="1" />
                <line x1="170" y1="20" x2="170" y2="148" stroke="#94a3b8" strokeWidth="1" />
                {/* ReLU curve: z from -3 (x=40) to 0 (x=170) flat at y=140; z=0 to +3 (x=300) up to y=30 */}
                <polyline
                  points="40,140 170,140 300,30"
                  fill="none"
                  stroke="#4f46e5"
                  strokeWidth="2.5"
                />
                <circle cx={dotX} cy={dotY} r="5.5" fill="#1d4ed8" stroke="#ffffff" strokeWidth="1.5" />
                <text x="176" y="30" fontSize="11" fill="#1e293b" fontFamily="IBM Plex Mono">
                  ReLU(z)
                </text>
                <text x="44" y="156" fontSize="10.5" fill="#475569" fontFamily="IBM Plex Mono">
                  z = -3
                </text>
                <text x="166" y="156" fontSize="10.5" fill="#475569" fontFamily="IBM Plex Mono">
                  0
                </text>
                <text x="280" y="156" fontSize="10.5" fill="#475569" fontFamily="IBM Plex Mono">
                  z = +3
                </text>
              </svg>

              <div className="kv-grid">
                <div className="kv-box">
                  <div className="kv-label">Pre-activation z</div>
                  <div className="kv-val">{z.toFixed(3)}</div>
                </div>
                <div className="kv-box">
                  <div className="kv-label">Output a = ReLU(z)</div>
                  <div className="kv-val">{activation.toFixed(3)}</div>
                </div>
                <div className="kv-box">
                  <div className="kv-label">Loss ½(a − y)² & ∂L/∂w</div>
                  <div className="kv-val">
                    {mseLoss.toFixed(3)} · grad {dLossDW.toFixed(3)}
                  </div>
                </div>
                <div className="kv-box">
                  <div className="kv-label">Updated Weight w′</div>
                  <div className="kv-val" style={{ color: 'var(--accent-primary)' }}>
                    {nextWeightW.toFixed(3)}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </Panel>

        <KnowledgeCheck questions={QUESTIONS} />
      </section>
    </ChapterLayout>
  );
}
