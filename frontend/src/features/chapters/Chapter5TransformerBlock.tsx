import { useMemo, useState } from 'react';
import {
  Background,
  BackgroundVariant,
  MarkerType,
  ReactFlow,
  type Edge,
  type Node,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import { ChapterCodeBlock } from '../../components/education/ChapterCodeBlock';
import { ChapterLayout } from '../../components/education/ChapterLayout';
import { KnowledgeCheck } from '../../components/education/KnowledgeCheck';
import { MathExplainer } from '../../components/education/MathExplainer';
import { MetricCard } from '../../components/ui/MetricCard';
import { Panel } from '../../components/ui/Panel';
import { getBlockSublayerSpec } from '../../data/modelSpec';
import type { KnowledgeQuestion, SectionId } from '../../types/lab';

interface Chapter5TransformerBlockProps {
  onNavigate: (section: SectionId) => void;
}

const QUESTIONS: KnowledgeQuestion[] = [
  {
    id: 'ch5-q1',
    question:
      'In MiniGPT’s TransformerBlock, why is LayerNorm applied BEFORE attention and feed-forward (Pre-Norm) rather than after the residual addition?',
    options: [
      'Pre-Norm leaves an unscaled identity path x from input to output, stabilizing gradient flow in deep blocks.',
      'Pre-Norm eliminates the need for bias terms in nn.Linear.',
      'Post-Norm cannot run on CPU.',
      'Pre-Norm shrinks embedding_dim from 64 to 16.',
    ],
    correctIndex: 0,
    explanation:
      'Because x = x + sublayer(LN(x)) never passes the main residual highway x through LayerNorm inside the block, gradients flow unimpeded back to embeddings (which is also why GPTLanguageModel adds final_norm after the 4 blocks).',
  },
  {
    id: 'ch5-q2',
    question:
      'Which sub-module holds the largest share of trainable parameters inside a single TransformerBlock (49,984 total)?',
    options: [
      'layer_norm1 + layer_norm2 (256 params)',
      'MultiHeadAttention (16,640 params)',
      'FeedForward MLP 64→256→64 (33,088 params, ~66.2%)',
      'Residual addition (0 params)',
    ],
    correctIndex: 2,
    explanation:
      'FeedForward expands width 4× (64→256→64), taking 16,640 + 16,448 = 33,088 parameters per block — roughly two-thirds of each block’s learned weights.',
  },
];

type BlockPartKey = 'ln1' | 'mha' | 'res1' | 'ln2' | 'ffn' | 'res2';

const BLOCK_FLOW_NODES: { id: BlockPartKey; label: string; sub: string; y: number }[] = [
  { id: 'ln1', label: 'LayerNorm 1', sub: '(B, T, 64) · 128 params', y: 20 },
  { id: 'mha', label: 'Multi-Head Attention (4H)', sub: '(B, T, 64) · 16,640 params', y: 100 },
  { id: 'res1', label: 'Residual Add 1 (x + MHA)', sub: '(B, T, 64) · skip highway', y: 180 },
  { id: 'ln2', label: 'LayerNorm 2', sub: '(B, T, 64) · 128 params', y: 260 },
  { id: 'ffn', label: 'FeedForward (64→256→64)', sub: '(B, T, 64) · 33,088 params', y: 340 },
  { id: 'res2', label: 'Residual Add 2 (x′ + FFN)', sub: '(B, T, 64) · block output', y: 420 },
];

export function Chapter5TransformerBlock({
  onNavigate,
}: Chapter5TransformerBlockProps) {
  const [selectedPart, setSelectedPart] = useState<BlockPartKey>('res1');
  const [vals, setVals] = useState<[number, number, number, number]>([
    1.8, -0.6, 0.4, 2.4,
  ]);

  const spec = getBlockSublayerSpec(0, selectedPart);

  const flowNodes: Node[] = useMemo(
    () =>
      BLOCK_FLOW_NODES.map((item) => ({
        id: item.id,
        position: { x: 110, y: item.y },
        data: { label: `${item.label} — ${item.sub}` },
        style: {
          width: 310,
          fontFamily: 'var(--font-mono)',
          fontSize: 12,
          fontWeight: selectedPart === item.id ? 700 : 500,
          background:
            selectedPart === item.id
              ? 'var(--accent-primary-bg)'
              : 'var(--bg-surface)',
          color: 'var(--text-primary)',
          border:
            selectedPart === item.id
              ? '2px solid var(--accent-primary)'
              : '1px solid var(--border-default)',
          borderRadius: 6,
          padding: '10px 12px',
          cursor: 'pointer',
        },
      })),
    [selectedPart]
  );

  const flowEdges: Edge[] = useMemo(
    () => [
      {
        id: 'e1',
        source: 'ln1',
        target: 'mha',
        markerEnd: { type: MarkerType.ArrowClosed, color: '#64748b' },
        style: { stroke: '#64748b', strokeWidth: 1.6 },
      },
      {
        id: 'e2',
        source: 'mha',
        target: 'res1',
        markerEnd: { type: MarkerType.ArrowClosed, color: '#64748b' },
        style: { stroke: '#64748b', strokeWidth: 1.6 },
      },
      {
        id: 'e3',
        source: 'res1',
        target: 'ln2',
        markerEnd: { type: MarkerType.ArrowClosed, color: '#64748b' },
        style: { stroke: '#64748b', strokeWidth: 1.6 },
      },
      {
        id: 'e4',
        source: 'ln2',
        target: 'ffn',
        markerEnd: { type: MarkerType.ArrowClosed, color: '#64748b' },
        style: { stroke: '#64748b', strokeWidth: 1.6 },
      },
      {
        id: 'e5',
        source: 'ffn',
        target: 'res2',
        markerEnd: { type: MarkerType.ArrowClosed, color: '#64748b' },
        style: { stroke: '#64748b', strokeWidth: 1.6 },
      },
      {
        id: 'skip-ffn',
        source: 'res1',
        target: 'res2',
        type: 'smoothstep',
        label: 'residual x′',
        style: { stroke: '#4f46e5', strokeDasharray: '5 4', strokeWidth: 1.6 },
        labelStyle: { fill: '#4f46e5', fontFamily: 'var(--font-mono)', fontSize: 11 },
        markerEnd: { type: MarkerType.ArrowClosed, color: '#4f46e5' },
      },
    ],
    []
  );

  // LayerNorm live calculation on 4-dim vector
  const mean = vals.reduce((a, b) => a + b, 0) / vals.length;
  const variance =
    vals.reduce((acc, v) => acc + (v - mean) ** 2, 0) / vals.length;
  const std = Math.sqrt(variance + 1e-5);
  const normed = vals.map((v) => (v - mean) / std);

  return (
    <ChapterLayout
      chapterNumber={5}
      title="Transformer Block"
      description="How LayerNorm, Multi-Head Self-Attention, residual connections, and a 4× ReLU Feed-Forward MLP alternate inside each of MiniGPT’s four decoder blocks."
      linkedLab="architecture"
      linkedLabLabel="Architecture Explorer"
      onNavigate={onNavigate}
    >
      {/* 1. Definition & Intuition */}
      <section id="sec-definition" className="chapter-section-block">
        <div className="chapter-step-tag">1 & 2 · Definition & Intuition</div>
        <div className="split-2">
          <div className="definition-callout">
            <div className="definition-label">Definition</div>
            <p className="prose-body">
              A <strong>TransformerBlock</strong> wraps two residual sub-layers:
              causal <strong>Multi-Head Attention</strong> (mixing information
              across sequence tokens) and a position-wise{' '}
              <strong>Feed-Forward Network</strong> (transforming each token’s
              64-d vector independently), each preceded by{' '}
              <strong>LayerNorm</strong>.
            </p>
          </div>
          <div className="definition-callout" style={{ borderLeftColor: 'var(--accent-blue)' }}>
            <div className="definition-label" style={{ color: 'var(--accent-blue)' }}>
              Intuition — Communication Followed by Computation
            </div>
            <p className="prose-body">
              Attention gathers weighted context across earlier characters,
              while the Feed-Forward MLP acts like a per-token non-linear
              processor computing new features from that gathered context.
              Repeating this block 4 times lets higher blocks compose multi-step
              patterns.
            </p>
          </div>
        </div>
      </section>

      {/* 2. Mathematics */}
      <section id="sec-math" className="chapter-section-block">
        <div className="chapter-step-tag">3 · Mathematics</div>
        <Panel
          title="Pre-Norm Residual Transformer Block Equations"
          subtitle="Executed identically across blocks[0..3]"
          badge="structural"
        >
          <MathExplainer
            formula="x′ = x + MHA(LN₁(x))     →     x_out = x′ + W₂ · ReLU(W₁ · LN₂(x′) + b₁) + b₂"
            variables={[
              { symbol: 'LN(z)', shape: '(B, T, 64)', meaning: 'γ ⊙ (z − μ) / √(σ² + ε) + β normalized over the last 64-d axis.' },
              { symbol: 'x + ...', shape: '(B, T, 64)', meaning: 'Residual skip addition preserving direct gradient flow.' },
              { symbol: 'W₁, W₂', shape: '(256, 64), (64, 256)', meaning: 'FeedForward expansion (4×) and compression linear weights.' },
            ]}
          />
        </Panel>
      </section>

      {/* 3. Visualization & Shapes */}
      <section id="sec-visual" className="chapter-section-block">
        <div className="chapter-step-tag">4 & 5 · Interactive Block Diagram & Dimensions</div>

        <div className="metric-grid">
          <MetricCard label="Block Input / Output" value="(B, T, 64)" sub="Shape preserved across 4 blocks" />
          <MetricCard label="Block Trainable Params" value="49,984" sub="199,936 across 4 blocks" />
          <MetricCard label="FFN Expansion Width" value="64 → 256 → 64" sub="33,088 params (66.2%)" />
          <MetricCard label="MHA + LayerNorms" value="16,640 + 256" sub="+ 16,384 tril buffer values" />
        </div>

        <div className="split-arch">
          <Panel
            title="Inside TransformerBlock (Click Any Sublayer)"
            subtitle="Interactive React Flow sublayer graph"
            badge="structural"
            tight
          >
            <div style={{ height: 500, width: '100%', background: 'var(--bg-canvas)' }}>
              <ReactFlow
                nodes={flowNodes}
                edges={flowEdges}
                onNodeClick={(_e, node) => setSelectedPart(node.id as BlockPartKey)}
                nodesDraggable={false}
                nodesConnectable={false}
                fitView
                fitViewOptions={{ padding: 0.14 }}
                proOptions={{ hideAttribution: true }}
              >
                <Background variant={BackgroundVariant.Dots} gap={18} size={1} color="#bcc4d3" />
              </ReactFlow>
            </div>
          </Panel>

          <Panel
            title={spec.label}
            subtitle={spec.modulePath}
            badge="structural"
          >
            <div className="stack-md">
              <p className="prose-body">{spec.summary}</p>
              <div className="formula-box">{spec.formula}</div>
              <div className="kv-grid">
                <div className="kv-box">
                  <div className="kv-label">Input → Output</div>
                  <div className="kv-val">
                    {spec.inputShape} → {spec.outputShape}
                  </div>
                </div>
                <div className="kv-box">
                  <div className="kv-label">Parameters</div>
                  <div className="kv-val">
                    {(spec.paramCount ?? 0).toLocaleString()}
                  </div>
                </div>
              </div>
              <p className="tech-annotation" style={{ margin: 0 }}>
                {spec.intuition}
              </p>
            </div>
          </Panel>
        </div>
      </section>

      {/* 4. PyTorch Code */}
      <section id="sec-code" className="chapter-section-block">
        <div className="chapter-step-tag">6 & 7 · PyTorch Implementation & Line-by-Line Explanation</div>
        <ChapterCodeBlock
          title="TransformerBlock Class"
          filePath="app/model.py"
          lineRange="L73–L94"
          onJumpToArchitecture={() => onNavigate('architecture')}
          lines={[
            {
              lineNumber: 77,
              code: 'self.attention = MultiHeadAttention(embedding_dim, num_heads, block_size)',
              explanation: 'Creates the 4-head causal attention module (16,640 trainable params).',
              targetNodeId: 'block_0_mha',
            },
            {
              lineNumber: 83,
              code: 'self.feed_forward = FeedForward(embedding_dim)',
              explanation: 'Creates the 64 → 256 → 64 ReLU MLP (33,088 trainable params).',
              targetNodeId: 'block_0_ffn',
            },
            {
              lineNumber: 85,
              code: 'self.layer_norm1 = nn.LayerNorm(embedding_dim); self.layer_norm2 = nn.LayerNorm(embedding_dim)',
              explanation: 'Creates two pre-norm LayerNorm layers (128 params each).',
              targetNodeId: 'block_0_ln1',
            },
            {
              lineNumber: 90,
              code: 'x = x + self.attention(self.layer_norm1(x))',
              explanation: 'Applies Pre-LN1 → Multi-Head Attention → Residual addition.',
              targetNodeId: 'block_0_res1',
            },
            {
              lineNumber: 92,
              code: 'x = x + self.feed_forward(self.layer_norm2(x))',
              explanation: 'Applies Pre-LN2 → FeedForward MLP → Residual addition.',
              targetNodeId: 'block_0_res2',
            },
          ]}
        />
      </section>

      {/* 5. Experiment & Quiz */}
      <section id="sec-experiment" className="chapter-section-block">
        <div className="chapter-step-tag">8 · LayerNorm Experiment & Knowledge Check</div>
        <Panel
          title="Interactive LayerNorm Channel Standardizer (4-Element Slice)"
          subtitle="Observe how LayerNorm enforces mean ≈ 0 and std ≈ 1 across channels"
          badge="sample"
          badgeLabel="Conceptual Demo"
        >
          <div className="split-2">
            <div className="stack-sm">
              {vals.map((v, idx) => (
                <div key={idx}>
                  <div className="field-label">
                    <span>Channel d{idx}</span>
                    <span className="mono">{v.toFixed(2)}</span>
                  </div>
                  <input
                    type="range"
                    className="range-input"
                    min={-4}
                    max={4}
                    step={0.1}
                    value={v}
                    onChange={(e) => {
                      const next: [number, number, number, number] = [...vals] as [
                        number,
                        number,
                        number,
                        number,
                      ];
                      next[idx] = Number(e.target.value);
                      setVals(next);
                    }}
                  />
                </div>
              ))}
            </div>

            <div className="stack-md">
              <div className="kv-grid">
                <div className="kv-box">
                  <div className="kv-label">Input Mean (μ)</div>
                  <div className="kv-val">{mean.toFixed(3)}</div>
                </div>
                <div className="kv-box">
                  <div className="kv-label">Input Std (σ)</div>
                  <div className="kv-val">{std.toFixed(3)}</div>
                </div>
              </div>
              <div className="formula-box">
                Normalized: [{normed.map((n) => n.toFixed(3)).join(', ')}]
              </div>
              <p className="tech-annotation" style={{ margin: 0 }}>
                Normalized mean ={' '}
                {(normed.reduce((a, b) => a + b, 0) / normed.length).toFixed(4)}
                {' · '}Normalized variance ={' '}
                {(
                  normed.reduce((a, b) => a + b * b, 0) / normed.length
                ).toFixed(4)}
              </p>
            </div>
          </div>
        </Panel>

        <KnowledgeCheck questions={QUESTIONS} />
      </section>
    </ChapterLayout>
  );
}
