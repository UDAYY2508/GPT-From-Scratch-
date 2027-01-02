import { useState } from 'react';
import { ChevronDown, ChevronRight } from 'lucide-react';
import { ChapterCodeBlock } from '../../components/education/ChapterCodeBlock';
import { ChapterLayout } from '../../components/education/ChapterLayout';
import { KnowledgeCheck } from '../../components/education/KnowledgeCheck';
import { MathExplainer } from '../../components/education/MathExplainer';
import { MetricCard } from '../../components/ui/MetricCard';
import { Panel } from '../../components/ui/Panel';
import {
  CHECKPOINT_ITOS,
  encodeWithCheckpointVocab,
  formatVisibleChar,
} from '../../data/vocab';
import type { KnowledgeQuestion, SectionId } from '../../types/lab';

interface Chapter2TokenizationProps {
  onNavigate: (section: SectionId) => void;
}

const QUESTIONS: KnowledgeQuestion[] = [
  {
    id: 'ch2-q1',
    question:
      'What happens when you send a character like "@" or "#" (absent from MiniGPT’s 98-character vocabulary) to POST /generate?',
    options: [
      'The model automatically splits it into subword bytes.',
      'encode() raises a KeyError on self.stoi[char] and the FastAPI endpoint returns HTTP 400.',
      'The token ID wraps modulo 98.',
      'Positional embeddings replace the missing character.',
    ],
    correctIndex: 1,
    explanation:
      'In app/inference.py, encode() performs [self.stoi[char] for char in text]. Characters not in the checkpoint vocabulary raise KeyError, which app/main.py maps to HTTP 400.',
  },
  {
    id: 'ch2-q2',
    question:
      'Why does GPTLanguageModel add position_embeddings (T, 64) to token_embeddings (B, T, 64)?',
    options: [
      'Because self-attention is otherwise order-agnostic across positions before causal masking.',
      'To double the vocabulary size from 98 to 196.',
      'To prevent gradient clipping during inference.',
      'Because nn.Embedding cannot accept batch dimensions.',
    ],
    correctIndex: 0,
    explanation:
      'Without positional embeddings, the model has no learned representation of absolute slot t ∈ [0, 63]. Adding E_pos injects position into the same 64-d vector stream.',
  },
];

export function Chapter2Tokenization({
  onNavigate,
}: Chapter2TokenizationProps) {
  const [sampleText, setSampleText] = useState('Alice was');
  const [showFullVocab, setShowFullVocab] = useState(false);

  const { tokens, unknownChars } = encodeWithCheckpointVocab(sampleText);
  const seqLen = tokens.length;
  const effectiveT = Math.min(64, Math.max(1, seqLen));

  return (
    <ChapterLayout
      chapterNumber={2}
      title="Tokenization and Embeddings"
      description="How raw text becomes integer IDs using MiniGPT’s exact 98-character vocabulary, and how token and positional lookup tables produce the (B, T, 64) input tensor."
      linkedLab="tensors"
      linkedLabLabel="Tensor Visualizer"
      onNavigate={onNavigate}
    >
      {/* 1. Definition & Intuition */}
      <section id="sec-definition" className="chapter-section-block">
        <div className="chapter-step-tag">1 & 2 · Definition & Intuition</div>
        <div className="split-2">
          <div className="definition-callout">
            <div className="definition-label">Definition</div>
            <p className="prose-body">
              <strong>Tokenization</strong> maps text into discrete integer IDs
              from a fixed vocabulary. MiniGPT uses a{' '}
              <strong>character-level vocabulary</strong> of 98 unique characters.{' '}
              <strong>Embeddings</strong> map each integer ID into a learned
              64-dimensional vector.
            </p>
          </div>
          <div className="definition-callout" style={{ borderLeftColor: 'var(--accent-blue)' }}>
            <div className="definition-label" style={{ color: 'var(--accent-blue)' }}>
              Intuition — Why Character-Level & Learned Vectors?
            </div>
            <p className="prose-body">
              Character tokenization needs only 98 entries (vs. 50,000+ for
              subword BPE), keeping embedding tables tiny and transparent for
              learning. Embedding vectors let characters with similar roles sit
              in related regions of ℝ⁶⁴ rather than treating ID 60 as "greater
              than" ID 27.
            </p>
          </div>
        </div>
      </section>

      {/* 2. Mathematics */}
      <section id="sec-math" className="chapter-section-block">
        <div className="chapter-step-tag">3 · Mathematics</div>
        <Panel
          title="Vocabulary Indexing & Embedding Addition"
          subtitle="Exact lookup operations in GPTLanguageModel.forward"
          badge="structural"
        >
          <MathExplainer
            formula="idx[b, t] = stoi[c_t]   →   x₀ = W_tok[idx] + broadcast_B(W_pos[0..T−1])"
            variables={[
              { symbol: 'stoi, itos', shape: '98 entries', meaning: 'Bidirectional mappings between characters and integer IDs 0..97.' },
              { symbol: 'W_tok', shape: '(98, 64)', meaning: 'token_embedding_table weight matrix (6,272 params).' },
              { symbol: 'W_pos', shape: '(64, 64)', meaning: 'position_embedding_table weight matrix for slots 0..63 (4,096 params).' },
              { symbol: 'x₀', shape: '(B, T, 64)', meaning: 'Combined input stream entering Transformer Block 1.' },
            ]}
            intuition="PyTorch broadcasts W_pos[0..T−1] from (T, 64) to (B, T, 64) automatically so every sequence in the batch receives the same positional basis."
          />
        </Panel>
      </section>

      {/* 3. Visualization & Tensor Dimensions */}
      <section id="sec-visual" className="chapter-section-block">
        <div className="chapter-step-tag">4 & 5 · Live Checkpoint Tokenizer & Tensor Shapes</div>

        <div className="metric-grid">
          <MetricCard
            label="Vocabulary Size (V)"
            value={98}
            sub="Exact checkpoint stoi/itos"
          />
          <MetricCard
            label="Token IDs Shape"
            value={`(1, ${seqLen})`}
            sub={seqLen > 64 ? `Cropped to last 64 in generate()` : 'Fits block_size ≤ 64'}
          />
          <MetricCard
            label="Token + Pos Emb"
            value={`(1, ${effectiveT}, 64) + (${effectiveT}, 64)`}
            sub="10,368 total embedding params"
          />
          <MetricCard
            label="Combined Output"
            value={`(1, ${effectiveT}, 64)`}
            sub="Input to self.blocks"
          />
        </div>

        <Panel
          title="Interactive MiniGPT Character Encoder"
          subtitle="Powered by exact stoi / itos from checkpoints/minigpt_64d_4layer.pt"
          badge="structural"
          badgeLabel="Exact Vocab"
        >
          <div className="stack-md">
            <div>
              <div className="field-label">
                <label htmlFor="ch2-tokenizer-input">
                  Type text to inspect real checkpoint token IDs & positions
                </label>
                <span>{tokens.length} chars</span>
              </div>
              <input
                id="ch2-tokenizer-input"
                type="text"
                className="text-input"
                value={sampleText}
                maxLength={64}
                onChange={(e) => setSampleText(e.target.value)}
                placeholder="Type characters (e.g. Alice was)..."
              />
            </div>

            {unknownChars.length > 0 && (
              <div className="notice error">
                <span>
                  Unsupported vocabulary character(s):{' '}
                  <code className="mono">{unknownChars.join(', ')}</code>.
                  Sending these to <code className="mono">POST /generate</code>{' '}
                  raises <code className="mono">KeyError</code> (HTTP 400).
                </span>
              </div>
            )}

            <div className="token-pill-grid">
              {tokens.map((tok) => (
                <div
                  key={`${tok.pos}-${tok.char}`}
                  className={`token-id-tile ${tok.id === null ? 'unknown' : ''}`}
                >
                  <span className="token-id-char">
                    {formatVisibleChar(tok.char)}
                  </span>
                  <span className="token-id-num">
                    {tok.id === null ? 'ERR' : `id:${tok.id}`}
                  </span>
                  <span className="token-id-pos">pos {tok.pos}</span>
                </div>
              ))}
            </div>

            <div className="formula-box">
              Encoded tensor: [{tokens.map((t) => (t.id === null ? '?' : t.id)).join(', ')}]
            </div>

            <div>
              <button
                type="button"
                className="btn"
                onClick={() => setShowFullVocab((v) => !v)}
              >
                {showFullVocab ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                {showFullVocab
                  ? 'Hide all 98 checkpoint characters'
                  : 'Inspect all 98 checkpoint characters (stoi 0..97)'}
              </button>

              {showFullVocab && (
                <div className="vocab-grid" style={{ marginTop: 12 }}>
                  {CHECKPOINT_ITOS.map((ch, id) => (
                    <div className="vocab-cell" key={id}>
                      <span style={{ color: 'var(--text-muted)' }}>{id}</span>
                      <span style={{ fontWeight: 700, color: 'var(--text-primary)' }}>
                        {formatVisibleChar(ch)}
                      </span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </Panel>
      </section>

      {/* 4. PyTorch Code */}
      <section id="sec-code" className="chapter-section-block">
        <div className="chapter-step-tag">6 & 7 · PyTorch Implementation & Line-by-Line Explanation</div>
        <div className="split-2">
          <ChapterCodeBlock
            title="Character Encode / Decode"
            filePath="app/inference.py"
            lineRange="L44–L50"
            lines={[
              {
                lineNumber: 46,
                code: 'return [self.stoi[char] for char in text]',
                explanation: 'Maps each input character to an integer index in 0..97.',
              },
              {
                lineNumber: 50,
                code: 'return "".join(self.itos[idx] for idx in token_ids)',
                explanation: 'Converts generated integer IDs back into readable characters.',
              },
            ]}
          />
          <ChapterCodeBlock
            title="Token & Position Embedding Forward"
            filePath="app/model.py"
            lineRange="L139–L145"
            onJumpToArchitecture={() => onNavigate('architecture')}
            lines={[
              {
                lineNumber: 139,
                code: 'token_embeddings = self.token_embedding_table(idx)',
                explanation: 'Looks up (B, T, 64) vectors from the (98, 64) table.',
                targetNodeId: 'token_emb',
              },
              {
                lineNumber: 141,
                code: 'positions = torch.arange(T, device=idx.device)',
                explanation: 'Builds position sequence [0, 1, ..., T-1].',
                targetNodeId: 'pos_emb',
              },
              {
                lineNumber: 143,
                code: 'position_embeddings = self.position_embedding_table(positions)',
                explanation: 'Fetches (T, 64) learned vectors from the (64, 64) table.',
                targetNodeId: 'pos_emb',
              },
              {
                lineNumber: 145,
                code: 'x = token_embeddings + position_embeddings',
                explanation: 'Broadcasts across batch B and adds → (B, T, 64).',
                targetNodeId: 'emb_add',
              },
            ]}
          />
        </div>
      </section>

      {/* 5. Experiment & Quiz */}
      <section id="sec-experiment" className="chapter-section-block">
        <div className="chapter-step-tag">8 · Knowledge Check</div>
        <KnowledgeCheck questions={QUESTIONS} />
      </section>
    </ChapterLayout>
  );
}
