import type {
  ArchNodeSpec,
  ModelConfig,
  ParameterBreakdown,
  TensorStage,
} from '../types/lab';

export const MODEL_CONFIG: ModelConfig = {
  vocab_size: 98,
  embedding_dim: 64,
  block_size: 64,
  num_heads: 4,
  num_layers: 4,
  learning_rate: 0.001,
  iteration: 10000,
  checkpoint_name: 'minigpt_64d_4layer.pt',
};

export const HEAD_SIZE = MODEL_CONFIG.embedding_dim / MODEL_CONFIG.num_heads; // 16
export const FFN_HIDDEN_DIM = MODEL_CONFIG.embedding_dim * 4; // 256
export const TRIL_BUFFER_ELEMENTS =
  MODEL_CONFIG.num_layers *
  MODEL_CONFIG.num_heads *
  MODEL_CONFIG.block_size *
  MODEL_CONFIG.block_size; // 65,536

export const TOTAL_TRAINABLE_PARAMS = 216802;
export const TOTAL_STATE_DICT_VALUES =
  TOTAL_TRAINABLE_PARAMS + TRIL_BUFFER_ELEMENTS; // 282,338

export const PARAMETER_BREAKDOWN: ParameterBreakdown[] = [
  {
    module: 'token_embedding_table',
    formula: 'V × d = 98 × 64',
    trainable: 6272,
    buffers: 0,
    notes: 'Character token lookup table',
  },
  {
    module: 'position_embedding_table',
    formula: 'block_size × d = 64 × 64',
    trainable: 4096,
    buffers: 0,
    notes: 'Learned absolute positional embeddings',
  },
  {
    module: 'blocks[0..3].attention.heads[0..3]',
    formula: '4 × 4 × 3 × (64×16 + 16)',
    trainable: 49920,
    buffers: 65536,
    notes: 'Q, K, V projections (bias=True) + causal tril buffer',
  },
  {
    module: 'blocks[0..3].attention.projection',
    formula: '4 × (64×64 + 64)',
    trainable: 16640,
    buffers: 0,
    notes: 'Output linear projection after head concat',
  },
  {
    module: 'blocks[0..3].feed_forward',
    formula: '4 × ((64×256 + 256) + (256×64 + 64))',
    trainable: 132352,
    buffers: 0,
    notes: 'Two-layer MLP with ReLU activation',
  },
  {
    module: 'blocks[0..3].layer_norm{1,2}',
    formula: '4 × 2 × (64 + 64)',
    trainable: 1024,
    buffers: 0,
    notes: 'Scale (γ) and shift (β) per pre-norm layer',
  },
  {
    module: 'final_norm',
    formula: '64 + 64',
    trainable: 128,
    buffers: 0,
    notes: 'Final LayerNorm before language head',
  },
  {
    module: 'language_head',
    formula: '64×98 + 98',
    trainable: 6370,
    buffers: 0,
    notes: 'Linear projection to vocabulary logits',
  },
];

export const ARCH_NODE_CATALOG: Record<string, ArchNodeSpec> = {
  input_ids: {
    id: 'input_ids',
    label: '1. Input Token IDs',
    subtitle: 'idx (torch.long)',
    modulePath: 'GPTLanguageModel.forward(idx)',
    kind: 'io',
    inputShape: 'string prompt (len ≤ 1000)',
    outputShape: '(B, T) with T ≤ 64',
    getDynamicShapes: (B, T) => ({
      input: `text batch (${B} sequences, len ${T})`,
      output: `(${B}, ${T})`,
    }),
    paramCount: 0,
    formula: 'idx[b, t] = stoi[char_t] ∈ {0, 1, …, 97}',
    variables: [
      { symbol: 'idx', shape: '(B, T)', meaning: '2D integer tensor of character indices (torch.long).' },
      { symbol: 'B', shape: 'scalar', meaning: 'Batch size — number of independent sequences processed in parallel.' },
      { symbol: 'T', shape: 'scalar ≤ 64', meaning: 'Sequence length — number of character steps in the context window.' },
      { symbol: 'stoi', shape: 'dict[98]', meaning: 'Character-to-integer dictionary restored from checkpoint.' },
    ],
    summary:
      'Raw characters are converted into integer token IDs so neural network embedding tables can index them.',
    intuition:
      'Neural networks multiply floating-point matrices and cannot operate directly on Unicode characters. Mapping each unique character to an integer index bridges text and tensor math.',
    transformation:
      'Each character in the prompt is replaced by its vocabulary ID in [0, 97]; during generation only the trailing idx[:, -64:] window enters forward().',
    details: [
      'Vocabulary size V = 98 distinct characters across the 14-book training corpus.',
      'Unknown characters not in stoi raise a KeyError handled as HTTP 400 by POST /generate.',
    ],
    codeRef: 'app/inference.py: L45–L65 · app/model.py: L136–L137',
    codeLines: [
      {
        lineNumber: 46,
        code: 'return [self.stoi[char] for char in text]',
        explanation: 'Encodes each character into an integer ID using the checkpoint vocabulary.',
      },
      {
        lineNumber: 137,
        code: 'B, T = idx.shape',
        explanation: 'Reads batch dimension B and sequence length T on entry to forward().',
      },
    ],
  },
  token_emb: {
    id: 'token_emb',
    label: '2. Token Embeddings',
    subtitle: 'nn.Embedding(98, 64)',
    modulePath: 'self.token_embedding_table',
    kind: 'embedding',
    inputShape: '(B, T)',
    outputShape: '(B, T, 64)',
    getDynamicShapes: (B, T) => ({
      input: `(${B}, ${T})`,
      output: `(${B}, ${T}, 64)`,
    }),
    paramCount: 6272,
    formula: 'E_tok[b, t, :] = W_tok[idx[b, t], :],   W_tok ∈ ℝ^(98 × 64)',
    variables: [
      { symbol: 'W_tok', shape: '(98, 64)', meaning: 'Trainable lookup matrix holding one 64-d vector per vocabulary character.' },
      { symbol: 'idx', shape: '(B, T)', meaning: 'Integer indices selecting rows from W_tok.' },
      { symbol: 'E_tok', shape: '(B, T, 64)', meaning: 'Dense floating-point character vectors.' },
    ],
    summary:
      'Maps each discrete character ID to a learned 64-dimensional vector representation.',
    intuition:
      'Integer IDs (e.g., 27 vs 60) imply artificial numerical ordering. Embedding lookup gives every character its own continuous 64-d coordinate vector learned from data.',
    transformation:
      'Replaces every scalar integer at position (b, t) with a 64-element row vector, expanding tensor rank from 2D (B, T) to 3D (B, T, 64).',
    details: [
      'Contains 98 × 64 = 6,272 trainable parameters.',
      'Captures character-level statistical identity only — no sequence position information yet.',
    ],
    codeRef: 'app/model.py: L107–L109, L139',
    codeLines: [
      {
        lineNumber: 107,
        code: 'self.token_embedding_table = nn.Embedding(vocab_size, embedding_dim)',
        explanation: 'Creates the (98, 64) character lookup table.',
      },
      {
        lineNumber: 139,
        code: 'token_embeddings = self.token_embedding_table(idx)',
        explanation: 'Fetches the 64-d vector for every token index in idx → (B, T, 64).',
      },
    ],
  },
  pos_emb: {
    id: 'pos_emb',
    label: '3. Positional Embeddings',
    subtitle: 'nn.Embedding(64, 64)',
    modulePath: 'self.position_embedding_table',
    kind: 'embedding',
    inputShape: '(T,) via arange(T)',
    outputShape: '(T, 64)',
    getDynamicShapes: (_B, T) => ({
      input: `(${T},)`,
      output: `(${T}, 64)`,
    }),
    paramCount: 4096,
    formula: 'E_pos[t, :] = W_pos[t, :],   t ∈ {0, …, T−1},   W_pos ∈ ℝ^(64 × 64)',
    variables: [
      { symbol: 'positions', shape: '(T,)', meaning: 'Sequence index vector [0, 1, …, T−1].' },
      { symbol: 'W_pos', shape: '(64, 64)', meaning: 'Learned embedding table for positions 0..63.' },
      { symbol: 'E_pos', shape: '(T, 64)', meaning: 'Position vector for each slot in the sequence.' },
    ],
    summary:
      'Assigns a learned 64-dimensional vector to every absolute sequence slot 0..T−1.',
    intuition:
      'Self-attention compares tokens by content (Q @ Kᵀ) without inherent awareness of order. Without positional embeddings, a sequence and its permutation would look identical before masking.',
    transformation:
      'Generates arange(T) and fetches T rows from the (64, 64) table → shape (T, 64).',
    details: [
      'Covers up to block_size = 64 positions (4,096 trainable parameters).',
    ],
    codeRef: 'app/model.py: L112–L114, L141–L143',
    codeLines: [
      {
        lineNumber: 141,
        code: 'positions = torch.arange(T, device=idx.device)',
        explanation: 'Creates [0, 1, ..., T-1] indices matching the current sequence length T.',
      },
      {
        lineNumber: 143,
        code: 'position_embeddings = self.position_embedding_table(positions)',
        explanation: 'Looks up a learned 64-d vector for each slot → (T, 64).',
      },
    ],
  },
  emb_add: {
    id: 'emb_add',
    label: '4. Embedding Addition',
    subtitle: 'E_tok + E_pos',
    modulePath: 'token_embeddings + position_embeddings',
    kind: 'residual',
    inputShape: '(B, T, 64) + (T, 64)',
    outputShape: '(B, T, 64)',
    getDynamicShapes: (B, T) => ({
      input: `(${B}, ${T}, 64) + (${T}, 64)`,
      output: `(${B}, ${T}, 64)`,
    }),
    paramCount: 0,
    formula: 'x₀ = E_tok + broadcast_B(E_pos)',
    variables: [
      { symbol: 'E_tok', shape: '(B, T, 64)', meaning: 'Character identity vectors.' },
      { symbol: 'E_pos', shape: '(T, 64)', meaning: 'Position vectors shared across batch B.' },
      { symbol: 'x₀', shape: '(B, T, 64)', meaning: 'Initial residual stream entering Transformer Block 1.' },
    ],
    summary:
      'Combines character identity and sequence position into a single (B, T, 64) representation.',
    intuition:
      'Addition (rather than concatenation) keeps embedding width fixed at 64 while letting attention heads linearly read both "what character" and "where it sits" from the same vector space.',
    transformation:
      'PyTorch broadcasts (T, 64) across the batch axis B and adds element-wise → (B, T, 64).',
    details: [
      '0 trainable parameters.',
      'Establishes the (B, T, 64) residual stream preserved through all 4 Transformer blocks.',
    ],
    codeRef: 'app/model.py: L145',
    codeLines: [
      {
        lineNumber: 145,
        code: 'x = token_embeddings + position_embeddings',
        explanation: 'Broadcasts (T, 64) over batch B and sums to form the initial stream x.',
      },
    ],
  },
  final_norm: {
    id: 'final_norm',
    label: '9. Final LayerNorm',
    subtitle: 'nn.LayerNorm(64)',
    modulePath: 'self.final_norm',
    kind: 'sublayer',
    inputShape: '(B, T, 64)',
    outputShape: '(B, T, 64)',
    getDynamicShapes: (B, T) => ({
      input: `(${B}, ${T}, 64)`,
      output: `(${B}, ${T}, 64)`,
    }),
    paramCount: 128,
    formula: 'x_norm = γ ⊙ ((x − μ) / √(σ² + ε)) + β',
    variables: [
      { symbol: 'μ, σ²', shape: '(B, T, 1)', meaning: 'Mean and variance computed across the 64 channels per token.' },
      { symbol: 'γ, β', shape: '(64,)', meaning: 'Learned per-channel scale and shift parameters (128 total).' },
      { symbol: 'ε', shape: 'scalar', meaning: 'Numerical stability constant (1e-5 in PyTorch).' },
    ],
    summary:
      'Normalizes the residual stream across embedding channels after Transformer Block 4.',
    intuition:
      'In pre-norm Transformers, residual additions accumulate unnormalized sums across layers. Final LayerNorm stabilizes hidden vector magnitudes before projecting to vocabulary logits.',
    transformation:
      'Centers and rescales each 64-d vector independently per (b, t), preserving (B, T, 64).',
    details: ['Contains 64 γ + 64 β = 128 trainable parameters.'],
    codeRef: 'app/model.py: L126, L149',
    codeLines: [
      {
        lineNumber: 149,
        code: 'x = self.final_norm(x)',
        explanation: 'Normalizes across the 64-d embedding axis prior to the language head.',
      },
    ],
  },
  lm_head: {
    id: 'lm_head',
    label: '10. Language Head',
    subtitle: 'nn.Linear(64, 98)',
    modulePath: 'self.language_head',
    kind: 'sublayer',
    inputShape: '(B, T, 64)',
    outputShape: '(B, T, 98)',
    getDynamicShapes: (B, T) => ({
      input: `(${B}, ${T}, 64)`,
      output: `(${B}, ${T}, 98)`,
    }),
    paramCount: 6370,
    formula: 'logits = x_norm W_lmᵀ + b_lm',
    variables: [
      { symbol: 'x_norm', shape: '(B, T, 64)', meaning: 'Final normalized token representations.' },
      { symbol: 'W_lm', shape: '(98, 64)', meaning: 'Output linear weight matrix (6,272 params).' },
      { symbol: 'b_lm', shape: '(98,)', meaning: 'Per-character output bias vector (98 params).' },
    ],
    summary:
      'Linear layer projecting each 64-d contextual vector into 98 unnormalized character scores.',
    intuition:
      'Every position needs a score for every possible next character in the 98-character vocabulary.',
    transformation:
      'Applies the same (64 → 98) affine transform at every (b, t) position → (B, T, 98).',
    details: [
      '64 × 98 + 98 = 6,370 trainable parameters.',
      'Separate weights from token_embedding_table (not weight-tied in app/model.py).',
    ],
    codeRef: 'app/model.py: L129–L131, L151',
    codeLines: [
      {
        lineNumber: 151,
        code: 'logits = self.language_head(x)',
        explanation: 'Projects hidden states (B, T, 64) to vocabulary logits (B, T, 98).',
      },
    ],
  },
  output_logits: {
    id: 'output_logits',
    label: '11. Output Logits',
    subtitle: 'logits (B, T, 98)',
    modulePath: 'return logits',
    kind: 'io',
    inputShape: '(B, T, 98)',
    outputShape: '(B, T, 98)',
    getDynamicShapes: (B, T) => ({
      input: `(${B}, ${T}, 98)`,
      output: `(${B}, ${T}, 98)`,
    }),
    paramCount: 0,
    formula: 'P(next | x_≤t) = softmax(logits[:, -1, :])',
    variables: [
      { symbol: 'logits', shape: '(B, T, 98)', meaning: 'Unnormalized next-character log-odds at every position t.' },
      { symbol: 'logits[:, -1, :]', shape: '(B, 98)', meaning: 'Final time step sliced during autoregressive generation.' },
      { symbol: 'P', shape: '(B, 98)', meaning: 'Normalized next-character probability distribution summing to 1.' },
    ],
    summary:
      'Unnormalized scores over all 98 characters used for cross-entropy loss during training and sampling during generation.',
    intuition:
      'Logits capture statistical character transition likelihoods learned from the 14-book dataset; higher logit values become higher probabilities after softmax.',
    transformation:
      'During generation, slicing logits[:, -1, :] extracts (B, 98), softmax converts scores to probabilities, and torch.multinomial samples the next token ID.',
    details: [
      'Because this is a character-level model (64d, 4 layers), it learns local character patterns and phrasing statistics rather than semantic understanding.',
    ],
    codeRef: 'app/model.py: L152, L163–L169',
    codeLines: [
      {
        lineNumber: 163,
        code: 'logits = logits[:, -1, :]',
        explanation: 'Selects predictions for the last character position only → (B, 98).',
      },
      {
        lineNumber: 165,
        code: 'probs = torch.softmax(logits, dim=-1)',
        explanation: 'Turns raw logits into a 98-way probability distribution.',
      },
      {
        lineNumber: 167,
        code: 'idx_next = torch.multinomial(probs, num_samples=1)',
        explanation: 'Samples the next character token ID according to probs.',
      },
    ],
  },
};

export function getBlockSpec(blockIndex: number): ArchNodeSpec {
  const num = blockIndex + 1;
  return {
    id: `block_${blockIndex}`,
    label: `${5 + blockIndex}. Transformer Block ${num}`,
    subtitle: `blocks[${blockIndex}] · 49,984 params`,
    modulePath: `self.blocks[${blockIndex}]`,
    kind: 'block',
    inputShape: '(B, T, 64)',
    outputShape: '(B, T, 64)',
    getDynamicShapes: (B, T) => ({
      input: `(${B}, ${T}, 64)`,
      output: `(${B}, ${T}, 64)`,
    }),
    paramCount: 49984,
    bufferCount: 16384,
    formula: 'x′ = x + MHA(LN₁(x));   x_out = x′ + FFN(LN₂(x′))',
    variables: [
      { symbol: 'x', shape: '(B, T, 64)', meaning: 'Residual stream entering the block.' },
      { symbol: 'LN₁, LN₂', shape: '64 channels', meaning: 'Pre-normalization layers before MHA and FFN.' },
      { symbol: 'MHA', shape: '4 heads × 16d', meaning: 'Causal multi-head self-attention mixing information across positions.' },
      { symbol: 'FFN', shape: '64→256→64', meaning: 'Position-wise ReLU MLP transforming each token independently.' },
    ],
    summary: `Decoder block ${num} of 4 combining causal token-to-token communication (MHA) with per-token non-linear computation (FFN) via residual highways.`,
    intuition:
      'Self-attention lets tokens gather relevant context from earlier characters; the feed-forward MLP then processes that gathered context per position. Stacking 4 blocks enables multi-step pattern composition.',
    transformation:
      'Takes (B, T, 64) and returns (B, T, 64) so blocks stack cleanly inside nn.Sequential.',
    details: [
      '49,984 trainable params per block (16,640 MHA + 33,088 FFN + 256 LayerNorms).',
      '16,384 registered tril causal mask buffer elements (4 heads × 64 × 64).',
    ],
    codeRef: 'app/model.py: L73–L94',
    codeLines: [
      {
        lineNumber: 90,
        code: 'x = x + self.attention(self.layer_norm1(x))',
        explanation: 'Communication step: pre-norm + multi-head self-attention + residual skip.',
      },
      {
        lineNumber: 92,
        code: 'x = x + self.feed_forward(self.layer_norm2(x))',
        explanation: 'Computation step: pre-norm + 4× ReLU MLP + residual skip.',
      },
    ],
  };
}

export function getBlockSublayerSpec(
  blockIndex: number,
  part: 'ln1' | 'mha' | 'res1' | 'ln2' | 'ffn' | 'res2'
): ArchNodeSpec {
  const prefix = `self.blocks[${blockIndex}]`;
  const blockNum = blockIndex + 1;

  switch (part) {
    case 'ln1':
      return {
        id: `block_${blockIndex}_ln1`,
        label: `LayerNorm 1 (Block ${blockNum})`,
        subtitle: 'nn.LayerNorm(64)',
        modulePath: `${prefix}.layer_norm1`,
        kind: 'sublayer',
        inputShape: '(B, T, 64)',
        outputShape: '(B, T, 64)',
        getDynamicShapes: (B, T) => ({
          input: `(${B}, ${T}, 64)`,
          output: `(${B}, ${T}, 64)`,
        }),
        paramCount: 128,
        formula: 'u = γ₁ ⊙ ((x − μ) / √(σ² + ε)) + β₁',
        variables: [
          { symbol: 'x', shape: '(B, T, 64)', meaning: 'Unnormalized residual stream.' },
          { symbol: 'μ, σ²', shape: '(B, T, 1)', meaning: 'Mean and variance over the 64 channels.' },
          { symbol: 'γ₁, β₁', shape: '(64,)', meaning: 'Learnable scale and offset parameters.' },
        ],
        summary:
          'Pre-attention normalization standardizing each token’s 64-d vector before Q, K, and V projections.',
        intuition:
          'Normalizing inputs before attention keeps dot-product magnitudes well-behaved across training steps and depth.',
        transformation: 'Standardizes along dim=-1 while preserving (B, T, 64).',
        details: ['64 γ + 64 β = 128 trainable parameters.'],
        codeRef: 'app/model.py: L84, L90',
        codeLines: [
          {
            lineNumber: 90,
            code: 'self.layer_norm1(x)',
            explanation: 'Standardizes each token across its 64 embedding dimensions.',
          },
        ],
      };
    case 'mha':
      return {
        id: `block_${blockIndex}_mha`,
        label: `Multi-Head Self-Attention (Block ${blockNum})`,
        subtitle: '4 heads × 16d → proj(64)',
        modulePath: `${prefix}.attention`,
        kind: 'mha',
        inputShape: '(B, T, 64)',
        outputShape: '(B, T, 64)',
        getDynamicShapes: (B, T) => ({
          input: `(${B}, ${T}, 64)`,
          output: `(${B}, ${T}, 64)`,
        }),
        paramCount: 16640,
        bufferCount: 16384,
        formula: 'MHA(u) = Concat(head₀, head₁, head₂, head₃) W_O + b_O',
        variables: [
          { symbol: 'u', shape: '(B, T, 64)', meaning: 'Normalized input from layer_norm1.' },
          { symbol: 'head_h', shape: '(B, T, 16)', meaning: 'Independent causal attention head h ∈ {0,1,2,3}.' },
          { symbol: 'W_O', shape: '(64, 64)', meaning: 'Output projection mixing concatenated head outputs.' },
        ],
        summary:
          'Runs 4 independent causal SelfAttentionHead instances in parallel, concatenates them to 64 dims, and mixes via a linear projection.',
        intuition:
          'A single attention head creates one attention weighting over past characters. Four parallel 16-d heads let the block simultaneously attend to different context patterns (e.g., whitespace, punctuation, nearby prefixes).',
        transformation:
          'Splits into 4 × (B, T, 16) heads, concatenates to (B, T, 64), and projects back to (B, T, 64).',
        details: [
          '4 heads × 3,120 params = 12,480 Q/K/V params + 4,160 projection params.',
          'Click "Inspect MHA (10)" on the node to step through every internal operation.',
        ],
        codeRef: 'app/model.py: L40–L58',
        codeLines: [
          {
            lineNumber: 51,
            code: 'head_outputs = [head(x) for head in self.heads]',
            explanation: 'Computes 4 parallel causal attention heads → 4 × (B, T, 16).',
          },
          {
            lineNumber: 53,
            code: 'combined_output = torch.cat(head_outputs, dim=-1)',
            explanation: 'Joins head channels into (B, T, 64).',
          },
          {
            lineNumber: 55,
            code: 'output = self.projection(combined_output)',
            explanation: 'Applies Linear(64, 64) to mix features across heads.',
          },
        ],
      };
    case 'res1':
      return {
        id: `block_${blockIndex}_res1`,
        label: `Residual Addition 1 (Block ${blockNum})`,
        subtitle: 'x + MHA(LN₁(x))',
        modulePath: 'x + self.attention(self.layer_norm1(x))',
        kind: 'residual',
        inputShape: '(B, T, 64) + (B, T, 64)',
        outputShape: '(B, T, 64)',
        getDynamicShapes: (B, T) => ({
          input: `(${B}, ${T}, 64) + (${B}, ${T}, 64)`,
          output: `(${B}, ${T}, 64)`,
        }),
        paramCount: 0,
        formula: 'x′ = x + attention_out',
        variables: [
          { symbol: 'x', shape: '(B, T, 64)', meaning: 'Skip identity path bypassing attention.' },
          { symbol: 'attention_out', shape: '(B, T, 64)', meaning: 'Contextual refinement returned by MHA.' },
        ],
        summary:
          'Adds the attention refinement directly back onto the original residual stream.',
        intuition:
          'During backpropagation, addition passes gradients directly backward (∂(x + f(x))/∂x = I + ∂f/∂x), preventing vanishing gradients across stacked blocks.',
        transformation: 'Element-wise tensor addition preserving (B, T, 64).',
        details: ['0 trainable parameters.'],
        codeRef: 'app/model.py: L90',
        codeLines: [
          {
            lineNumber: 90,
            code: 'x = x + self.attention(self.layer_norm1(x))',
            explanation: 'Adds MHA contextual update onto input x.',
          },
        ],
      };
    case 'ln2':
      return {
        id: `block_${blockIndex}_ln2`,
        label: `LayerNorm 2 (Block ${blockNum})`,
        subtitle: 'nn.LayerNorm(64)',
        modulePath: `${prefix}.layer_norm2`,
        kind: 'sublayer',
        inputShape: '(B, T, 64)',
        outputShape: '(B, T, 64)',
        getDynamicShapes: (B, T) => ({
          input: `(${B}, ${T}, 64)`,
          output: `(${B}, ${T}, 64)`,
        }),
        paramCount: 128,
        formula: 'v = γ₂ ⊙ ((x′ − μ) / √(σ² + ε)) + β₂',
        variables: [
          { symbol: 'x′', shape: '(B, T, 64)', meaning: 'Residual stream after attention update.' },
          { symbol: 'γ₂, β₂', shape: '(64,)', meaning: 'Scale and shift weights (128 params).' },
        ],
        summary:
          'Pre-FFN normalization stabilizing activations entering the position-wise MLP.',
        intuition:
          'Keeps feature distributions calibrated before entering the 4× hidden expansion layer.',
        transformation: 'Standardizes along dim=-1 preserving (B, T, 64).',
        details: ['64 γ + 64 β = 128 trainable parameters.'],
        codeRef: 'app/model.py: L85, L92',
        codeLines: [
          {
            lineNumber: 92,
            code: 'self.layer_norm2(x)',
            explanation: 'Normalizes each token across 64 channels prior to FFN.',
          },
        ],
      };
    case 'ffn':
      return {
        id: `block_${blockIndex}_ffn`,
        label: `Feed-Forward Network (Block ${blockNum})`,
        subtitle: '64 → 256 (ReLU) → 64',
        modulePath: `${prefix}.feed_forward`,
        kind: 'sublayer',
        inputShape: '(B, T, 64)',
        outputShape: '(B, T, 64)',
        getDynamicShapes: (B, T) => ({
          input: `(${B}, ${T}, 64) → (${B}, ${T}, 256) → (${B}, ${T}, 64)`,
          output: `(${B}, ${T}, 64)`,
        }),
        paramCount: 33088,
        formula: 'FFN(v) = W₂ · ReLU(W₁ v + b₁) + b₂',
        variables: [
          { symbol: 'W₁, b₁', shape: '(256, 64), (256,)', meaning: 'Expansion projection (16,640 params).' },
          { symbol: 'ReLU', shape: 'element-wise', meaning: 'max(0, z) non-linearity introducing sparsity.' },
          { symbol: 'W₂, b₂', shape: '(64, 256), (64,)', meaning: 'Compression projection back to residual width (16,448 params).' },
        ],
        summary:
          'Position-wise two-layer MLP expanding embedding width 4× (64 → 256), applying ReLU, and projecting back to 64.',
        intuition:
          'Attention is purely a weighted average of Value vectors. FFN supplies non-linear computation at each token independently so the model can synthesize richer features from the gathered context.',
        transformation:
          '(B, T, 64) → (B, T, 256) → ReLU → (B, T, 64).',
        details: [
          '33,088 params per block (~66% of block parameters).',
        ],
        codeRef: 'app/model.py: L60–L71',
        codeLines: [
          {
            lineNumber: 64,
            code: 'nn.Linear(embedding_dim, 4 * embedding_dim),',
            explanation: 'Expands each token from 64 to 256 hidden features.',
          },
          {
            lineNumber: 65,
            code: 'nn.ReLU(),',
            explanation: 'Zeros negative activations element-wise.',
          },
          {
            lineNumber: 66,
            code: 'nn.Linear(4 * embedding_dim, embedding_dim)',
            explanation: 'Projects back from 256 to 64 channels.',
          },
        ],
      };
    case 'res2':
      return {
        id: `block_${blockIndex}_res2`,
        label: `Residual Addition 2 (Block ${blockNum})`,
        subtitle: "x' + FFN(LN₂(x'))",
        modulePath: 'x + self.feed_forward(self.layer_norm2(x))',
        kind: 'residual',
        inputShape: '(B, T, 64) + (B, T, 64)',
        outputShape: '(B, T, 64)',
        getDynamicShapes: (B, T) => ({
          input: `(${B}, ${T}, 64) + (${B}, ${T}, 64)`,
          output: `(${B}, ${T}, 64)`,
        }),
        paramCount: 0,
        formula: 'x_out = x′ + ffn_out',
        variables: [
          { symbol: 'x′', shape: '(B, T, 64)', meaning: 'Residual stream entering the FFN sub-layer.' },
          { symbol: 'ffn_out', shape: '(B, T, 64)', meaning: 'Non-linear token update from FeedForward.' },
        ],
        summary:
          'Adds the FFN update back onto the residual stream to produce the block’s final output.',
        intuition:
          'Lets each block behave as an incremental refinement rather than forcing every block to relearn the identity mapping.',
        transformation: 'Element-wise addition preserving (B, T, 64).',
        details: ['0 trainable parameters. Passes directly into the next block or final_norm.'],
        codeRef: 'app/model.py: L92',
        codeLines: [
          {
            lineNumber: 92,
            code: 'x = x + self.feed_forward(self.layer_norm2(x))',
            explanation: 'Adds the MLP update onto residual stream x.',
          },
        ],
      };
  }
}

export type MhaStepPart =
  | 'q'
  | 'k'
  | 'v'
  | 'scores'
  | 'scale'
  | 'mask'
  | 'softmax'
  | 'agg'
  | 'concat'
  | 'proj';

export function getMhaStepSpec(
  blockIndex: number,
  step: MhaStepPart
): ArchNodeSpec {
  const prefix = `self.blocks[${blockIndex}].attention`;
  const bLabel = `Block ${blockIndex + 1}`;

  const table: Record<MhaStepPart, Omit<ArchNodeSpec, 'id'>> = {
    q: {
      label: `Query Projection (${bLabel})`,
      subtitle: 'head.query(x) × 4',
      modulePath: `${prefix}.heads[h].query`,
      kind: 'mha-step',
      inputShape: '(B, T, 64)',
      outputShape: '(B, T, 16) per head',
      getDynamicShapes: (B, T) => ({
        input: `(${B}, ${T}, 64)`,
        output: `(${B}, ${T}, 16) per head`,
      }),
      paramCount: 4160,
      formula: 'Q_h = u W_Q,hᵀ + b_Q,h',
      variables: [
        { symbol: 'u', shape: '(B, T, 64)', meaning: 'Normalized token vectors from layer_norm1.' },
        { symbol: 'W_Q,h', shape: '(16, 64)', meaning: 'Learned query projection matrix for head h.' },
        { symbol: 'Q_h', shape: '(B, T, 16)', meaning: 'Query vectors representing what each token is searching for.' },
      ],
      summary:
        'Projects each token into a 16-d Query vector specifying what kind of context it wants to retrieve.',
      intuition:
        'Instead of comparing raw embeddings directly, separate learned Q and K matrices allow asymmetric relationships (token A querying token B need not match B querying A).',
      transformation: 'Linear(64 → 16) per head across 4 heads.',
      details: ['1,040 params per head × 4 heads = 4,160 total params.'],
      codeRef: 'app/model.py: L11, L24',
      codeLines: [
        {
          lineNumber: 24,
          code: 'Q = self.query(x)',
          explanation: 'Projects normalized input x (B, T, 64) to Query tensor (B, T, 16).',
        },
      ],
    },
    k: {
      label: `Key Projection (${bLabel})`,
      subtitle: 'head.key(x) × 4',
      modulePath: `${prefix}.heads[h].key`,
      kind: 'mha-step',
      inputShape: '(B, T, 64)',
      outputShape: '(B, T, 16) per head',
      getDynamicShapes: (B, T) => ({
        input: `(${B}, ${T}, 64)`,
        output: `(${B}, ${T}, 16) per head`,
      }),
      paramCount: 4160,
      formula: 'K_h = u W_K,hᵀ + b_K,h',
      variables: [
        { symbol: 'u', shape: '(B, T, 64)', meaning: 'Normalized token vectors.' },
        { symbol: 'W_K,h', shape: '(16, 64)', meaning: 'Learned key projection matrix for head h.' },
        { symbol: 'K_h', shape: '(B, T, 16)', meaning: 'Key vectors advertising what information each token holds.' },
      ],
      summary:
        'Projects each token into a 16-d Key vector matched against incoming Query vectors.',
      intuition:
        'Think of Keys as searchable index tags exposed by every past token so Queries can score relevance via dot products.',
      transformation: 'Linear(64 → 16) per head across 4 heads.',
      details: ['1,040 params per head × 4 heads = 4,160 total params.'],
      codeRef: 'app/model.py: L10, L23',
      codeLines: [
        {
          lineNumber: 23,
          code: 'K = self.key(x)',
          explanation: 'Projects normalized input x (B, T, 64) to Key tensor (B, T, 16).',
        },
      ],
    },
    v: {
      label: `Value Projection (${bLabel})`,
      subtitle: 'head.value(x) × 4',
      modulePath: `${prefix}.heads[h].value`,
      kind: 'mha-step',
      inputShape: '(B, T, 64)',
      outputShape: '(B, T, 16) per head',
      getDynamicShapes: (B, T) => ({
        input: `(${B}, ${T}, 64)`,
        output: `(${B}, ${T}, 16) per head`,
      }),
      paramCount: 4160,
      formula: 'V_h = u W_V,hᵀ + b_V,h',
      variables: [
        { symbol: 'u', shape: '(B, T, 64)', meaning: 'Normalized token vectors.' },
        { symbol: 'W_V,h', shape: '(16, 64)', meaning: 'Learned value projection matrix for head h.' },
        { symbol: 'V_h', shape: '(B, T, 16)', meaning: 'Payload vectors aggregated once attention weights are computed.' },
      ],
      summary:
        'Projects each token into a 16-d Value vector representing the information actually passed forward when attended to.',
      intuition:
        'Separating K (for matching) from V (for content transfer) lets a token advertise one pattern and pass different information downstream.',
      transformation: 'Linear(64 → 16) per head across 4 heads.',
      details: ['1,040 params per head × 4 heads = 4,160 total params.'],
      codeRef: 'app/model.py: L12, L25',
      codeLines: [
        {
          lineNumber: 25,
          code: 'V = self.value(x)',
          explanation: 'Projects normalized input x (B, T, 64) to Value tensor (B, T, 16).',
        },
      ],
    },
    scores: {
      label: `Attention Score Calculation (${bLabel})`,
      subtitle: 'Q @ Kᵀ',
      modulePath: `${prefix}.heads[h].forward`,
      kind: 'mha-step',
      inputShape: '(B, T, 16) × (B, 16, T)',
      outputShape: '(B, T, T) per head',
      getDynamicShapes: (B, T) => ({
        input: `(${B}, ${T}, 16) @ (${B}, 16, ${T})`,
        output: `(${B}, ${T}, ${T}) per head`,
      }),
      paramCount: 0,
      formula: 'Attention(Q, K, V) = softmax(Q Kᵀ / √dₖ) V  ·  scores = Q @ Kᵀ',
      variables: [
        { symbol: 'Q', shape: '(B, T, 16)', meaning: 'Query matrix (what each position is looking for).' },
        { symbol: 'Kᵀ', shape: '(B, 16, T)', meaning: 'Key matrix transposed on its last two axes so inner dim 16 aligns.' },
        { symbol: 'scores', shape: '(B, T, T)', meaning: 'Raw dot-product affinity scores: scores[i, j] = Q[i] · K[j].' },
      ],
      summary:
        'Computes pairwise alignment scores between every Query position i and every Key position j.',
      intuition:
        'Transposing K swaps (B, T, 16) to (B, 16, T) so batched matrix multiplication yields all T × T query-key dot products in one operation. Higher dot products mean stronger alignment.',
      transformation:
        '(B, T, 16) @ (B, 16, T) → (B, T, T) per head.',
      details: ['0 trainable parameters; pure matrix multiplication.'],
      codeRef: 'app/model.py: L27',
      codeLines: [
        {
          lineNumber: 27,
          code: 'scores = Q @ K.transpose(-2, -1)',
          explanation: 'Swaps T and 16 on K so Q @ Kᵀ produces the T×T affinity grid.',
        },
      ],
    },
    scale: {
      label: `Scaling (${bLabel})`,
      subtitle: '÷ √head_size (÷ 4.0)',
      modulePath: 'scores / (K.shape[-1] ** 0.5)',
      kind: 'mha-step',
      inputShape: '(B, T, T)',
      outputShape: '(B, T, T)',
      getDynamicShapes: (B, T) => ({
        input: `(${B}, ${T}, ${T})`,
        output: `(${B}, ${T}, ${T})`,
      }),
      paramCount: 0,
      formula: 'scores_scaled = (Q Kᵀ) / √dₖ   (here √dₖ = √16 = 4.0)',
      variables: [
        { symbol: 'dₖ', shape: '16', meaning: 'Key/head dimension (K.shape[-1] = 64 // 4 = 16).' },
        { symbol: '√dₖ', shape: '4.0', meaning: 'Square root normalization factor.' },
      ],
      summary:
        'Divides raw dot-product scores by √dₖ = 4.0 before applying the causal mask and softmax.',
      intuition:
        'When Q and K components have unit variance, the dot product across dₖ dimensions has variance dₖ (16). Dividing by √dₖ restores variance to ~1 so extreme logits do not push softmax gradients toward zero.',
      transformation: 'Element-wise division by 4.0 preserving (B, T, T).',
      details: ['Notice the code uses K.shape[-1] ** 0.5 dynamically.'],
      codeRef: 'app/model.py: L28',
      codeLines: [
        {
          lineNumber: 28,
          code: 'scores = scores / (K.shape[-1] ** 0.5)',
          explanation: 'Scales down dot products by √16 = 4.0 to keep softmax gradients healthy.',
        },
      ],
    },
    mask: {
      label: `Causal Mask (${bLabel})`,
      subtitle: 'tril[:T, :T] == 0 → −∞',
      modulePath: 'scores.masked_fill(self.tril[:T, :T] == 0, -inf)',
      kind: 'mha-step',
      inputShape: '(B, T, T) + tril(64, 64)',
      outputShape: '(B, T, T)',
      getDynamicShapes: (B, T) => ({
        input: `(${B}, ${T}, ${T}) + tril[:${T}, :${T}]`,
        output: `(${B}, ${T}, ${T})`,
      }),
      paramCount: 0,
      bufferCount: 16384,
      formula: 'scores[i, j] = −∞  for all j > i',
      variables: [
        { symbol: 'tril', shape: '(64, 64)', meaning: 'Lower-triangular 1s/0s buffer registered per head.' },
        { symbol: 'tril[:T, :T]', shape: '(T, T)', meaning: 'Sliced to match current sequence length T.' },
      ],
      summary:
        'Forces future positions (j > i) to −∞ so token i can only attend to past and current positions (j ≤ i).',
      intuition:
        'MiniGPT is trained to predict the next character from preceding characters. Allowing position i to read position i+1 would leak the answer during training.',
      transformation:
        'Masked cells become −∞ before softmax while preserving (B, T, T).',
      details: [
        '4 heads × 64 × 64 = 16,384 non-trainable buffer entries per block.',
      ],
      codeRef: 'app/model.py: L14–L17, L30–L33',
      codeLines: [
        {
          lineNumber: 30,
          code: 'scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))',
          explanation: 'Replaces upper-triangular future scores with −inf prior to softmax.',
        },
      ],
    },
    softmax: {
      label: `Softmax (${bLabel})`,
      subtitle: 'softmax(scores, dim=-1)',
      modulePath: 'torch.softmax(scores, dim=-1)',
      kind: 'mha-step',
      inputShape: '(B, T, T)',
      outputShape: '(B, T, T)',
      getDynamicShapes: (B, T) => ({
        input: `(${B}, ${T}, ${T})`,
        output: `(${B}, ${T}, ${T})`,
      }),
      paramCount: 0,
      formula: 'weights[i, j] = exp(s_ij) / ∑_{k ≤ i} exp(s_ik)',
      variables: [
        { symbol: 's_ij', shape: 'scalar', meaning: 'Scaled, causally masked score from query i to key j.' },
        { symbol: 'weights[i, :]', shape: '(T,)', meaning: 'Probability distribution over keys summing to 1.0.' },
      ],
      summary:
        'Exponentiates and normalizes each query row so attention weights are non-negative and sum strictly to 1.0.',
      intuition:
        'Because exp(−inf) = 0, masked future tokens automatically receive exact 0.0 attention weight while allowed past tokens compete proportionally.',
      transformation: 'Normalizes across dim=-1 (key axis) preserving (B, T, T).',
      details: ['Every row sums to 1.0 along the last dimension.'],
      codeRef: 'app/model.py: L35',
      codeLines: [
        {
          lineNumber: 35,
          code: 'weights = torch.softmax(scores, dim=-1)',
          explanation: 'Converts masked scores into causal attention weights summing to 1 per row.',
        },
      ],
    },
    agg: {
      label: `Weighted Value Aggregation (${bLabel})`,
      subtitle: 'weights @ V',
      modulePath: 'output = weights @ V',
      kind: 'mha-step',
      inputShape: '(B, T, T) × (B, T, 16)',
      outputShape: '(B, T, 16) per head',
      getDynamicShapes: (B, T) => ({
        input: `(${B}, ${T}, ${T}) @ (${B}, ${T}, 16)`,
        output: `(${B}, ${T}, 16) per head`,
      }),
      paramCount: 0,
      formula: 'head_out[i] = ∑_{j ≤ i} weights[i, j] · V[j]',
      variables: [
        { symbol: 'weights', shape: '(B, T, T)', meaning: 'Causal softmax probabilities.' },
        { symbol: 'V', shape: '(B, T, 16)', meaning: 'Value vectors for every position.' },
        { symbol: 'head_out', shape: '(B, T, 16)', meaning: 'Contextual summary vector returned by one head.' },
      ],
      summary:
        'Computes a weighted blend of Value vectors for each token according to its softmax attention weights.',
      intuition:
        'This is where context flows across time: token i pulls in information from earlier positions j ≤ i proportional to weights[i, j].',
      transformation: '(B, T, T) @ (B, T, 16) → (B, T, 16) per head.',
      details: ['Completes SelfAttentionHead.forward().'],
      codeRef: 'app/model.py: L37–L38',
      codeLines: [
        {
          lineNumber: 37,
          code: 'output = weights @ V',
          explanation: 'Aggregates Value vectors using the causal softmax weights → (B, T, 16).',
        },
      ],
    },
    concat: {
      label: `Head Concatenation (${bLabel})`,
      subtitle: 'cat([h₀, h₁, h₂, h₃], dim=-1)',
      modulePath: `${prefix}.forward`,
      kind: 'mha-step',
      inputShape: '4 × (B, T, 16)',
      outputShape: '(B, T, 64)',
      getDynamicShapes: (B, T) => ({
        input: `4 × (${B}, ${T}, 16)`,
        output: `(${B}, ${T}, 64)`,
      }),
      paramCount: 0,
      formula: 'combined = torch.cat([h₀, h₁, h₂, h₃], dim=-1)',
      variables: [
        { symbol: 'h₀..h₃', shape: '(B, T, 16)', meaning: 'Outputs from the 4 parallel attention heads.' },
        { symbol: 'combined', shape: '(B, T, 64)', meaning: 'Concatenated 64-d channel vector per token.' },
      ],
      summary:
        'Concatenates the four 16-d head outputs side by side along the channel dimension back to width 64.',
      intuition:
        'Restores the model’s 64-d channel dimensionality so all heads contribute distinct feature slices to the next linear projection.',
      transformation: '4 × (B, T, 16) → (B, T, 64).',
      details: ['0 trainable parameters.'],
      codeRef: 'app/model.py: L51–L53',
      codeLines: [
        {
          lineNumber: 53,
          code: 'combined_output = torch.cat(head_outputs, dim=-1)',
          explanation: 'Concatenates four (B, T, 16) tensors along dim=-1 → (B, T, 64).',
        },
      ],
    },
    proj: {
      label: `Output Projection (${bLabel})`,
      subtitle: 'nn.Linear(64, 64)',
      modulePath: `${prefix}.projection`,
      kind: 'mha-step',
      inputShape: '(B, T, 64)',
      outputShape: '(B, T, 64)',
      getDynamicShapes: (B, T) => ({
        input: `(${B}, ${T}, 64)`,
        output: `(${B}, ${T}, 64)`,
      }),
      paramCount: 4160,
      formula: 'mha_out = combined W_Oᵀ + b_O',
      variables: [
        { symbol: 'combined', shape: '(B, T, 64)', meaning: 'Concatenated multi-head output.' },
        { symbol: 'W_O, b_O', shape: '(64, 64), (64,)', meaning: 'Cross-head mixing linear layer (4,160 params).' },
      ],
      summary:
        'Applies a learned linear projection across all 64 channels to combine information discovered by the 4 separate heads.',
      intuition:
        'Without this projection, the 4 heads would stay isolated in separate 16-d slices. W_O lets them interact before merging back into the residual stream.',
      transformation: 'Linear(64 → 64) keeping shape (B, T, 64).',
      details: ['64 × 64 + 64 = 4,160 trainable parameters.'],
      codeRef: 'app/model.py: L48, L55',
      codeLines: [
        {
          lineNumber: 55,
          code: 'output = self.projection(combined_output)',
          explanation: 'Mixes all 4 concatenated heads via nn.Linear(64, 64).',
        },
      ],
    },
  };

  return {
    id: `block_${blockIndex}_mha_${step}`,
    ...table[step],
  };
}

export function resolveArchNodeSpec(nodeId: string): ArchNodeSpec | null {
  if (ARCH_NODE_CATALOG[nodeId]) {
    return ARCH_NODE_CATALOG[nodeId];
  }

  const blockMatch = /^block_([0-3])$/.exec(nodeId);
  if (blockMatch) {
    return getBlockSpec(Number(blockMatch[1]));
  }

  const subMatch = /^block_([0-3])_(ln1|mha|res1|ln2|ffn|res2)$/.exec(nodeId);
  if (subMatch) {
    return getBlockSublayerSpec(
      Number(subMatch[1]),
      subMatch[2] as 'ln1' | 'mha' | 'res1' | 'ln2' | 'ffn' | 'res2'
    );
  }

  const mhaMatch =
    /^block_([0-3])_mha_(q|k|v|scores|scale|mask|softmax|agg|concat|proj)$/.exec(
      nodeId
    );
  if (mhaMatch) {
    return getMhaStepSpec(Number(mhaMatch[1]), mhaMatch[2] as MhaStepPart);
  }

  return null;
}

export const TENSOR_STAGES: TensorStage[] = [
  {
    id: 'idx',
    step: 1,
    name: 'Token Indices',
    modulePath: 'idx',
    operation: 'Input integer IDs',
    category: 'embedding',
    getShape: (B, T) => [B, T],
    formatShape: (B, T) => `(${B}, ${T})`,
    explanation: 'Batch of character token IDs in [0, 97]. dtype = torch.long.',
    sampleRows: 1,
    sampleCols: 8,
  },
  {
    id: 'tok_emb',
    step: 2,
    name: 'Token Embeddings',
    modulePath: 'token_embedding_table(idx)',
    operation: 'Embedding lookup (98 → 64)',
    category: 'embedding',
    getShape: (B, T) => [B, T, 64],
    formatShape: (B, T) => `(${B}, ${T}, 64)`,
    explanation: 'Each integer ID fetches its learned 64-d row from the (98, 64) table.',
    sampleRows: 8,
    sampleCols: 16,
  },
  {
    id: 'pos_emb',
    step: 3,
    name: 'Position Embeddings',
    modulePath: 'position_embedding_table(arange(T))',
    operation: 'Embedding lookup (64 → 64)',
    category: 'embedding',
    getShape: (_B, T) => [T, 64],
    formatShape: (_B, T) => `(${T}, 64)`,
    broadcastNote: 'Broadcast to (B, T, 64) when added to token embeddings.',
    explanation: 'Learned positional vectors for indices 0..T−1 (max 64).',
    sampleRows: 8,
    sampleCols: 16,
  },
  {
    id: 'ln1',
    step: 4,
    name: 'Pre-Attention LayerNorm',
    modulePath: 'blocks[0].layer_norm1(x)',
    operation: 'Normalize across C = 64',
    category: 'norm',
    getShape: (B, T) => [B, T, 64],
    formatShape: (B, T) => `(${B}, ${T}, 64)`,
    explanation:
      'Zero-mean, unit-variance normalization per token across embedding dims, scaled by γ and shifted by β.',
    sampleRows: 8,
    sampleCols: 16,
  },
  {
    id: 'qkv_head',
    step: 5,
    name: 'Single Head Q / K / V',
    modulePath: 'head.query(x), key(x), value(x)',
    operation: 'Linear(64 → 16) × 3 per head',
    category: 'attention',
    getShape: (B, T) => [B, T, 16],
    formatShape: (B, T) => `(${B}, ${T}, 16)`,
    explanation:
      'Each of the 4 heads projects the 64-d vector down to head_size = 64 / 4 = 16.',
    sampleRows: 8,
    sampleCols: 16,
  },
  {
    id: 'attn_scores',
    step: 6,
    name: 'Attention Weights',
    modulePath: 'softmax(mask(Q @ Kᵀ / √16))',
    operation: 'Scaled dot-product + causal mask',
    category: 'attention',
    getShape: (B, T) => [B, T, T],
    formatShape: (B, T) => `(${B}, ${T}, ${T})`,
    explanation:
      'Pairwise token affinity matrix. Upper triangle is masked to −inf before softmax so rows sum to 1.0.',
    sampleRows: 8,
    sampleCols: 8,
  },
  {
    id: 'mha_concat',
    step: 7,
    name: 'Multi-Head Concat & Proj',
    modulePath: 'projection(cat([h₀..h₃], dim=-1))',
    operation: '4 × (B, T, 16) → (B, T, 64)',
    category: 'attention',
    getShape: (B, T) => [B, T, 64],
    formatShape: (B, T) => `(${B}, ${T}, 64)`,
    explanation:
      'Concatenates all 4 head outputs along the last dim and linearly mixes them via (64, 64) projection.',
    sampleRows: 8,
    sampleCols: 16,
  },
  {
    id: 'ffn_hidden',
    step: 8,
    name: 'FFN Hidden Expansion',
    modulePath: 'feed_forward.network[0..1]',
    operation: 'ReLU(Linear(64 → 256))',
    category: 'ffn',
    getShape: (B, T) => [B, T, 256],
    formatShape: (B, T) => `(${B}, ${T}, 256)`,
    explanation:
      'Widens representation 4× to 256 channels before ReLU sparsity cuts negative activations to 0.',
    sampleRows: 8,
    sampleCols: 16,
  },
  {
    id: 'block_out',
    step: 9,
    name: 'Residual Block Output',
    modulePath: 'blocks[3] output → final_norm',
    operation: 'Shape preserved across 4 blocks',
    category: 'residual',
    getShape: (B, T) => [B, T, 64],
    formatShape: (B, T) => `(${B}, ${T}, 64)`,
    explanation:
      'After all 4 blocks and final_norm, every token retains a 64-d contextual embedding.',
    sampleRows: 8,
    sampleCols: 16,
  },
  {
    id: 'logits',
    step: 10,
    name: 'Vocabulary Logits',
    modulePath: 'language_head(x)',
    operation: 'Linear(64 → 98)',
    category: 'head',
    getShape: (B, T) => [B, T, 98],
    formatShape: (B, T) => `(${B}, ${T}, 98)`,
    explanation:
      'Unnormalized scores over all 98 characters at each position. Generation reads logits[:, -1, :] → (B, 98).',
    sampleRows: 8,
    sampleCols: 16,
  },
];
