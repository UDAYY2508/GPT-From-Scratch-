import type {
  CodeModuleGuide,
  CurriculumChapter,
  KnowledgeQuestion,
} from '../types/lab';

export const CURRICULUM_CHAPTERS: CurriculumChapter[] = [
  {
    number: 1,
    sectionId: 'chapter-1',
    title: 'Neural Network Foundations',
    subtitle: 'Neurons, forward pass, ReLU, loss, gradient descent & backprop',
    topics: [
      'Neurons, weights & biases',
      'Forward propagation',
      'ReLU & non-linearities',
      'Loss functions & gradient descent',
      'Backpropagation',
    ],
    linkedLab: 'training',
    linkedLabLabel: 'Training Lab',
  },
  {
    number: 2,
    sectionId: 'chapter-2',
    title: 'Tokenization and Embeddings',
    subtitle: 'Character vocab (V=98), stoi/itos, token & positional embeddings',
    topics: [
      'Character-level vocabulary (V=98)',
      'stoi / encode & itos / decode',
      'Token embedding table (98 × 64)',
      'Positional embedding table (64 × 64)',
      'Broadcasting addition',
    ],
    linkedLab: 'tensors',
    linkedLabLabel: 'Tensor Visualizer',
  },
  {
    number: 3,
    sectionId: 'chapter-3',
    title: 'Self-Attention',
    subtitle: 'Q/K/V projections, scaled dot-product, causal tril mask & softmax',
    topics: [
      'Query, Key, and Value projections',
      'Q @ Kᵀ dot-product scores',
      'Scaling by √head_size (÷ 4)',
      'Causal tril masking (−inf)',
      'Softmax & weighted Value sum',
    ],
    linkedLab: 'attention',
    linkedLabLabel: 'Attention Explorer',
  },
  {
    number: 4,
    sectionId: 'chapter-4',
    title: 'Multi-Head Attention',
    subtitle: '4 parallel 16-d heads, channel concatenation & output projection',
    topics: [
      'Parallel attention subspaces (4 heads × 16d)',
      'Independent Q/K/V projections per head',
      'Channel concatenation (4 × 16 → 64)',
      'Output linear mixing projection',
    ],
    linkedLab: 'attention',
    linkedLabLabel: 'Attention Explorer',
  },
  {
    number: 5,
    sectionId: 'chapter-5',
    title: 'Transformer Block',
    subtitle: 'Pre-LayerNorm, residual connections & 4× ReLU feed-forward MLP',
    topics: [
      'Pre-LayerNorm stabilization',
      'Residual skip highways',
      'Position-wise FeedForward (64 → 256 → 64)',
      'Information flow through 4 stacked blocks',
    ],
    linkedLab: 'architecture',
    linkedLabLabel: 'Architecture Explorer',
  },
  {
    number: 6,
    sectionId: 'chapter-6',
    title: 'GPT Architecture and Training',
    subtitle: 'Full forward pass, logits, cross-entropy, AdamW & loss curves',
    topics: [
      'Complete 11-step forward pass',
      'Final LayerNorm & Language Head',
      'Cross-entropy over vocabulary logits',
      'AdamW optimization & train/val curves',
    ],
    linkedLab: 'architecture',
    linkedLabLabel: 'Architecture Explorer',
  },
  {
    number: 7,
    sectionId: 'chapter-7',
    title: 'Inference and Text Generation',
    subtitle: 'Autoregressive loop, context crop (≤64), sampling & temperature',
    topics: [
      'Autoregressive loop & idx[:, -64:] crop',
      'Next-character softmax & multinomial sampling',
      'Conceptual: temperature, top-k & top-p',
    ],
    linkedLab: 'generation',
    linkedLabLabel: 'Generation Playground',
  },
];

export const CODE_MODULES: CodeModuleGuide[] = [
  {
    id: 'gpt_forward',
    title: 'Full Forward Pass',
    className: 'GPTLanguageModel.forward',
    filePath: 'app/model.py',
    lineRange: 'L136–L152',
    summary:
      'Maps a batch of character token IDs (B, T) through embeddings, 4 Transformer blocks, final normalization, and the vocabulary projection to produce next-token logits (B, T, 98).',
    lines: [
      {
        lineNumber: 137,
        code: 'B, T = idx.shape',
        explanation:
          'Unpacks batch size B and sequence length T (constrained to T ≤ 64 by position_embedding_table and tril).',
        targetNodeId: 'input_ids',
      },
      {
        lineNumber: 139,
        code: 'token_embeddings = self.token_embedding_table(idx)',
        explanation:
          'Looks up a learned 64-d vector for every token ID, producing shape (B, T, 64).',
        targetNodeId: 'token_emb',
      },
      {
        lineNumber: 141,
        code: 'positions = torch.arange(T, device=idx.device)',
        explanation:
          'Builds integer position indices [0, 1, ..., T-1] on the same device as idx.',
        targetNodeId: 'pos_emb',
      },
      {
        lineNumber: 143,
        code: 'position_embeddings = self.position_embedding_table(positions)',
        explanation:
          'Looks up a learned 64-d positional vector per sequence index, yielding shape (T, 64).',
        targetNodeId: 'pos_emb',
      },
      {
        lineNumber: 145,
        code: 'x = token_embeddings + position_embeddings',
        explanation:
          'Broadcasts (T, 64) across batch B and adds it element-wise to token_embeddings → (B, T, 64).',
        targetNodeId: 'emb_add',
      },
      {
        lineNumber: 147,
        code: 'x = self.blocks(x)',
        explanation:
          'Sequentially applies TransformerBlock 0, 1, 2, and 3 while preserving shape (B, T, 64).',
        targetNodeId: 'block_0',
      },
      {
        lineNumber: 149,
        code: 'x = self.final_norm(x)',
        explanation:
          'Applies final LayerNorm across the 64 channels after the last residual addition.',
        targetNodeId: 'final_norm',
      },
      {
        lineNumber: 151,
        code: 'logits = self.language_head(x)',
        explanation:
          'Linearly projects each 64-d hidden state to 98 unnormalized character scores → (B, T, 98).',
        targetNodeId: 'lm_head',
      },
    ],
  },
  {
    id: 'transformer_block',
    title: 'Transformer Block',
    className: 'TransformerBlock.forward',
    filePath: 'app/model.py',
    lineRange: 'L88–L94',
    summary:
      'Pre-norm residual decoder block: normalizes before multi-head self-attention, adds the residual skip connection, normalizes again before the FFN MLP, and adds the second residual connection.',
    lines: [
      {
        lineNumber: 90,
        code: 'x = x + self.attention(self.layer_norm1(x))',
        explanation:
          'Normalizes x via layer_norm1, computes 4-head causal self-attention, and adds the result back onto the unnormalized stream x.',
        targetNodeId: 'block_0_res1',
      },
      {
        lineNumber: 92,
        code: 'x = x + self.feed_forward(self.layer_norm2(x))',
        explanation:
          'Normalizes the updated stream via layer_norm2, applies the 64→256→64 ReLU MLP per token, and adds it back.',
        targetNodeId: 'block_0_res2',
      },
    ],
  },
  {
    id: 'self_attention_head',
    title: 'Scaled Causal Attention',
    className: 'SelfAttentionHead.forward',
    filePath: 'app/model.py',
    lineRange: 'L20–L38',
    summary:
      'Single causal self-attention head projecting 64-d token vectors into 16-d Query, Key, and Value spaces, masking future positions, and aggregating values via softmax.',
    lines: [
      {
        lineNumber: 23,
        code: 'K = self.key(x)',
        explanation:
          'Projects input x (B, T, 64) to Key vectors (B, T, 16) advertising each token’s content.',
        targetNodeId: 'block_0_mha_k',
      },
      {
        lineNumber: 24,
        code: 'Q = self.query(x)',
        explanation:
          'Projects input x (B, T, 64) to Query vectors (B, T, 16) representing what context each token looks for.',
        targetNodeId: 'block_0_mha_q',
      },
      {
        lineNumber: 25,
        code: 'V = self.value(x)',
        explanation:
          'Projects input x (B, T, 64) to Value vectors (B, T, 16) containing the information payload to aggregate.',
        targetNodeId: 'block_0_mha_v',
      },
      {
        lineNumber: 27,
        code: 'scores = Q @ K.transpose(-2, -1)',
        explanation:
          'Computes pairwise dot products between queries and keys → raw affinity matrix (B, T, T).',
        targetNodeId: 'block_0_mha_scores',
      },
      {
        lineNumber: 28,
        code: 'scores = scores / (K.shape[-1] ** 0.5)',
        explanation:
          'Divides scores by √head_size = √16 = 4.0 to keep dot-product variance near 1 before softmax.',
        targetNodeId: 'block_0_mha_scale',
      },
      {
        lineNumber: 30,
        code: 'scores = scores.masked_fill(self.tril[:T, :T] == 0, float("-inf"))',
        explanation:
          'Sets upper-triangular future positions (j > i) to −inf so exp(−inf) = 0 after softmax.',
        targetNodeId: 'block_0_mha_mask',
      },
      {
        lineNumber: 35,
        code: 'weights = torch.softmax(scores, dim=-1)',
        explanation:
          'Normalizes each query row across keys (dim=-1) into non-negative weights summing to 1.0.',
        targetNodeId: 'block_0_mha_softmax',
      },
      {
        lineNumber: 37,
        code: 'output = weights @ V',
        explanation:
          'Multiplies (B, T, T) attention probabilities by (B, T, 16) Values to produce contextual head output (B, T, 16).',
        targetNodeId: 'block_0_mha_agg',
      },
    ],
  },
  {
    id: 'multi_head_attention',
    title: 'Multi-Head & Projection',
    className: 'MultiHeadAttention.forward',
    filePath: 'app/model.py',
    lineRange: 'L50–L58',
    summary:
      'Runs 4 independent SelfAttentionHead modules in parallel, concatenates their 16-d outputs back to 64 dimensions, and mixes them with a linear output projection.',
    lines: [
      {
        lineNumber: 51,
        code: 'head_outputs = [head(x) for head in self.heads]',
        explanation:
          'Evaluates all 4 SelfAttentionHead instances independently on x → four tensors of shape (B, T, 16).',
        targetNodeId: 'block_0_mha',
      },
      {
        lineNumber: 53,
        code: 'combined_output = torch.cat(head_outputs, dim=-1)',
        explanation:
          'Concatenates along the channel axis (dim=-1): 4 × 16 = 64 → shape (B, T, 64).',
        targetNodeId: 'block_0_mha_concat',
      },
      {
        lineNumber: 55,
        code: 'output = self.projection(combined_output)',
        explanation:
          'Applies nn.Linear(64, 64) to mix features across all 4 heads before returning to the residual add.',
        targetNodeId: 'block_0_mha_proj',
      },
    ],
  },
  {
    id: 'feed_forward',
    title: 'Feed-Forward MLP',
    className: 'FeedForward.forward',
    filePath: 'app/model.py',
    lineRange: 'L60–L71',
    summary:
      'Position-wise two-layer network that expands each token vector 4× (64 → 256), zeros negative entries via ReLU, and projects back to 64.',
    lines: [
      {
        lineNumber: 64,
        code: 'nn.Linear(embedding_dim, 4 * embedding_dim)',
        explanation:
          'Projects every token independently from 64 dimensions to 256 hidden features (16,640 trainable params).',
        targetNodeId: 'block_0_ffn',
      },
      {
        lineNumber: 65,
        code: 'nn.ReLU()',
        explanation:
          'Applies max(0, z) element-wise so the network can represent non-linear feature interactions.',
        targetNodeId: 'block_0_ffn',
      },
      {
        lineNumber: 66,
        code: 'nn.Linear(4 * embedding_dim, embedding_dim)',
        explanation:
          'Compresses 256 hidden features back down to 64 dimensions (16,448 params) to match the residual stream.',
        targetNodeId: 'block_0_ffn',
      },
    ],
  },
];

export const ARCHITECTURE_KNOWLEDGE_CHECKS: KnowledgeQuestion[] = [
  {
    id: 'chk-scale',
    question:
      'In MiniGPT, embedding_dim = 64 and num_heads = 4. What scalar divides Q @ Kᵀ in SelfAttentionHead.forward before masking?',
    options: ['64', '16', '4 (√16)', '8 (√64)'],
    correctIndex: 2,
    explanation:
      'Each head receives head_size = 64 // 4 = 16 dimensions, so K.shape[-1] ** 0.5 equals √16 = 4.0. Scaling prevents large dot products from pushing softmax into tiny-gradient saturation.',
    relatedNodeId: 'block_0_mha_scale',
  },
  {
    id: 'chk-mask',
    question:
      'Why does SelfAttentionHead fill upper-triangular scores with float("-inf") BEFORE torch.softmax instead of multiplying by 0 AFTER softmax?',
    options: [
      'Multiplying by 0 afterwards would leak future values and prevent remaining causal weights from summing to 1.0.',
      'PyTorch softmax fails unless at least one element per row is −inf.',
      'Setting −inf reduces the number of trainable parameters in tril.',
      'It turns attention weights into negative probabilities.',
    ],
    correctIndex: 0,
    explanation:
      'Because exp(−inf) = 0, setting future logits to −inf prior to softmax guarantees zero weight on j > i while normalizing all valid causal positions (j ≤ i) to sum strictly to 1.0.',
    relatedNodeId: 'block_0_mha_mask',
  },
  {
    id: 'chk-residual',
    question:
      'Why do all 4 Transformer blocks keep input and output tensor shapes identical at (B, T, 64)?',
    options: [
      'So token_embedding_table can skip directly to language_head.',
      'So residual additions (x + sublayer(norm(x))) can sum element-wise and blocks stack cleanly.',
      'Because PyTorch nn.LayerNorm only accepts 64 channels.',
      'So the model always outputs 64 characters at once.',
    ],
    correctIndex: 1,
    explanation:
      'Residual connections add the sublayer output directly back onto x (x + attention(LN1(x))). Maintaining uniform shape (B, T, 64) lets every block add updates into the same residual stream.',
    relatedNodeId: 'block_0_res1',
  },
];

export const FORWARD_TRACE_SEQUENCE: {
  id: string;
  title: string;
  requiresBlock?: number;
  requiresMha?: number;
}[] = [
  { id: 'input_ids', title: '1. Input Token IDs' },
  { id: 'token_emb', title: '2. Token Embeddings' },
  { id: 'pos_emb', title: '3. Positional Embeddings' },
  { id: 'emb_add', title: '4. Embedding Addition' },
  { id: 'block_0_ln1', title: '5a. Block 1 · LayerNorm 1', requiresBlock: 0 },
  { id: 'block_0_mha_q', title: '5b. Block 1 · Q / K / V Proj', requiresBlock: 0, requiresMha: 0 },
  { id: 'block_0_mha_scores', title: '5c. Block 1 · Q @ Kᵀ Scores', requiresBlock: 0, requiresMha: 0 },
  { id: 'block_0_mha_scale', title: '5d. Block 1 · Scale (÷ √16)', requiresBlock: 0, requiresMha: 0 },
  { id: 'block_0_mha_mask', title: '5e. Block 1 · Causal Mask', requiresBlock: 0, requiresMha: 0 },
  { id: 'block_0_mha_softmax', title: '5f. Block 1 · Softmax', requiresBlock: 0, requiresMha: 0 },
  { id: 'block_0_mha_agg', title: '5g. Block 1 · Weighted V Sum', requiresBlock: 0, requiresMha: 0 },
  { id: 'block_0_mha_concat', title: '5h. Block 1 · Head Concat', requiresBlock: 0, requiresMha: 0 },
  { id: 'block_0_mha_proj', title: '5i. Block 1 · Output Projection', requiresBlock: 0, requiresMha: 0 },
  { id: 'block_0_res1', title: '5j. Block 1 · Residual Add 1', requiresBlock: 0 },
  { id: 'block_0_ln2', title: '5k. Block 1 · LayerNorm 2', requiresBlock: 0 },
  { id: 'block_0_ffn', title: '5l. Block 1 · Feed-Forward', requiresBlock: 0 },
  { id: 'block_0_res2', title: '5m. Block 1 · Residual Add 2', requiresBlock: 0 },
  { id: 'block_1', title: '6. Transformer Block 2' },
  { id: 'block_2', title: '7. Transformer Block 3' },
  { id: 'block_3', title: '8. Transformer Block 4' },
  { id: 'final_norm', title: '9. Final LayerNorm' },
  { id: 'lm_head', title: '10. Language Head' },
  { id: 'output_logits', title: '11. Output Logits' },
];
