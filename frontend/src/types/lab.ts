export type SectionId =
  | 'overview'
  | 'chapter-1'
  | 'chapter-2'
  | 'chapter-3'
  | 'chapter-4'
  | 'chapter-5'
  | 'chapter-6'
  | 'chapter-7'
  | 'architecture'
  | 'tensors'
  | 'attention'
  | 'training'
  | 'generation';

export type DataProvenance =
  | 'live'
  | 'recorded'
  | 'structural'
  | 'sample';

export interface ModelConfig {
  vocab_size: number;
  embedding_dim: number;
  block_size: number;
  num_heads: number;
  num_layers: number;
  learning_rate: number;
  iteration: number;
  checkpoint_name: string;
}

export interface ParameterBreakdown {
  module: string;
  formula: string;
  trainable: number;
  buffers: number;
  notes: string;
}

export interface MathVariable {
  symbol: string;
  shape: string;
  meaning: string;
}

export interface CodeLineExplanation {
  lineNumber: number;
  code: string;
  explanation: string;
  targetNodeId?: string;
}

export interface ArchNodeSpec {
  id: string;
  label: string;
  subtitle: string;
  modulePath: string;
  kind: 'io' | 'embedding' | 'block' | 'sublayer' | 'mha' | 'mha-step' | 'residual';
  inputShape: string;
  outputShape: string;
  getDynamicShapes?: (batchSize: number, seqLen: number) => {
    input: string;
    output: string;
  };
  paramCount: number | null;
  bufferCount?: number;
  formula: string;
  variables: MathVariable[];
  summary: string;
  intuition: string;
  transformation: string;
  details: string[];
  codeRef: string;
  codeLines: CodeLineExplanation[];
}

export interface CodeModuleGuide {
  id: string;
  title: string;
  className: string;
  filePath: string;
  lineRange: string;
  summary: string;
  lines: CodeLineExplanation[];
}

export interface KnowledgeQuestion {
  id: string;
  question: string;
  options: string[];
  correctIndex: number;
  explanation: string;
  relatedNodeId?: string;
}

export interface CurriculumChapter {
  number: number;
  sectionId: SectionId;
  title: string;
  subtitle: string;
  topics: string[];
  linkedLab: SectionId;
  linkedLabLabel: string;
}

export interface TensorStage {
  id: string;
  step: number;
  name: string;
  modulePath: string;
  operation: string;
  category: 'embedding' | 'norm' | 'attention' | 'residual' | 'ffn' | 'head';
  getShape: (batchSize: number, seqLen: number) => number[];
  formatShape: (batchSize: number, seqLen: number) => string;
  explanation: string;
  broadcastNote?: string;
  sampleRows: number;
  sampleCols: number;
}

export interface AttentionHeadSample {
  headIndex: number;
  layerIndex: number;
  headSize: number;
  q: number[][];
  k: number[][];
  v: number[][];
  scoresRaw: number[][];
  scoresScaled: number[][];
  scoresMasked: (number | null)[][];
  weightsMasked: number[][];
  weightsUnmasked: number[][];
  output: number[][];
}

export interface LossPoint {
  step: number;
  loss: number;
}

export interface ExperimentRun {
  id: string;
  name: string;
  status: 'active_checkpoint' | 'completed' | 'baseline';
  architecture: string;
  embeddingDim: number | null;
  numHeads: number | null;
  numLayers: number | null;
  blockSize: number;
  vocabSize: number;
  trainableParams: number;
  totalStateDictValues?: number;
  learningRate: number;
  iterations: number | null;
  finalTrainLoss: number;
  finalValLoss: number;
  lossCurve: LossPoint[];
  sourceNote: string;
  checkpointFile?: string;
}

export interface ApiHealthStatus {
  state: 'checking' | 'online' | 'offline';
  message: string;
  baseUrl: string;
  lastChecked: string | null;
  latencyMs: number | null;
}

export interface GenerateRequest {
  prompt: string;
  max_new_tokens: number;
}

export interface GenerateResponse {
  generated_text: string;
}

export interface CorpusStats {
  records: number;
  uniqueBooks: number;
  totalCharacters: number;
  trainCharacters: number;
  valCharacters: number;
  vocabSize: number;
}
