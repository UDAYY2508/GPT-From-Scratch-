import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Background,
  BackgroundVariant,
  Controls,
  ReactFlow,
  useReactFlow,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import {
  ChevronLeft,
  ChevronRight,
  Maximize2,
  Minimize2,
  RotateCcw,
} from 'lucide-react';
import {
  ArchFlowNode,
  ArchGroupNode,
} from '../../components/diagrams/ArchFlowNode';
import { buildArchitectureGraph } from '../../components/diagrams/buildArchitectureGraph';
import { CodeToDiagramViewer } from '../../components/education/CodeToDiagramViewer';
import { KnowledgeCheck } from '../../components/education/KnowledgeCheck';
import { MetricCard } from '../../components/ui/MetricCard';
import { Panel } from '../../components/ui/Panel';
import {
  ARCHITECTURE_KNOWLEDGE_CHECKS,
  CODE_MODULES,
  FORWARD_TRACE_SEQUENCE,
} from '../../data/curriculumSpec';
import {
  ARCH_NODE_CATALOG,
  FFN_HIDDEN_DIM,
  HEAD_SIZE,
  MODEL_CONFIG,
  PARAMETER_BREAKDOWN,
  TOTAL_STATE_DICT_VALUES,
  TOTAL_TRAINABLE_PARAMS,
  TRIL_BUFFER_ELEMENTS,
  resolveArchNodeSpec,
} from '../../data/modelSpec';
import { ComponentInspector } from './ComponentInspector';

const NODE_TYPES = {
  archNode: ArchFlowNode,
  archGroup: ArchGroupNode,
};

function ViewportSync({ fitTrigger }: { fitTrigger: number }) {
  const { fitView } = useReactFlow();
  useEffect(() => {
    const id = window.setTimeout(() => {
      void fitView({ padding: 0.14, duration: 180 });
    }, 30);
    return () => window.clearTimeout(id);
  }, [fitView, fitTrigger]);
  return null;
}

export function ArchitectureExplorer() {
  const [selectedId, setSelectedId] = useState<string>('block_0_mha_scores');
  const [expandedBlocks, setExpandedBlocks] = useState<Set<number>>(
    () => new Set([0])
  );
  const [expandedMhaBlocks, setExpandedMhaBlocks] = useState<Set<number>>(
    () => new Set([0])
  );
  const [batchSize, setBatchSize] = useState<number>(2);
  const [seqLen, setSeqLen] = useState<number>(16);
  const [fitTrigger, setFitTrigger] = useState(0);

  const diagramSectionRef = useRef<HTMLDivElement | null>(null);

  const focusDiagramNode = useCallback((nodeId: string, scrollToGraph = false) => {
    const blockSubMatch = /^block_([0-3])_/.exec(nodeId);
    if (blockSubMatch) {
      const b = Number(blockSubMatch[1]);
      setExpandedBlocks((prev) => new Set(prev).add(b));
    }
    const mhaSubMatch = /^block_([0-3])_mha_/.exec(nodeId);
    if (mhaSubMatch) {
      const b = Number(mhaSubMatch[1]);
      setExpandedBlocks((prev) => new Set(prev).add(b));
      setExpandedMhaBlocks((prev) => new Set(prev).add(b));
    }
    setSelectedId(nodeId);
    if (scrollToGraph) {
      diagramSectionRef.current?.scrollIntoView({
        behavior: 'smooth',
        block: 'start',
      });
    }
  }, []);

  const toggleBlock = useCallback(
    (blockIndex: number) => {
      const willCollapse = expandedBlocks.has(blockIndex);
      setExpandedBlocks((prev) => {
        const next = new Set(prev);
        if (next.has(blockIndex)) {
          next.delete(blockIndex);
        } else {
          next.add(blockIndex);
        }
        return next;
      });
      if (willCollapse && selectedId.startsWith(`block_${blockIndex}_`)) {
        setSelectedId(`block_${blockIndex}`);
      }
    },
    [expandedBlocks, selectedId]
  );

  const toggleMha = useCallback(
    (blockIndex: number) => {
      const willHide = expandedMhaBlocks.has(blockIndex);
      setExpandedMhaBlocks((prev) => {
        const next = new Set(prev);
        if (next.has(blockIndex)) {
          next.delete(blockIndex);
        } else {
          next.add(blockIndex);
        }
        return next;
      });
      if (willHide && selectedId.startsWith(`block_${blockIndex}_mha_`)) {
        setSelectedId(`block_${blockIndex}_mha`);
      }
    },
    [expandedMhaBlocks, selectedId]
  );

  const traceIndex = FORWARD_TRACE_SEQUENCE.findIndex(
    (step) => step.id === selectedId
  );

  const stepForward = (delta: number) => {
    const current = traceIndex === -1 ? 0 : traceIndex;
    const nextIdx = Math.max(
      0,
      Math.min(FORWARD_TRACE_SEQUENCE.length - 1, current + delta)
    );
    const target = FORWARD_TRACE_SEQUENCE[nextIdx];
    if (target.requiresBlock !== undefined) {
      setExpandedBlocks((prev) => new Set(prev).add(target.requiresBlock!));
    }
    if (target.requiresMha !== undefined) {
      setExpandedMhaBlocks((prev) => new Set(prev).add(target.requiresMha!));
    }
    setSelectedId(target.id);
  };

  const { nodes, edges } = useMemo(
    () =>
      buildArchitectureGraph({
        expandedBlocks,
        expandedMhaBlocks,
        selectedId,
        onToggleBlock: toggleBlock,
        onToggleMha: toggleMha,
      }),
    [expandedBlocks, expandedMhaBlocks, selectedId, toggleBlock, toggleMha]
  );

  const selectedSpec =
    resolveArchNodeSpec(selectedId) ?? ARCH_NODE_CATALOG.input_ids;

  const inspectorAction = useMemo(() => {
    const blockMatch = /^block_([0-3])$/.exec(selectedId);
    if (blockMatch) {
      const idx = Number(blockMatch[1]);
      return {
        label: expandedBlocks.has(idx)
          ? `Collapse Block ${idx + 1}`
          : `Expand Block ${idx + 1}`,
        onClick: () => toggleBlock(idx),
      };
    }

    const mhaMatch = /^block_([0-3])_mha$/.exec(selectedId);
    if (mhaMatch) {
      const idx = Number(mhaMatch[1]);
      return {
        label: expandedMhaBlocks.has(idx)
          ? 'Hide 10 MHA Steps'
          : 'Inspect 10 MHA Steps',
        onClick: () => toggleMha(idx),
      };
    }
    return undefined;
  }, [selectedId, expandedBlocks, expandedMhaBlocks, toggleBlock, toggleMha]);

  return (
    <div className="stack-lg">
      <header className="page-header">
        <div>
          <div className="page-eyebrow">
            Interactive Chapter · Complete Forward Pass
          </div>
          <h1 className="page-title">
            Architecture Explorer: How MiniGPT Computes Logits
          </h1>
          <p className="page-desc">
            Follow information step-by-step from raw character IDs through
            learned embeddings, four pre-norm Transformer blocks, scaled causal
            self-attention, and final vocabulary projection. Every formula,
            tensor shape, and line reference comes directly from{' '}
            <code className="mono">app/model.py</code>.
          </p>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button
            type="button"
            className="btn"
            onClick={() => {
              setExpandedBlocks(new Set([0, 1, 2, 3]));
              setFitTrigger((n) => n + 1);
            }}
          >
            <Maximize2 size={13} />
            Expand All Blocks
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => {
              setExpandedBlocks(new Set());
              setExpandedMhaBlocks(new Set());
              setFitTrigger((n) => n + 1);
            }}
          >
            <Minimize2 size={13} />
            Collapse All
          </button>
          <button
            type="button"
            className="btn"
            onClick={() => setFitTrigger((n) => n + 1)}
          >
            <RotateCcw size={13} />
            Fit View
          </button>
        </div>
      </header>

      {/* Textbook Opening: Definition & Intuition */}
      <div className="split-2">
        <div className="definition-callout">
          <div className="definition-label">Core Architecture Definition</div>
          <p className="prose-body" style={{ color: 'var(--text-primary)' }}>
            MiniGPT (<code className="mono">GPTLanguageModel</code>) is a
            decoder-only autoregressive Transformer with{' '}
            <code className="mono">embedding_dim=64</code>,{' '}
            <code className="mono">num_heads=4</code>,{' '}
            <code className="mono">num_layers=4</code>,{' '}
            <code className="mono">block_size=64</code>, and{' '}
            <code className="mono">vocab_size=98</code>. It maps a sequence of
            character indices <code className="mono">(B, T)</code> to next-character
            logits <code className="mono">(B, T, 98)</code>.
          </p>
        </div>

        <div className="definition-callout" style={{ borderLeftColor: 'var(--accent-blue)' }}>
          <div className="definition-label" style={{ color: 'var(--accent-blue)' }}>
            Scope & Learning Expectation
          </div>
          <p className="prose-body">
            Trained on character sequences from 14 public-domain books, this
            216,802-parameter model captures character-level statistical
            regularities (spelling patterns, punctuation, phrasing cadence)
            rather than semantic comprehension.
          </p>
        </div>
      </div>

      {/* Summary Specs */}
      <div className="metric-grid">
        <MetricCard
          label="Trainable Parameters"
          value={TOTAL_TRAINABLE_PARAMS.toLocaleString()}
          sub={`${TOTAL_STATE_DICT_VALUES.toLocaleString()} state_dict values`}
        />
        <MetricCard
          label="Model Geometry"
          value={`${MODEL_CONFIG.embedding_dim}d · ${MODEL_CONFIG.num_heads}H · ${MODEL_CONFIG.num_layers}L`}
          sub={`head_size = ${HEAD_SIZE} · FFN = ${FFN_HIDDEN_DIM}`}
        />
        <MetricCard
          label="Context & Vocabulary"
          value={`T ≤ ${MODEL_CONFIG.block_size} · V = ${MODEL_CONFIG.vocab_size}`}
          sub={`${TRIL_BUFFER_ELEMENTS.toLocaleString()} causal tril buffers`}
        />
        <MetricCard
          label="Active Trace Dimensions"
          value={`(${batchSize}, ${seqLen}) → (${batchSize}, ${seqLen}, 98)`}
          sub="Adjust B and T below"
        />
      </div>

      {/* Step-by-Step Execution & Tensor Experiment Bar */}
      <div ref={diagramSectionRef} className="trace-bar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <span className="mono" style={{ fontSize: 11, fontWeight: 600, color: 'var(--accent-primary)' }}>
            FORWARD TRACE
          </span>
          <button
            type="button"
            className="btn"
            disabled={traceIndex === 0}
            onClick={() => stepForward(-1)}
          >
            <ChevronLeft size={13} />
            Prev
          </button>
          <select
            className="select-input"
            aria-label="Select forward pass step"
            value={traceIndex === -1 ? '' : selectedId}
            onChange={(e) => {
              if (e.target.value) focusDiagramNode(e.target.value);
            }}
          >
            {traceIndex === -1 && (
              <option value="">Custom selection ({selectedSpec.label})</option>
            )}
            {FORWARD_TRACE_SEQUENCE.map((step) => (
              <option key={step.id} value={step.id}>
                {step.title}
              </option>
            ))}
          </select>
          <button
            type="button"
            className="btn"
            disabled={traceIndex === FORWARD_TRACE_SEQUENCE.length - 1}
            onClick={() => stepForward(1)}
          >
            Next
            <ChevronRight size={13} />
          </button>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 16, flexWrap: 'wrap' }}>
          <label className="control-inline">
            <span>Batch B={batchSize}</span>
            <input
              type="range"
              min={1}
              max={16}
              value={batchSize}
              onChange={(e) => setBatchSize(Number(e.target.value))}
              style={{ width: 90, accentColor: 'var(--accent-primary)' }}
            />
          </label>
          <label className="control-inline">
            <span>Seq T={seqLen}</span>
            <input
              type="range"
              min={1}
              max={MODEL_CONFIG.block_size}
              value={seqLen}
              onChange={(e) => setSeqLen(Number(e.target.value))}
              style={{ width: 110, accentColor: 'var(--accent-primary)' }}
            />
          </label>
        </div>
      </div>

      {/* Main Two-Panel Interactive Architecture Diagram + Educational Inspector */}
      <div className="split-arch">
        <Panel
          title="Interactive Computational Graph"
          subtitle="Click any node · expand Blocks 1–4 & Multi-Head Attention · zoom/pan"
          badge="structural"
          tight
        >
          <div className="flow-canvas-wrap">
            <ReactFlow
              nodes={nodes}
              edges={edges}
              nodeTypes={NODE_TYPES}
              onNodeClick={(_event, node) => {
                if (node.type === 'archNode') {
                  setSelectedId(node.id);
                }
              }}
              nodesDraggable={false}
              nodesConnectable={false}
              elementsSelectable
              fitView
              fitViewOptions={{ padding: 0.14 }}
              minZoom={0.32}
              maxZoom={1.5}
              proOptions={{ hideAttribution: true }}
            >
              <Background
                variant={BackgroundVariant.Dots}
                gap={20}
                size={1}
                color="#d4d4d8"
              />
              <Controls showInteractive={false} />
              <ViewportSync fitTrigger={fitTrigger} />
            </ReactFlow>
          </div>
        </Panel>

        <ComponentInspector
          spec={selectedSpec}
          batchSize={batchSize}
          seqLen={seqLen}
          actionButton={inspectorAction}
        />
      </div>

      {/* 6 & 7. Code-to-Diagram Walkthrough */}
      <CodeToDiagramViewer
        modules={CODE_MODULES}
        selectedNodeId={selectedId}
        onSelectNodeFromCode={(nodeId) => focusDiagramNode(nodeId, true)}
      />

      {/* 8. Comprehension Check */}
      <KnowledgeCheck
        questions={ARCHITECTURE_KNOWLEDGE_CHECKS}
        onLocateNode={(nodeId) => focusDiagramNode(nodeId, true)}
      />

      {/* Parameter Audit Table */}
      <Panel
        title="Parameter & Buffer Breakdown"
        subtitle={MODEL_CONFIG.checkpoint_name}
        badge="structural"
        tight
      >
        <div className="lab-table-wrap">
          <table className="lab-table">
            <thead>
              <tr>
                <th>Module Path</th>
                <th>Formula</th>
                <th>Trainable</th>
                <th>Buffers</th>
                <th>Role</th>
              </tr>
            </thead>
            <tbody>
              {PARAMETER_BREAKDOWN.map((row) => (
                <tr key={row.module}>
                  <td className="mono">{row.module}</td>
                  <td className="mono" style={{ color: 'var(--text-secondary)' }}>
                    {row.formula}
                  </td>
                  <td className="mono">{row.trainable.toLocaleString()}</td>
                  <td className="mono" style={{ color: 'var(--text-muted)' }}>
                    {row.buffers.toLocaleString()}
                  </td>
                  <td style={{ color: 'var(--text-secondary)' }}>{row.notes}</td>
                </tr>
              ))}
              <tr className="active-row">
                <td className="mono" style={{ fontWeight: 600 }}>
                  Total
                </td>
                <td className="mono" style={{ color: 'var(--text-muted)' }}>
                  158 state_dict tensors
                </td>
                <td className="mono" style={{ fontWeight: 600 }}>
                  {TOTAL_TRAINABLE_PARAMS.toLocaleString()}
                </td>
                <td className="mono" style={{ fontWeight: 600 }}>
                  {TRIL_BUFFER_ELEMENTS.toLocaleString()}
                </td>
                <td className="mono" style={{ color: 'var(--accent-primary)' }}>
                  {TOTAL_STATE_DICT_VALUES.toLocaleString()} total values
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}
