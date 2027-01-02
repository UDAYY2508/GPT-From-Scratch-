import { MarkerType, type Edge } from '@xyflow/react';
import {
  ARCH_NODE_CATALOG,
  getBlockSpec,
  getBlockSublayerSpec,
  getMhaStepSpec,
} from '../../data/modelSpec';
import type { ArchFlowNodeType, ArchGroupNodeType } from './ArchFlowNode';

export type DiagramNode = ArchFlowNodeType | ArchGroupNodeType;

interface BuildGraphOptions {
  expandedBlocks: Set<number>;
  expandedMhaBlocks: Set<number>;
  selectedId: string;
  onToggleBlock: (blockIndex: number) => void;
  onToggleMha: (blockIndex: number) => void;
}

const CENTER_X = 330;
const MAIN_WIDTH = 270;
const MHA_STEP_WIDTH = 230;
const QKV_WIDTH = 178;

function makeEdge(
  id: string,
  source: string,
  target: string,
  options?: {
    residual?: boolean;
    label?: string;
    sourceHandle?: string;
    targetHandle?: string;
  }
): Edge {
  const isResidual = options?.residual ?? false;
  return {
    id,
    source,
    target,
    sourceHandle: options?.sourceHandle,
    targetHandle: options?.targetHandle,
    label: options?.label,
    type: isResidual ? 'smoothstep' : 'smoothstep',
    style: {
      stroke: isResidual ? '#5b4fe0' : '#a8a29e',
      strokeWidth: isResidual ? 1.5 : 1.4,
      strokeDasharray: isResidual ? '5 4' : undefined,
    },
    labelStyle: {
      fontSize: 10,
      fill: '#5b4fe0',
      fontFamily: 'var(--font-mono)',
    },
    markerEnd: {
      type: MarkerType.ArrowClosed,
      width: 14,
      height: 14,
      color: isResidual ? '#5b4fe0' : '#a8a29e',
    },
  };
}

export function buildArchitectureGraph({
  expandedBlocks,
  expandedMhaBlocks,
  selectedId,
  onToggleBlock,
  onToggleMha,
}: BuildGraphOptions): { nodes: DiagramNode[]; edges: Edge[] } {
  const nodes: DiagramNode[] = [];
  const edges: Edge[] = [];

  let y = 24;

  // 1. Input Token IDs
  nodes.push({
    id: 'input_ids',
    type: 'archNode',
    position: { x: CENTER_X - MAIN_WIDTH / 2, y },
    data: {
      spec: ARCH_NODE_CATALOG.input_ids,
      selected: selectedId === 'input_ids',
      width: MAIN_WIDTH,
    },
  });
  y += 108;

  // 2 & 3. Token Embeddings & Positional Embeddings (parallel)
  nodes.push({
    id: 'token_emb',
    type: 'archNode',
    position: { x: CENTER_X - 275, y },
    data: {
      spec: ARCH_NODE_CATALOG.token_emb,
      selected: selectedId === 'token_emb',
      width: 245,
    },
  });
  nodes.push({
    id: 'pos_emb',
    type: 'archNode',
    position: { x: CENTER_X + 30, y },
    data: {
      spec: ARCH_NODE_CATALOG.pos_emb,
      selected: selectedId === 'pos_emb',
      width: 245,
    },
  });
  edges.push(makeEdge('e-in-tok', 'input_ids', 'token_emb'));
  edges.push(makeEdge('e-in-pos', 'input_ids', 'pos_emb'));
  y += 116;

  // 4. Embedding Addition
  nodes.push({
    id: 'emb_add',
    type: 'archNode',
    position: { x: CENTER_X - MAIN_WIDTH / 2, y },
    data: {
      spec: ARCH_NODE_CATALOG.emb_add,
      selected: selectedId === 'emb_add',
      width: MAIN_WIDTH,
      showResidualSourceHandle: expandedBlocks.has(0),
    },
  });
  edges.push(makeEdge('e-tok-add', 'token_emb', 'emb_add'));
  edges.push(makeEdge('e-pos-add', 'pos_emb', 'emb_add'));
  y += 114;

  let prevOutputNodeId = 'emb_add';

  // 5–8. Transformer Blocks 1..4
  for (let b = 0; b < 4; b += 1) {
    const isExpanded = expandedBlocks.has(b);

    if (!isExpanded) {
      const blockId = `block_${b}`;
      nodes.push({
        id: blockId,
        type: 'archNode',
        position: { x: CENTER_X - MAIN_WIDTH / 2, y },
        data: {
          spec: getBlockSpec(b),
          selected: selectedId === blockId,
          width: MAIN_WIDTH,
          showResidualSourceHandle: expandedBlocks.has(b + 1),
          expandAction: {
            expanded: false,
            label: 'Expand',
            onToggle: () => onToggleBlock(b),
          },
        },
      });
      edges.push(makeEdge(`e-${prevOutputNodeId}-${blockId}`, prevOutputNodeId, blockId));
      prevOutputNodeId = blockId;
      y += 112;
      continue;
    }

    const blockStartY = y;
    const isMhaExpanded = expandedMhaBlocks.has(b);
    const groupWidth = isMhaExpanded ? 650 : 410;
    const groupX = CENTER_X - groupWidth / 2;

    // Reserve top space for group label
    let innerY = blockStartY + 42;

    const ln1Id = `block_${b}_ln1`;
    const mhaId = `block_${b}_mha`;
    const res1Id = `block_${b}_res1`;
    const ln2Id = `block_${b}_ln2`;
    const ffnId = `block_${b}_ffn`;
    const res2Id = `block_${b}_res2`;

    // LN1
    nodes.push({
      id: ln1Id,
      type: 'archNode',
      position: { x: CENTER_X - MAIN_WIDTH / 2, y: innerY },
      data: {
        spec: getBlockSublayerSpec(b, 'ln1'),
        selected: selectedId === ln1Id,
        width: MAIN_WIDTH,
      },
    });
    edges.push(makeEdge(`e-${prevOutputNodeId}-${ln1Id}`, prevOutputNodeId, ln1Id));
    innerY += 102;

    // Multi-Head Self-Attention
    nodes.push({
      id: mhaId,
      type: 'archNode',
      position: { x: CENTER_X - MAIN_WIDTH / 2, y: innerY },
      data: {
        spec: getBlockSublayerSpec(b, 'mha'),
        selected: selectedId === mhaId,
        width: MAIN_WIDTH,
        expandAction: {
          expanded: isMhaExpanded,
          label: isMhaExpanded ? 'Hide MHA' : 'Inspect MHA (10)',
          onToggle: () => onToggleMha(b),
        },
      },
    });
    edges.push(makeEdge(`e-${ln1Id}-${mhaId}`, ln1Id, mhaId));
    innerY += 106;

    let mhaExitNodeId = mhaId;

    if (isMhaExpanded) {
      const mhaGroupTop = innerY - 6;
      const mhaGroupWidth = 602;
      const mhaGroupX = CENTER_X - mhaGroupWidth / 2;
      let mhaY = innerY + 34;

      const qId = `block_${b}_mha_q`;
      const kId = `block_${b}_mha_k`;
      const vId = `block_${b}_mha_v`;
      const scoresId = `block_${b}_mha_scores`;
      const scaleId = `block_${b}_mha_scale`;
      const maskId = `block_${b}_mha_mask`;
      const softmaxId = `block_${b}_mha_softmax`;
      const aggId = `block_${b}_mha_agg`;
      const concatId = `block_${b}_mha_concat`;
      const projId = `block_${b}_mha_proj`;

      // Parallel Q, K, V projections
      nodes.push({
        id: qId,
        type: 'archNode',
        position: { x: CENTER_X - 282, y: mhaY },
        data: {
          spec: getMhaStepSpec(b, 'q'),
          selected: selectedId === qId,
          width: QKV_WIDTH,
        },
      });
      nodes.push({
        id: kId,
        type: 'archNode',
        position: { x: CENTER_X - QKV_WIDTH / 2, y: mhaY },
        data: {
          spec: getMhaStepSpec(b, 'k'),
          selected: selectedId === kId,
          width: QKV_WIDTH,
        },
      });
      nodes.push({
        id: vId,
        type: 'archNode',
        position: { x: CENTER_X + 104, y: mhaY },
        data: {
          spec: getMhaStepSpec(b, 'v'),
          selected: selectedId === vId,
          width: QKV_WIDTH,
        },
      });
      edges.push(makeEdge(`e-${mhaId}-${qId}`, mhaId, qId));
      edges.push(makeEdge(`e-${mhaId}-${kId}`, mhaId, kId));
      edges.push(makeEdge(`e-${mhaId}-${vId}`, mhaId, vId));
      mhaY += 104;

      const attnColCenter = CENTER_X - 75;

      // Attention score calculation
      nodes.push({
        id: scoresId,
        type: 'archNode',
        position: { x: attnColCenter - MHA_STEP_WIDTH / 2, y: mhaY },
        data: {
          spec: getMhaStepSpec(b, 'scores'),
          selected: selectedId === scoresId,
          width: MHA_STEP_WIDTH,
        },
      });
      edges.push(makeEdge(`e-${qId}-${scoresId}`, qId, scoresId));
      edges.push(makeEdge(`e-${kId}-${scoresId}`, kId, scoresId));
      mhaY += 98;

      // Scaling
      nodes.push({
        id: scaleId,
        type: 'archNode',
        position: { x: attnColCenter - MHA_STEP_WIDTH / 2, y: mhaY },
        data: {
          spec: getMhaStepSpec(b, 'scale'),
          selected: selectedId === scaleId,
          width: MHA_STEP_WIDTH,
        },
      });
      edges.push(makeEdge(`e-${scoresId}-${scaleId}`, scoresId, scaleId));
      mhaY += 98;

      // Causal mask
      nodes.push({
        id: maskId,
        type: 'archNode',
        position: { x: attnColCenter - MHA_STEP_WIDTH / 2, y: mhaY },
        data: {
          spec: getMhaStepSpec(b, 'mask'),
          selected: selectedId === maskId,
          width: MHA_STEP_WIDTH,
        },
      });
      edges.push(makeEdge(`e-${scaleId}-${maskId}`, scaleId, maskId));
      mhaY += 98;

      // Softmax
      nodes.push({
        id: softmaxId,
        type: 'archNode',
        position: { x: attnColCenter - MHA_STEP_WIDTH / 2, y: mhaY },
        data: {
          spec: getMhaStepSpec(b, 'softmax'),
          selected: selectedId === softmaxId,
          width: MHA_STEP_WIDTH,
        },
      });
      edges.push(makeEdge(`e-${maskId}-${softmaxId}`, maskId, softmaxId));
      mhaY += 102;

      // Weighted value aggregation
      nodes.push({
        id: aggId,
        type: 'archNode',
        position: { x: CENTER_X - MHA_STEP_WIDTH / 2, y: mhaY },
        data: {
          spec: getMhaStepSpec(b, 'agg'),
          selected: selectedId === aggId,
          width: MHA_STEP_WIDTH,
        },
      });
      edges.push(makeEdge(`e-${softmaxId}-${aggId}`, softmaxId, aggId));
      edges.push(makeEdge(`e-${vId}-${aggId}`, vId, aggId));
      mhaY += 98;

      // Head concatenation
      nodes.push({
        id: concatId,
        type: 'archNode',
        position: { x: CENTER_X - MHA_STEP_WIDTH / 2, y: mhaY },
        data: {
          spec: getMhaStepSpec(b, 'concat'),
          selected: selectedId === concatId,
          width: MHA_STEP_WIDTH,
        },
      });
      edges.push(makeEdge(`e-${aggId}-${concatId}`, aggId, concatId));
      mhaY += 98;

      // Output projection
      nodes.push({
        id: projId,
        type: 'archNode',
        position: { x: CENTER_X - MHA_STEP_WIDTH / 2, y: mhaY },
        data: {
          spec: getMhaStepSpec(b, 'proj'),
          selected: selectedId === projId,
          width: MHA_STEP_WIDTH,
        },
      });
      edges.push(makeEdge(`e-${concatId}-${projId}`, concatId, projId));
      mhaY += 94;

      const mhaGroupHeight = mhaY - mhaGroupTop;
      nodes.unshift({
        id: `group_mha_${b}`,
        type: 'archGroup',
        position: { x: mhaGroupX, y: mhaGroupTop },
        selectable: false,
        draggable: false,
        zIndex: -1,
        data: {
          label: `Multi-Head Attention Internals · 4 Heads (head_size = 16)`,
          variant: 'mha',
          width: mhaGroupWidth,
          height: mhaGroupHeight,
        },
      });

      mhaExitNodeId = projId;
      innerY = mhaY + 18;
    }

    // Residual Add 1
    nodes.push({
      id: res1Id,
      type: 'archNode',
      position: { x: CENTER_X - MAIN_WIDTH / 2, y: innerY },
      data: {
        spec: getBlockSublayerSpec(b, 'res1'),
        selected: selectedId === res1Id,
        width: MAIN_WIDTH,
        showResidualTargetHandle: true,
        showResidualSourceHandle: true,
      },
    });
    edges.push(makeEdge(`e-${mhaExitNodeId}-${res1Id}`, mhaExitNodeId, res1Id));
    edges.push(
      makeEdge(`e-res1-skip-${b}`, prevOutputNodeId, res1Id, {
        residual: true,
        label: 'skip',
        sourceHandle: 'residual-out',
        targetHandle: 'residual-in',
      })
    );
    innerY += 104;

    // LN2
    nodes.push({
      id: ln2Id,
      type: 'archNode',
      position: { x: CENTER_X - MAIN_WIDTH / 2, y: innerY },
      data: {
        spec: getBlockSublayerSpec(b, 'ln2'),
        selected: selectedId === ln2Id,
        width: MAIN_WIDTH,
      },
    });
    edges.push(makeEdge(`e-${res1Id}-${ln2Id}`, res1Id, ln2Id));
    innerY += 102;

    // FFN
    nodes.push({
      id: ffnId,
      type: 'archNode',
      position: { x: CENTER_X - MAIN_WIDTH / 2, y: innerY },
      data: {
        spec: getBlockSublayerSpec(b, 'ffn'),
        selected: selectedId === ffnId,
        width: MAIN_WIDTH,
      },
    });
    edges.push(makeEdge(`e-${ln2Id}-${ffnId}`, ln2Id, ffnId));
    innerY += 102;

    // Residual Add 2
    nodes.push({
      id: res2Id,
      type: 'archNode',
      position: { x: CENTER_X - MAIN_WIDTH / 2, y: innerY },
      data: {
        spec: getBlockSublayerSpec(b, 'res2'),
        selected: selectedId === res2Id,
        width: MAIN_WIDTH,
        showResidualTargetHandle: true,
        showResidualSourceHandle: expandedBlocks.has(b + 1),
      },
    });
    edges.push(makeEdge(`e-${ffnId}-${res2Id}`, ffnId, res2Id));
    edges.push(
      makeEdge(`e-res2-skip-${b}`, res1Id, res2Id, {
        residual: true,
        label: 'skip',
        sourceHandle: 'residual-out',
        targetHandle: 'residual-in',
      })
    );
    innerY += 98;

    const groupHeight = innerY - blockStartY;
    nodes.unshift({
      id: `group_block_${b}`,
      type: 'archGroup',
      position: { x: groupX, y: blockStartY },
      selectable: false,
      draggable: false,
      zIndex: -2,
      data: {
        label: `${5 + b}. Transformer Block ${b + 1} · blocks[${b}]`,
        variant: 'block',
        width: groupWidth,
        height: groupHeight,
        onCollapse: () => onToggleBlock(b),
        collapseLabel: 'Collapse',
      },
    });

    prevOutputNodeId = res2Id;
    y = innerY + 26;
  }

  // 9. Final LayerNorm
  nodes.push({
    id: 'final_norm',
    type: 'archNode',
    position: { x: CENTER_X - MAIN_WIDTH / 2, y },
    data: {
      spec: ARCH_NODE_CATALOG.final_norm,
      selected: selectedId === 'final_norm',
      width: MAIN_WIDTH,
    },
  });
  edges.push(makeEdge(`e-${prevOutputNodeId}-final`, prevOutputNodeId, 'final_norm'));
  y += 110;

  // 10. Language Head
  nodes.push({
    id: 'lm_head',
    type: 'archNode',
    position: { x: CENTER_X - MAIN_WIDTH / 2, y },
    data: {
      spec: ARCH_NODE_CATALOG.lm_head,
      selected: selectedId === 'lm_head',
      width: MAIN_WIDTH,
    },
  });
  edges.push(makeEdge('e-final-lm', 'final_norm', 'lm_head'));
  y += 110;

  // 11. Output Logits
  nodes.push({
    id: 'output_logits',
    type: 'archNode',
    position: { x: CENTER_X - MAIN_WIDTH / 2, y },
    data: {
      spec: ARCH_NODE_CATALOG.output_logits,
      selected: selectedId === 'output_logits',
      width: MAIN_WIDTH,
    },
  });
  edges.push(makeEdge('e-lm-out', 'lm_head', 'output_logits'));

  return { nodes, edges };
}
