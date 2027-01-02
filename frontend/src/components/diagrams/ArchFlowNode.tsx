import { Handle, Position, type Node, type NodeProps } from '@xyflow/react';
import { ChevronDown, ChevronRight } from 'lucide-react';
import type { ArchNodeSpec } from '../../types/lab';

export interface ArchFlowNodeData extends Record<string, unknown> {
  spec: ArchNodeSpec;
  selected: boolean;
  width?: number;
  expandAction?: {
    expanded: boolean;
    label: string;
    onToggle: () => void;
  };
  showResidualTargetHandle?: boolean;
  showResidualSourceHandle?: boolean;
}

export type ArchFlowNodeType = Node<ArchFlowNodeData, 'archNode'>;

export function ArchFlowNode({ data }: NodeProps<ArchFlowNodeType>) {
  const {
    spec,
    selected,
    width = 240,
    expandAction,
    showResidualTargetHandle,
    showResidualSourceHandle,
  } = data;

  const kindClass =
    spec.kind === 'block'
      ? 'kind-block'
      : spec.kind === 'mha' || spec.kind === 'mha-step'
      ? 'kind-mha'
      : spec.kind === 'residual'
      ? 'kind-residual'
      : '';

  return (
    <div
      className={`arch-node-card ${kindClass} ${selected ? 'selected' : ''}`}
      style={{ width }}
    >
      <Handle
        type="target"
        position={Position.Top}
        style={{
          background: '#a8a29e',
          width: 6,
          height: 6,
          border: '1px solid #ffffff',
        }}
      />

      {showResidualTargetHandle && (
        <Handle
          id="residual-in"
          type="target"
          position={Position.Left}
          style={{
            background: '#5b4fe0',
            width: 6,
            height: 6,
            border: '1px solid #ffffff',
          }}
        />
      )}

      {showResidualSourceHandle && (
        <Handle
          id="residual-out"
          type="source"
          position={Position.Left}
          style={{
            background: '#5b4fe0',
            width: 6,
            height: 6,
            border: '1px solid #ffffff',
          }}
        />
      )}

      <div className="arch-node-header">
        <div className="arch-node-title">{spec.label}</div>
        {expandAction && (
          <button
            type="button"
            className="arch-expand-btn nodrag"
            onClick={(e) => {
              e.stopPropagation();
              expandAction.onToggle();
            }}
          >
            {expandAction.expanded ? (
              <ChevronDown size={11} />
            ) : (
              <ChevronRight size={11} />
            )}
            <span>{expandAction.label}</span>
          </button>
        )}
      </div>

      <div className="arch-node-sub">{spec.subtitle}</div>

      <div className="arch-node-footer">
        <span className="arch-shape-pill">{spec.outputShape}</span>
        {spec.paramCount !== null && spec.paramCount > 0 && (
          <span
            className="mono"
            style={{ fontSize: 10, color: 'var(--text-muted)' }}
          >
            {spec.paramCount.toLocaleString()}p
          </span>
        )}
      </div>

      <Handle
        type="source"
        position={Position.Bottom}
        style={{
          background: '#a8a29e',
          width: 6,
          height: 6,
          border: '1px solid #ffffff',
        }}
      />
    </div>
  );
}

export interface ArchGroupNodeData extends Record<string, unknown> {
  label: string;
  variant: 'block' | 'mha';
  width: number;
  height: number;
  onCollapse?: () => void;
  collapseLabel?: string;
}

export type ArchGroupNodeType = Node<ArchGroupNodeData, 'archGroup'>;

export function ArchGroupNode({ data }: NodeProps<ArchGroupNodeType>) {
  return (
    <div
      className={`arch-group-node ${data.variant === 'mha' ? 'mha-group' : ''}`}
      style={{ width: data.width, height: data.height }}
    >
      <div
        className="arch-group-label"
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
        }}
      >
        <span>{data.label}</span>
        {data.onCollapse && (
          <button
            type="button"
            className="arch-expand-btn nodrag"
            style={{ pointerEvents: 'auto' }}
            onClick={(e) => {
              e.stopPropagation();
              data.onCollapse?.();
            }}
          >
            <ChevronDown size={11} />
            <span>{data.collapseLabel ?? 'Collapse'}</span>
          </button>
        )}
      </div>
    </div>
  );
}
