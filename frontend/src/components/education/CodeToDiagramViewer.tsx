import { useState } from 'react';
import { ArrowUpRight } from 'lucide-react';
import type { CodeModuleGuide } from '../../types/lab';
import { Panel } from '../ui/Panel';

interface CodeToDiagramViewerProps {
  modules: CodeModuleGuide[];
  selectedNodeId: string;
  onSelectNodeFromCode: (nodeId: string) => void;
}

export function CodeToDiagramViewer({
  modules,
  selectedNodeId,
  onSelectNodeFromCode,
}: CodeToDiagramViewerProps) {
  const [activeModuleId, setActiveModuleId] = useState<string>(modules[0].id);

  const activeModule =
    modules.find((m) => m.id === activeModuleId) ?? modules[0];

  return (
    <Panel
      title="Code-to-Diagram Walkthrough"
      subtitle={`${activeModule.filePath} · ${activeModule.lineRange}`}
      badge="structural"
      badgeLabel="Source Code"
    >
      <div className="stack-md">
        <div className="segmented" role="tablist" aria-label="PyTorch class">
          {modules.map((mod) => (
            <button
              key={mod.id}
              type="button"
              className={activeModuleId === mod.id ? 'active' : ''}
              onClick={() => setActiveModuleId(mod.id)}
            >
              {mod.title}
            </button>
          ))}
        </div>

        <p className="prose-body" style={{ fontSize: 13.5 }}>
          <code className="mono" style={{ fontWeight: 600 }}>
            {activeModule.className}
          </code>{' '}
          — {activeModule.summary} Click any highlighted line below to focus its
          corresponding node in the React Flow architecture graph.
        </p>

        <div className="code-walkthrough-list">
          {activeModule.lines.map((item) => {
            const isLinkedNodeActive =
              Boolean(item.targetNodeId) && item.targetNodeId === selectedNodeId;
            return (
              <div
                key={`${activeModule.id}-${item.lineNumber}-${item.code}`}
                className={`code-walk-row ${isLinkedNodeActive ? 'active' : ''}`}
              >
                <div className="code-walk-code">
                  <span className="code-line-num">L{item.lineNumber}</span>
                  <code className="mono">{item.code}</code>
                </div>
                <div className="code-walk-explain">
                  <span>{item.explanation}</span>
                  {item.targetNodeId && (
                    <button
                      type="button"
                      className="code-jump-btn"
                      onClick={() => {
                        if (item.targetNodeId) {
                          onSelectNodeFromCode(item.targetNodeId);
                        }
                      }}
                    >
                      <span>Locate node</span>
                      <ArrowUpRight size={12} />
                    </button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </Panel>
  );
}
