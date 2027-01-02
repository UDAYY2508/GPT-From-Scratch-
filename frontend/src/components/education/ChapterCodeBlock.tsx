import { ArrowUpRight } from 'lucide-react';
import { Panel } from '../ui/Panel';
import type { CodeLineExplanation } from '../../types/lab';

interface ChapterCodeBlockProps {
  title: string;
  filePath: string;
  lineRange: string;
  summary?: string;
  lines: CodeLineExplanation[];
  onJumpToArchitecture?: (nodeId: string) => void;
}

export function ChapterCodeBlock({
  title,
  filePath,
  lineRange,
  summary,
  lines,
  onJumpToArchitecture,
}: ChapterCodeBlockProps) {
  return (
    <Panel
      title={title}
      subtitle={`${filePath} · ${lineRange}`}
      badge="structural"
      badgeLabel="PyTorch Source"
    >
      <div className="stack-md">
        {summary && <p className="prose-body">{summary}</p>}
        <div className="code-walkthrough-list">
          {lines.map((line) => (
            <div
              className="code-walk-row"
              key={`${filePath}-${line.lineNumber}-${line.code}`}
            >
              <div className="code-walk-code">
                <span className="code-line-num">L{line.lineNumber}</span>
                <code className="mono">{line.code}</code>
              </div>
              <div className="code-walk-explain">
                <span>{line.explanation}</span>
                {line.targetNodeId && onJumpToArchitecture && (
                  <button
                    type="button"
                    className="code-jump-btn"
                    onClick={() => onJumpToArchitecture(line.targetNodeId!)}
                  >
                    <span>Diagram</span>
                    <ArrowUpRight size={12} />
                  </button>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>
    </Panel>
  );
}
