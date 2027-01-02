import { useState } from 'react';
import { ChevronDown, ChevronRight } from 'lucide-react';
import type { MathVariable } from '../../types/lab';

interface MathExplainerProps {
  formula: string;
  variables: MathVariable[];
  intuition?: string;
  defaultOpen?: boolean;
}

export function MathExplainer({
  formula,
  variables,
  intuition,
  defaultOpen = true,
}: MathExplainerProps) {
  const [expanded, setExpanded] = useState(defaultOpen);

  return (
    <div className="stack-sm">
      <div className="formula-box">{formula}</div>

      {variables.length > 0 && (
        <div className="edu-accordion">
          <button
            type="button"
            className="edu-accordion-trigger"
            onClick={() => setExpanded((v) => !v)}
          >
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
              {expanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
              <span>Variable & Shape Definitions ({variables.length})</span>
            </span>
            <span className="tech-annotation">
              {expanded ? 'Hide' : 'Expand'}
            </span>
          </button>

          {expanded && (
            <div className="edu-var-list">
              {variables.map((v) => (
                <div className="edu-var-row" key={v.symbol}>
                  <span className="mono edu-var-sym">{v.symbol}</span>
                  <span className="mono edu-var-shape">{v.shape}</span>
                  <span className="edu-var-meaning">{v.meaning}</span>
                </div>
              ))}
              {intuition && (
                <div className="edu-intuition-note">
                  <strong>Why this works:</strong> {intuition}
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
