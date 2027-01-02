import { useState } from 'react';
import { ArrowUpRight, CheckCircle2, HelpCircle } from 'lucide-react';
import type { KnowledgeQuestion } from '../../types/lab';
import { Panel } from '../ui/Panel';

interface KnowledgeCheckProps {
  questions: KnowledgeQuestion[];
  onLocateNode?: (nodeId: string) => void;
}

export function KnowledgeCheck({
  questions,
  onLocateNode,
}: KnowledgeCheckProps) {
  const [answers, setAnswers] = useState<Record<string, number>>({});

  return (
    <Panel
      title="Conceptual Verification"
      subtitle="Check your understanding against app/model.py"
      badge="structural"
      badgeLabel="Self-Check"
    >
      <div className="stack-md">
        {questions.map((q, qIdx) => {
          const chosen = answers[q.id];
          const answered = chosen !== undefined;
          const isCorrect = chosen === q.correctIndex;

          return (
            <div className="kc-card" key={q.id}>
              <div className="kc-question">
                <span className="mono kc-num">Q{qIdx + 1}</span>
                <span>{q.question}</span>
              </div>

              <div className="kc-options">
                {q.options.map((opt, optIdx) => {
                  const isSelected = chosen === optIdx;
                  const showCorrect = answered && optIdx === q.correctIndex;
                  const showWrong = answered && isSelected && !isCorrect;
                  return (
                    <button
                      key={opt}
                      type="button"
                      className={`kc-option ${isSelected ? 'selected' : ''} ${
                        showCorrect ? 'correct' : ''
                      } ${showWrong ? 'wrong' : ''}`}
                      onClick={() =>
                        setAnswers((prev) => ({ ...prev, [q.id]: optIdx }))
                      }
                    >
                      <span className="mono kc-letter">
                        {String.fromCharCode(65 + optIdx)}
                      </span>
                      <span>{opt}</span>
                    </button>
                  );
                })}
              </div>

              {answered && (
                <div className={`kc-feedback ${isCorrect ? 'ok' : 'review'}`}>
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      gap: 8,
                      flexWrap: 'wrap',
                    }}
                  >
                    <span
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: 6,
                        fontWeight: 600,
                      }}
                    >
                      {isCorrect ? (
                        <CheckCircle2 size={14} />
                      ) : (
                        <HelpCircle size={14} />
                      )}
                      {isCorrect
                        ? 'Correct'
                        : `Expected option ${String.fromCharCode(65 + q.correctIndex)}`}
                    </span>

                    {q.relatedNodeId && onLocateNode && (
                      <button
                        type="button"
                        className="code-jump-btn"
                        onClick={() => {
                          if (q.relatedNodeId) onLocateNode(q.relatedNodeId);
                        }}
                      >
                        <span>Inspect in diagram</span>
                        <ArrowUpRight size={12} />
                      </button>
                    )}
                  </div>
                  <p style={{ margin: '6px 0 0' }}>{q.explanation}</p>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </Panel>
  );
}
