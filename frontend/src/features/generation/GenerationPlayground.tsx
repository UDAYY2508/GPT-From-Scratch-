import { useState } from 'react';
import { Check, Copy, Play, RotateCcw } from 'lucide-react';
import { MetricCard } from '../../components/ui/MetricCard';
import { Panel } from '../../components/ui/Panel';
import { MODEL_CONFIG } from '../../data/modelSpec';
import { generateText } from '../../services/api';
import type { ApiHealthStatus } from '../../types/lab';

interface GenerationPlaygroundProps {
  apiStatus: ApiHealthStatus;
  onRefreshApi: () => void;
}

export function GenerationPlayground({
  apiStatus,
  onRefreshApi,
}: GenerationPlaygroundProps) {
  const [prompt, setPrompt] = useState('Alice was');
  const [maxTokens, setMaxTokens] = useState(200);
  const [generatedText, setGeneratedText] = useState('');
  const [lastPrompt, setLastPrompt] = useState('');
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [copied, setCopied] = useState(false);

  async function handleGenerate() {
    setLoading(true);
    setError('');
    setGeneratedText('');
    setLatencyMs(null);
    setCopied(false);

    try {
      const result = await generateText({
        prompt,
        max_new_tokens: maxTokens,
      });
      setGeneratedText(result.generatedText);
      setLastPrompt(prompt);
      setLatencyMs(result.latencyMs);
      if (apiStatus.state === 'offline') {
        onRefreshApi();
      }
    } catch (err: unknown) {
      const message =
        err instanceof Error ? err.message : 'Unexpected request error.';
      setError(message);
    } finally {
      setLoading(false);
    }
  }

  const handleCopy = async () => {
    if (!generatedText) return;
    await navigator.clipboard.writeText(generatedText);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  const promptMatchesPrefix =
    Boolean(lastPrompt) && generatedText.startsWith(lastPrompt);
  const newCharsGenerated = promptMatchesPrefix
    ? generatedText.length - lastPrompt.length
    : generatedText.length;

  return (
    <div className="stack-lg">
      <header className="page-header">
        <div>
          <div className="page-eyebrow">Live Inference</div>
          <h1 className="page-title">Generation Playground</h1>
          <p className="page-desc">
            Autoregressive character generation powered directly by your FastAPI{' '}
            <code className="mono">POST /generate</code> endpoint and{' '}
            <code className="mono">{MODEL_CONFIG.checkpoint_name}</code>.
          </p>
        </div>
      </header>

      {apiStatus.state === 'offline' && (
        <div className="notice error">
          <div>
            Backend at <code className="mono">{apiStatus.baseUrl}</code> is
            currently unreachable. Start FastAPI with{' '}
            <code className="mono">uvicorn app.main:app --reload</code> and
            re-check status in the top bar.
          </div>
        </div>
      )}

      <div className="split-2">
        <Panel
          title="Prompt & Token Budget"
          subtitle="POST /generate"
          badge="live"
        >
          <div className="stack-md">
            <div>
              <div className="field-label">
                <label htmlFor="playground-prompt">Prompt (character-level)</label>
                <span>
                  {prompt.length} / 1000 chars
                  {prompt.length > MODEL_CONFIG.block_size
                    ? ` · last ${MODEL_CONFIG.block_size} enter context`
                    : ''}
                </span>
              </div>
              <textarea
                id="playground-prompt"
                className="textarea-input"
                rows={5}
                value={prompt}
                maxLength={1000}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder="Start writing (e.g. Alice was)..."
              />
            </div>

            <div>
              <div className="field-label">
                <label htmlFor="playground-max-tokens">
                  Max New Tokens (characters)
                </label>
                <span style={{ color: 'var(--accent-primary)', fontWeight: 600 }}>
                  {maxTokens}
                </span>
              </div>
              <input
                id="playground-max-tokens"
                className="range-input"
                type="range"
                min={1}
                max={500}
                value={maxTokens}
                onChange={(e) => setMaxTokens(Number(e.target.value))}
              />
              <div
                className="mono"
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  fontSize: 10.5,
                  color: 'var(--text-muted)',
                  marginTop: 3,
                }}
              >
                <span>1</span>
                <span>125</span>
                <span>250</span>
                <span>375</span>
                <span>500</span>
              </div>
            </div>

            <div style={{ display: 'flex', gap: 10 }}>
              <button
                type="button"
                className="btn btn-primary"
                style={{ flex: 1 }}
                disabled={loading || !prompt.trim()}
                onClick={() => void handleGenerate()}
              >
                <Play size={13} />
                {loading ? 'Generating…' : 'Generate Text'}
              </button>
              <button
                type="button"
                className="btn"
                disabled={loading}
                onClick={() => {
                  setGeneratedText('');
                  setError('');
                  setLatencyMs(null);
                  setLastPrompt('');
                  setCopied(false);
                }}
              >
                <RotateCcw size={13} />
                Clear
              </button>
            </div>

            {error && <div className="notice error">{error}</div>}
          </div>
        </Panel>

        <Panel
          title="Sampling Strategy (Future Backend)"
          subtitle="Requires model.generate() parameters"
          badge="structural"
          badgeLabel="Read-Only"
        >
          <div className="stack-md">
            <p style={{ margin: 0, fontSize: 13, color: 'var(--text-secondary)' }}>
              The existing backend performs pure multinomial sampling (
              <code className="mono">torch.multinomial(softmax(logits), 1)</code>
              ). These controls remain disabled until{' '}
              <code className="mono">POST /generate</code> accepts them.
            </p>
            <div className="future-controls-grid">
              <div className="future-control-box">
                <div className="field-label">
                  <span>Strategy</span>
                  <span>fixed</span>
                </div>
                <select
                  className="select-input"
                  style={{ width: '100%' }}
                  disabled
                  value="multinomial"
                >
                  <option value="multinomial">multinomial (current)</option>
                  <option value="greedy">greedy (argmax)</option>
                  <option value="top_k">top-k sampling</option>
                  <option value="top_p">nucleus (top-p)</option>
                </select>
              </div>
              <div className="future-control-box">
                <div className="field-label">
                  <span>Temperature</span>
                  <span>1.0</span>
                </div>
                <input
                  type="range"
                  className="range-input"
                  min={0.1}
                  max={2.0}
                  step={0.1}
                  value={1.0}
                  disabled
                />
              </div>
              <div className="future-control-box">
                <div className="field-label">
                  <span>Top-K</span>
                  <span>off</span>
                </div>
                <input
                  type="range"
                  className="range-input"
                  min={1}
                  max={98}
                  value={98}
                  disabled
                />
              </div>
            </div>
          </div>
        </Panel>
      </div>

      {generatedText && (
        <div className="metric-grid">
          <MetricCard label="Prompt Chars" value={lastPrompt.length} />
          <MetricCard label="Generated Chars" value={newCharsGenerated} />
          <MetricCard label="Total Output" value={generatedText.length} />
          <MetricCard
            label="Inference Latency"
            value={latencyMs !== null ? `${latencyMs} ms` : '—'}
            sub="CPU · POST /generate"
          />
        </div>
      )}

      <Panel
        title="Generated Output"
        subtitle={
          promptMatchesPrefix
            ? 'Input prompt echo highlighted'
            : 'Model character stream'
        }
        badge="live"
        actions={
          generatedText ? (
            <button
              type="button"
              className="btn"
              onClick={() => void handleCopy()}
            >
              {copied ? <Check size={13} /> : <Copy size={13} />}
              {copied ? 'Copied' : 'Copy Output'}
            </button>
          ) : undefined
        }
      >
        <div className="output-console">
          {generatedText ? (
            promptMatchesPrefix ? (
              <>
                <span className="output-prompt-echo">{lastPrompt}</span>
                {generatedText.slice(lastPrompt.length)}
              </>
            ) : (
              generatedText
            )
          ) : (
            <span className="output-placeholder">
              {loading
                ? 'Running autoregressive forward passes on FastAPI backend…'
                : 'Generated text from POST /generate will appear here.'}
            </span>
          )}
        </div>
      </Panel>
    </div>
  );
}
