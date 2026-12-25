
import { useState } from "react";

function App() {
  const [prompt, setPrompt] = useState("Alice was");
  const [maxTokens, setMaxTokens] = useState(200);
  const [generatedText, setGeneratedText] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  async function handleGenerate() {
    setLoading(true);
    setError("");
    setGeneratedText("");

    try {
      const response = await fetch("http://127.0.0.1:8000/generate", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          prompt: prompt,
          max_new_tokens: maxTokens,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Something went wrong.");
      }

      setGeneratedText(data.generated_text);

    } catch (err) {
      setError(err.message);

    } finally {
      setLoading(false);
    }
  }
  return (
    <main className="container">
      <header>
        <h1>MiniGPT</h1>
        <p>A character-level GPT model trained from scratch.</p>
      </header>

      <section className="playground">
        <label htmlFor="prompt">Your prompt</label>

        <textarea
          id="prompt"
          value={prompt}
          onChange={(event) => setPrompt(event.target.value)}
          placeholder="Start writing..."
          rows={5}
        />

        <div className="controls">
          <label htmlFor="tokens">
            New tokens: {maxTokens}
          </label>

          <input
            id="tokens"
            type="range"
            min="1"
            max="500"
            value={maxTokens}
            onChange={(event) =>
              setMaxTokens(Number(event.target.value))
            }
          />
        </div>

        <button
          type="button"
          onClick={handleGenerate}
          disabled={loading || !prompt.trim()}
        >
          {loading ? "Generating..." : "Generate"}
        </button>


        <div className="output">
          <h2>Generated text</h2>

          {error && <p className="error">{error}</p>}

          <p>
            {generatedText || "Your generated text will appear here..."}
          </p>
        </div>

      </section>
    </main>
  );
}

export default App;
