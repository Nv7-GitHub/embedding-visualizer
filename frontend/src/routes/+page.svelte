<script lang="ts">
  import { onMount } from "svelte";

  interface Token {
    index: number;
    id: number;
    text: string;
  }

  interface Point {
    label: string;
    x: number;
    y: number;
  }

  let inputText = $state("");
  let tokens: Token[] = $state([]);
  let selectedIndices = $state<Set<number>>(new Set());
  let contextLabel = $state("");
  let points: Point[] = $state([]);
  let isLoading = $state(false);
  let error = $state("");

  const API_URL = "http://127.0.0.1:5000/api";

  // Load existing points on mount
  onMount(async () => {
    try {
      const response = await fetch(`${API_URL}/points`);
      if (response.ok) {
        const data = await response.json();
        points = data.points;
      }
    } catch (err) {
      console.error("Failed to load existing points:", err);
    }
  });

  async function tokenize() {
    if (!inputText.trim()) return;

    isLoading = true;
    error = "";

    try {
      const response = await fetch(`${API_URL}/tokenize`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: inputText }),
      });

      if (!response.ok) throw new Error("Failed to tokenize");

      const data = await response.json();
      tokens = data.tokens;
      selectedIndices = new Set();
    } catch (err) {
      error = "Failed to tokenize text";
      console.error(err);
    } finally {
      isLoading = false;
    }
  }

  function toggleToken(index: number) {
    if (selectedIndices.has(index)) {
      selectedIndices.delete(index);
    } else {
      selectedIndices.add(index);
    }
    selectedIndices = new Set(selectedIndices);
  }

  // Auto-populate label with selected tokens
  $effect(() => {
    if (selectedIndices.size > 0) {
      const selectedTokens = Array.from(selectedIndices)
        .sort((a, b) => a - b)
        .map((i) => tokens[i]?.text || "")
        .join("");
      contextLabel = selectedTokens;
    }
  });

  async function addToGraph() {
    if (!inputText.trim() || selectedIndices.size === 0) {
      error = "Please select at least one token";
      return;
    }

    const label = contextLabel.trim() || `Embedding ${points.length + 1}`;
    isLoading = true;
    error = "";

    try {
      const response = await fetch(`${API_URL}/embed`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: inputText,
          selected_indices: Array.from(selectedIndices),
          label: label,
        }),
      });

      if (!response.ok) throw new Error("Failed to get embeddings");

      const data = await response.json();
      points = data.points;
      contextLabel = "";
    } catch (err) {
      error = "Failed to calculate embeddings";
      console.error(err);
    } finally {
      isLoading = false;
    }
  }

  async function removePoint(label: string) {
    try {
      const response = await fetch(`${API_URL}/remove`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ label }),
      });

      if (!response.ok) throw new Error("Failed to remove point");

      const data = await response.json();
      points = data.points;
    } catch (err) {
      console.error(err);
    }
  }

  async function clearAll() {
    try {
      await fetch(`${API_URL}/clear`, { method: "POST" });
      points = [];
    } catch (err) {
      console.error(err);
    }
  }

  // Calculate graph dimensions
  $effect(() => {
    if (points.length === 0) return;

    const padding = 40;
    const xs = points.map((p) => p.x);
    const ys = points.map((p) => p.y);

    const minX = Math.min(...xs);
    const maxX = Math.max(...xs);
    const minY = Math.min(...ys);
    const maxY = Math.max(...ys);

    const rangeX = maxX - minX || 1;
    const rangeY = maxY - minY || 1;

    return { minX, maxX, minY, maxY, rangeX, rangeY, padding };
  });

  function getColor(index: number): string {
    const colors = [
      "#FF6B6B",
      "#4ECDC4",
      "#45B7D1",
      "#FFA07A",
      "#98D8C8",
      "#F7DC6F",
      "#BB8FCE",
      "#85C1E2",
      "#F8B739",
      "#52B788",
    ];
    return colors[index % colors.length];
  }
</script>

<main>
  <div class="container">
    <!-- Graph Area -->
    <div class="graph-area">
      <h1>Embedding Space Visualization</h1>

      {#if points.length === 0}
        <div class="empty-state">
          <p>Add embeddings to visualize them in 2D space</p>
        </div>
      {:else}
        <svg class="graph" viewBox="0 0 1200 600">
          <!-- Grid lines -->
          <line
            x1="0"
            y1="300"
            x2="1200"
            y2="300"
            stroke="#e0e0e0"
            stroke-width="1"
          />
          <line
            x1="600"
            y1="0"
            x2="600"
            y2="600"
            stroke="#e0e0e0"
            stroke-width="1"
          />

          <!-- Points -->
          {#each points as point, i (point.label)}
            {@const minX = Math.min(...points.map((p) => p.x))}
            {@const maxX = Math.max(...points.map((p) => p.x))}
            {@const minY = Math.min(...points.map((p) => p.y))}
            {@const maxY = Math.max(...points.map((p) => p.y))}
            {@const rangeX = maxX - minX || 1}
            {@const rangeY = maxY - minY || 1}
            {@const padding = 60}
            {@const x =
              points.length === 1
                ? 600
                : padding + ((point.x - minX) / rangeX) * (1200 - 2 * padding)}
            {@const y =
              points.length === 1
                ? 300
                : 600 -
                  padding -
                  ((point.y - minY) / rangeY) * (600 - 2 * padding)}

            <g class="point-group" style="--delay: {i * 50}ms">
              <circle
                class="point-circle"
                cx={x}
                cy={y}
                r="8"
                fill={getColor(i)}
                stroke="white"
                stroke-width="2"
                onclick={() => removePoint(point.label)}
                style="cursor: pointer;"
              />
              <text
                class="point-label"
                {x}
                y={y - 15}
                text-anchor="middle"
                fill="#333"
                font-size="12"
                font-weight="500"
              >
                {point.label}
              </text>
            </g>
          {/each}
        </svg>

        <div class="controls">
          <div class="points-list">
            {#each points as point, i (point.label)}
              <div class="point-item">
                <div
                  class="point-color"
                  style="background: {getColor(i)}"
                ></div>
                <span class="point-name">{point.label}</span>
                <button
                  class="delete-point-btn"
                  onclick={() => removePoint(point.label)}
                  title="Delete this point"
                >
                  ×
                </button>
              </div>
            {/each}
          </div>
          <button class="clear-btn" onclick={clearAll}>Clear All</button>
        </div>
      {/if}
    </div>

    <!-- Input Area -->
    <div class="input-area">
      {#if error}
        <div class="error">{error}</div>
      {/if}

      <div class="input-row">
        <input
          type="text"
          bind:value={inputText}
          placeholder="Enter a sentence to tokenize..."
          onkeydown={(e) => e.key === "Enter" && tokenize()}
          class="text-input"
        />
        <button onclick={tokenize} disabled={isLoading} class="btn">
          {isLoading ? "..." : "Tokenize"}
        </button>
      </div>

      {#if tokens.length > 0}
        <div class="tokens-container">
          <div class="tokens">
            {#each tokens as token (token.index)}
              <button
                class="token"
                class:selected={selectedIndices.has(token.index)}
                onclick={() => toggleToken(token.index)}
                style="--color: {getColor(token.index)}"
              >
                {token.text}
              </button>
            {/each}
          </div>

          <div class="add-controls">
            <input
              type="text"
              bind:value={contextLabel}
              placeholder="Label (e.g., Bank (Financial))"
              class="label-input"
            />
            <button
              onclick={addToGraph}
              disabled={isLoading || selectedIndices.size === 0}
              class="btn add-btn"
            >
              Add to Graph
            </button>
          </div>
        </div>
      {/if}
    </div>
  </div>
</main>

<style>
  :global(body) {
    margin: 0;
    padding: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Oxygen,
      Ubuntu, sans-serif;
    background: #f8f9fa;
    color: #2c3e50;
  }

  main {
    height: 100vh;
    display: flex;
    flex-direction: column;
  }

  .container {
    height: 100vh;
    display: flex;
    flex-direction: column;
  }

  .graph-area {
    flex: 1;
    display: flex;
    flex-direction: column;
    padding: 2rem;
    background: white;
    overflow: hidden;
  }

  h1 {
    margin: 0 0 1rem 0;
    font-size: 1.5rem;
    font-weight: 600;
    color: #2c3e50;
  }

  .empty-state {
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #95a5a6;
    font-size: 1.1rem;
  }

  .graph {
    flex: 1;
    width: 100%;
    max-height: calc(100vh - 350px);
  }

  .point-group {
    animation: fadeIn 0.5s ease-out var(--delay, 0ms) both;
  }

  @keyframes fadeIn {
    from {
      opacity: 0;
      transform: scale(0.5);
    }
    to {
      opacity: 1;
      transform: scale(1);
    }
  }

  .point-group circle {
    transition: all 0.6s cubic-bezier(0.4, 0, 0.2, 1);
  }

  .point-group text {
    transition: all 0.6s cubic-bezier(0.4, 0, 0.2, 1);
    pointer-events: none;
  }

  .point-circle:hover {
    r: 12;
    filter: brightness(1.1);
  }

  .point-group:hover .point-label {
    font-size: 14px;
    font-weight: 600;
  }

  .controls {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    margin-top: 1rem;
    gap: 1rem;
  }

  .points-list {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    flex: 1;
  }

  .point-item {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.4rem 0.6rem;
    background: #f8f9fa;
    border: 1px solid #e0e0e0;
    border-radius: 6px;
    font-size: 0.85rem;
  }

  .point-color {
    width: 12px;
    height: 12px;
    border-radius: 50%;
    border: 2px solid white;
    box-shadow: 0 0 0 1px #ccc;
  }

  .point-name {
    font-weight: 500;
    color: #2c3e50;
  }

  .delete-point-btn {
    background: none;
    border: none;
    color: #e74c3c;
    font-size: 1.4rem;
    line-height: 1;
    cursor: pointer;
    padding: 0;
    margin-left: 0.25rem;
    width: 20px;
    height: 20px;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 50%;
    transition: all 0.2s;
  }

  .delete-point-btn:hover {
    background: #fee;
    color: #c0392b;
  }

  .clear-btn {
    padding: 0.5rem 1rem;
    background: #e74c3c;
    color: white;
    border: none;
    border-radius: 6px;
    cursor: pointer;
    font-size: 0.9rem;
    transition: background 0.2s;
  }

  .clear-btn:hover {
    background: #c0392b;
  }

  .input-area {
    border-top: 1px solid #e0e0e0;
    background: white;
    padding: 1.5rem 2rem;
    box-shadow: 0 -4px 6px rgba(0, 0, 0, 0.05);
  }

  .error {
    padding: 0.75rem;
    background: #fee;
    color: #c33;
    border-radius: 6px;
    margin-bottom: 1rem;
    font-size: 0.9rem;
  }

  .input-row {
    display: flex;
    gap: 0.75rem;
    margin-bottom: 1rem;
  }

  .text-input {
    flex: 1;
    padding: 0.75rem;
    border: 2px solid #e0e0e0;
    border-radius: 8px;
    font-size: 1rem;
    transition: border-color 0.2s;
  }

  .text-input:focus {
    outline: none;
    border-color: #3498db;
  }

  .btn {
    padding: 0.75rem 1.5rem;
    background: #3498db;
    color: white;
    border: none;
    border-radius: 8px;
    cursor: pointer;
    font-size: 1rem;
    font-weight: 500;
    transition: background 0.2s;
    white-space: nowrap;
  }

  .btn:hover:not(:disabled) {
    background: #2980b9;
  }

  .btn:disabled {
    opacity: 0.5;
    cursor: not-allowed;
  }

  .tokens-container {
    display: flex;
    flex-direction: column;
    gap: 1rem;
  }

  .tokens {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
  }

  .token {
    padding: 0.5rem 0.75rem;
    background: #f8f9fa;
    border: 2px solid #e0e0e0;
    border-radius: 6px;
    cursor: pointer;
    font-size: 0.95rem;
    transition: all 0.2s;
    white-space: pre;
  }

  .token:hover {
    background: #e8f4f8;
    border-color: #3498db;
  }

  .token.selected {
    background: var(--color);
    color: white;
    border-color: var(--color);
    font-weight: 500;
  }

  .add-controls {
    display: flex;
    gap: 0.75rem;
  }

  .label-input {
    flex: 1;
    padding: 0.75rem;
    border: 2px solid #e0e0e0;
    border-radius: 8px;
    font-size: 0.95rem;
  }

  .label-input:focus {
    outline: none;
    border-color: #3498db;
  }

  .add-btn {
    background: #27ae60;
  }

  .add-btn:hover:not(:disabled) {
    background: #229954;
  }
</style>
