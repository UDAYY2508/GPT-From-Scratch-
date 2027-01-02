import { useState } from 'react';

export type HeatmapColorMode = 'diverging' | 'attention';

interface HeatmapMatrixProps {
  values: (number | null)[][];
  rowLabels: string[];
  colLabels: string[];
  colorMode?: HeatmapColorMode;
  min?: number;
  max?: number;
  cellSize?: number;
  showNumbers?: boolean;
  onCellHover?: (info: {
    row: number;
    col: number;
    value: number | null;
  } | null) => void;
}

function getCellBackground(
  value: number | null,
  colorMode: HeatmapColorMode,
  min: number,
  max: number
): string {
  if (value === null) {
    return 'repeating-linear-gradient(135deg, #f4f4f5, #f4f4f5 4px, #e4e4e7 4px, #e4e4e7 8px)';
  }

  if (colorMode === 'attention') {
    const t = Math.max(
      0,
      Math.min(1, max === min ? 0 : (value - min) / (max - min))
    );
    // Warm paper → soft indigo-violet
    const r = Math.round(250 + (91 - 250) * t);
    const g = Math.round(250 + (79 - 250) * t);
    const b = Math.round(249 + (224 - 249) * t);
    return `rgb(${r}, ${g}, ${b})`;
  }

  // Diverging on light ground: negative = restrained slate-blue, zero = white, positive = restrained violet
  const absMax = Math.max(Math.abs(min), Math.abs(max), 0.0001);
  const norm = Math.max(-1, Math.min(1, value / absMax));
  if (norm >= 0) {
    const r = Math.round(252 + (91 - 252) * norm);
    const g = Math.round(252 + (79 - 252) * norm);
    const b = Math.round(253 + (224 - 253) * norm);
    return `rgb(${r}, ${g}, ${b})`;
  }
  const mag = Math.abs(norm);
  const r = Math.round(252 + (37 - 252) * mag);
  const g = Math.round(252 + (99 - 252) * mag);
  const b = Math.round(253 + (235 - 253) * mag);
  return `rgb(${r}, ${g}, ${b})`;
}

function getTextColor(
  value: number | null,
  colorMode: HeatmapColorMode,
  min: number,
  max: number
): string {
  if (value === null) return '#71717a';
  if (colorMode === 'attention') {
    const t = max === min ? 0 : (value - min) / (max - min);
    return t > 0.56 ? '#ffffff' : '#27272a';
  }
  const absMax = Math.max(Math.abs(min), Math.abs(max), 0.0001);
  return Math.abs(value / absMax) > 0.58 ? '#ffffff' : '#27272a';
}

export function HeatmapMatrix({
  values,
  rowLabels,
  colLabels,
  colorMode = 'diverging',
  min,
  max,
  cellSize = 40,
  showNumbers = true,
  onCellHover,
}: HeatmapMatrixProps) {
  const [hovered, setHovered] = useState<{ row: number; col: number } | null>(
    null
  );

  const flat = values.flat().filter((v): v is number => v !== null);
  const computedMin = min ?? (flat.length ? Math.min(...flat) : -1);
  const computedMax = max ?? (flat.length ? Math.max(...flat) : 1);

  return (
    <div className="heatmap-scroll">
      <div
        className="heatmap-grid"
        style={{
          gridTemplateColumns: `44px repeat(${colLabels.length}, ${cellSize}px)`,
        }}
        onMouseLeave={() => {
          setHovered(null);
          onCellHover?.(null);
        }}
      >
        <div className="heatmap-corner" />
        {colLabels.map((label, c) => (
          <div
            key={`col-${c}`}
            className={`heatmap-col-label ${
              hovered?.col === c ? 'highlighted' : ''
            }`}
          >
            {label === ' ' ? '␣' : label}
          </div>
        ))}

        {values.map((row, r) => (
          <div className="heatmap-row-group" key={`row-${r}`}>
            <div
              className={`heatmap-row-label ${
                hovered?.row === r ? 'highlighted' : ''
              }`}
            >
              {rowLabels[r] === ' ' ? '␣' : rowLabels[r]}
            </div>
            {row.map((val, c) => {
              const isActive = hovered?.row === r && hovered?.col === c;
              const isCross = hovered?.row === r || hovered?.col === c;
              return (
                <div
                  key={`cell-${r}-${c}`}
                  className={`heatmap-cell ${isActive ? 'active' : ''} ${
                    isCross && !isActive ? 'cross' : ''
                  }`}
                  style={{
                    width: cellSize,
                    height: cellSize,
                    background: getCellBackground(
                      val,
                      colorMode,
                      computedMin,
                      computedMax
                    ),
                    color: getTextColor(
                      val,
                      colorMode,
                      computedMin,
                      computedMax
                    ),
                  }}
                  onMouseEnter={() => {
                    setHovered({ row: r, col: c });
                    onCellHover?.({ row: r, col: c, value: val });
                  }}
                >
                  {showNumbers
                    ? val === null
                      ? '−∞'
                      : colorMode === 'attention'
                      ? val.toFixed(2)
                      : val.toFixed(1)
                    : ''}
                </div>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}
