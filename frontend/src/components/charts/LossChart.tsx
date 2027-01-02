import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { ExperimentRun } from '../../types/lab';

interface LossChartProps {
  runs: ExperimentRun[];
  selectedIds: string[];
}

export function LossChart({ runs, selectedIds }: LossChartProps) {
  const show64 = selectedIds.includes('gpt-64d-4l');
  const show32 = selectedIds.includes('gpt-32d-2l');
  const showBigram = selectedIds.includes('bigram-baseline');

  const run64 = runs.find((r) => r.id === 'gpt-64d-4l');
  const run32 = runs.find((r) => r.id === 'gpt-32d-2l');

  const stepMap = new Map<
    number,
    { step: number; loss64?: number; loss32?: number }
  >();

  if (show64 && run64) {
    for (const pt of run64.lossCurve) {
      stepMap.set(pt.step, { ...(stepMap.get(pt.step) ?? { step: pt.step }), loss64: pt.loss });
    }
  }

  if (show32 && run32) {
    for (const pt of run32.lossCurve) {
      stepMap.set(pt.step, { ...(stepMap.get(pt.step) ?? { step: pt.step }), loss32: pt.loss });
    }
  }

  const data = Array.from(stepMap.values()).sort((a, b) => a.step - b.step);

  return (
    <div className="chart-container">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart
          data={data}
          margin={{ top: 10, right: 20, bottom: 10, left: 0 }}
        >
          <CartesianGrid stroke="#e7e5e4" strokeDasharray="3 4" />
          <XAxis
            dataKey="step"
            stroke="#71717a"
            tick={{ fontSize: 11, fontFamily: 'var(--font-mono)' }}
          />
          <YAxis
            domain={[1.2, 5.0]}
            stroke="#71717a"
            tick={{ fontSize: 11, fontFamily: 'var(--font-mono)' }}
          />
          <Tooltip
            contentStyle={{
              backgroundColor: '#ffffff',
              borderColor: '#e7e5e4',
              borderRadius: 6,
              fontFamily: 'var(--font-mono)',
              fontSize: 12,
              boxShadow: '0 2px 6px rgba(24,24,27,0.06)',
            }}
            formatter={(value) =>
              typeof value === 'number' ? value.toFixed(4) : String(value ?? '')
            }
            labelFormatter={(step) => `Step ${String(step)}`}
          />
          <Legend
            wrapperStyle={{
              fontFamily: 'var(--font-mono)',
              fontSize: 11.5,
              paddingTop: 6,
            }}
          />
          {showBigram && (
            <ReferenceLine
              y={2.4238}
              stroke="#71717a"
              strokeDasharray="6 4"
              label={{
                value: 'Bigram train (2.4238)',
                position: 'insideTopRight',
                fill: '#71717a',
                fontSize: 11,
                fontFamily: 'var(--font-mono)',
              }}
            />
          )}
          {show64 && (
            <Line
              type="monotone"
              dataKey="loss64"
              name="MiniGPT 64d / 4L (Active)"
              stroke="#5b4fe0"
              strokeWidth={2}
              dot={{ r: 2.5 }}
              activeDot={{ r: 5 }}
              connectNulls
            />
          )}
          {show32 && (
            <Line
              type="monotone"
              dataKey="loss32"
              name="MiniGPT 32d / 2L"
              stroke="#2563eb"
              strokeWidth={2}
              dot={{ r: 2.5 }}
              activeDot={{ r: 5 }}
              connectNulls
            />
          )}
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

export function FinalLossComparisonChart({ runs }: { runs: ExperimentRun[] }) {
  const data = runs.map((r) => ({
    name: r.name.replace(' (Active)', ''),
    Train: r.finalTrainLoss,
    Validation: r.finalValLoss,
  }));

  return (
    <div style={{ width: '100%', height: 260 }}>
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 10, right: 16, bottom: 8, left: 0 }}>
          <CartesianGrid stroke="#e7e5e4" strokeDasharray="3 4" vertical={false} />
          <XAxis
            dataKey="name"
            stroke="#71717a"
            tick={{ fontSize: 11, fontFamily: 'var(--font-mono)' }}
          />
          <YAxis
            domain={[0, 2.8]}
            stroke="#71717a"
            tick={{ fontSize: 11, fontFamily: 'var(--font-mono)' }}
          />
          <Tooltip
            contentStyle={{
              backgroundColor: '#ffffff',
              borderColor: '#e7e5e4',
              borderRadius: 6,
              fontFamily: 'var(--font-mono)',
              fontSize: 12,
            }}
            formatter={(value) =>
              typeof value === 'number' ? value.toFixed(4) : String(value ?? '')
            }
          />
          <Legend
            wrapperStyle={{
              fontFamily: 'var(--font-mono)',
              fontSize: 11.5,
            }}
          />
          <Bar dataKey="Train" fill="#5b4fe0" radius={[3, 3, 0, 0]} />
          <Bar dataKey="Validation" fill="#2563eb" radius={[3, 3, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}
