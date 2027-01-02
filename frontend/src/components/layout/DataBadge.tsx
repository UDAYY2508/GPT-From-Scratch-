import type { DataProvenance } from '../../types/lab';

interface DataBadgeProps {
  provenance: DataProvenance;
  label?: string;
}

const DEFAULT_LABELS: Record<DataProvenance, string> = {
  live: 'Live API',
  recorded: 'Recorded Log',
  structural: 'Structural',
  sample: 'Sample Data',
};

export function DataBadge({ provenance, label }: DataBadgeProps) {
  return (
    <span className={`data-badge ${provenance}`}>
      {label ?? DEFAULT_LABELS[provenance]}
    </span>
  );
}
