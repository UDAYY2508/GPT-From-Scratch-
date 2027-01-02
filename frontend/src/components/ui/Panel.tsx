import type { ReactNode } from 'react';
import type { DataProvenance } from '../../types/lab';
import { DataBadge } from '../layout/DataBadge';

interface PanelProps {
  title: string;
  subtitle?: string;
  badge?: DataProvenance;
  badgeLabel?: string;
  actions?: ReactNode;
  tight?: boolean;
  className?: string;
  children: ReactNode;
}

export function Panel({
  title,
  subtitle,
  badge,
  badgeLabel,
  actions,
  tight = false,
  className = '',
  children,
}: PanelProps) {
  return (
    <section className={`panel ${className}`}>
      <header className="panel-header">
        <div className="panel-title-wrap">
          <h3 className="panel-title">{title}</h3>
          {subtitle && <span className="panel-subtitle">{subtitle}</span>}
          {badge && <DataBadge provenance={badge} label={badgeLabel} />}
        </div>
        {actions && <div className="panel-actions">{actions}</div>}
      </header>
      <div className={`panel-body ${tight ? 'tight' : ''}`}>{children}</div>
    </section>
  );
}
