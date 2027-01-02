import { useState } from 'react';
import type { ReactNode } from 'react';
import {
  Activity,
  Box,
  Cpu,
  Eye,
  GitBranch,
  Layers,
  Menu,
  Terminal,
  X,
} from 'lucide-react';
import { CURRICULUM_CHAPTERS } from '../../data/curriculumSpec';
import { MODEL_CONFIG } from '../../data/modelSpec';
import type { ApiHealthStatus, SectionId } from '../../types/lab';
import { DataBadge } from './DataBadge';

interface AppShellProps {
  activeSection: SectionId;
  onSelectSection: (section: SectionId) => void;
  apiStatus: ApiHealthStatus;
  onRefreshApi: () => void;
  children: ReactNode;
}

interface LabNavItem {
  id: SectionId;
  title: string;
  icon: ReactNode;
}

const LAB_ITEMS: LabNavItem[] = [
  {
    id: 'architecture',
    title: 'Architecture Explorer',
    icon: <GitBranch size={16} strokeWidth={1.8} />,
  },
  {
    id: 'tensors',
    title: 'Tensor Visualizer',
    icon: <Box size={16} strokeWidth={1.8} />,
  },
  {
    id: 'attention',
    title: 'Attention Explorer',
    icon: <Eye size={16} strokeWidth={1.8} />,
  },
  {
    id: 'training',
    title: 'Training Lab',
    icon: <Activity size={16} strokeWidth={1.8} />,
  },
  {
    id: 'generation',
    title: 'Generation Playground',
    icon: <Terminal size={16} strokeWidth={1.8} />,
  },
];

function getActiveBreadcrumb(section: SectionId): string {
  if (section === 'overview') return 'Overview & Curriculum';
  const ch = CURRICULUM_CHAPTERS.find((c) => c.sectionId === section);
  if (ch) return `Chapter 0${ch.number} · ${ch.title}`;
  const lab = LAB_ITEMS.find((l) => l.id === section);
  return lab ? `Lab · ${lab.title}` : 'Workspace';
}

export function AppShell({
  activeSection,
  onSelectSection,
  apiStatus,
  onRefreshApi,
  children,
}: AppShellProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const handleSelect = (id: SectionId) => {
    onSelectSection(id);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-left">
          <button
            type="button"
            className="mobile-menu-btn"
            aria-label="Toggle navigation"
            onClick={() => setMobileMenuOpen((v) => !v)}
          >
            {mobileMenuOpen ? <X size={17} /> : <Menu size={17} />}
          </button>
          <div className="brand">
            <div className="brand-mark">
              <Cpu size={14} strokeWidth={2} />
            </div>
            <span className="brand-title">MiniGPT Textbook</span>
            <span className="brand-sub">{getActiveBreadcrumb(activeSection)}</span>
          </div>
        </div>

        <div className="topbar-right">
          <div className="config-strip" title="Active checkpoint specification">
            <span>d={MODEL_CONFIG.embedding_dim}</span>
            <span className="sep">·</span>
            <span>H={MODEL_CONFIG.num_heads}</span>
            <span className="sep">·</span>
            <span>L={MODEL_CONFIG.num_layers}</span>
            <span className="sep">·</span>
            <span>V={MODEL_CONFIG.vocab_size}</span>
            <span className="sep">·</span>
            <span>T≤{MODEL_CONFIG.block_size}</span>
          </div>

          <button
            type="button"
            className="api-status-btn"
            onClick={onRefreshApi}
            title={`${apiStatus.message}${
              apiStatus.lastChecked ? ` · checked ${apiStatus.lastChecked}` : ''
            } — Click to re-check`}
          >
            <span className={`status-dot ${apiStatus.state}`} />
            <span>
              {apiStatus.state === 'online'
                ? `API Online${apiStatus.latencyMs !== null ? ` · ${apiStatus.latencyMs}ms` : ''}`
                : apiStatus.state === 'checking'
                ? 'Checking API…'
                : 'API Offline'}
            </span>
          </button>
        </div>
      </header>

      <div
        className={`sidebar-backdrop ${mobileMenuOpen ? 'open' : ''}`}
        onClick={() => setMobileMenuOpen(false)}
      />

      <aside className={`sidebar ${mobileMenuOpen ? 'open' : ''}`}>
        <div>
          <div className="nav-section">
            <nav className="nav-list" aria-label="Platform Overview">
              <button
                type="button"
                className={`nav-item ${activeSection === 'overview' ? 'active' : ''}`}
                onClick={() => handleSelect('overview')}
              >
                <span className="nav-item-icon">
                  <Layers size={16} strokeWidth={1.8} />
                </span>
                <span className="nav-item-title">Overview</span>
              </button>
            </nav>
          </div>

          <div className="nav-section">
            <div className="nav-group-label">Chapters (01–07)</div>
            <nav className="nav-list" aria-label="Educational chapters">
              {CURRICULUM_CHAPTERS.map((ch) => (
                <button
                  key={ch.sectionId}
                  type="button"
                  className={`nav-item ${
                    activeSection === ch.sectionId ? 'active' : ''
                  }`}
                  onClick={() => handleSelect(ch.sectionId)}
                >
                  <span className="nav-item-num">0{ch.number}</span>
                  <span className="nav-item-title">{ch.title}</span>
                </button>
              ))}
            </nav>
          </div>

          <div className="nav-section" style={{ marginBottom: 0 }}>
            <div className="nav-group-label">Interactive Labs</div>
            <nav className="nav-list" aria-label="Interactive laboratories">
              {LAB_ITEMS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className={`nav-item ${activeSection === item.id ? 'active' : ''}`}
                  onClick={() => handleSelect(item.id)}
                >
                  <span className="nav-item-icon">{item.icon}</span>
                  <span className="nav-item-title">{item.title}</span>
                </button>
              ))}
            </nav>
          </div>
        </div>

        <div className="sidebar-footer">
          <div className="nav-group-label" style={{ padding: '0 6px 2px' }}>
            Data Provenance
          </div>
          <div className="legend-stack">
            <div className="legend-row">
              <DataBadge provenance="live" />
              <span>Live FastAPI</span>
            </div>
            <div className="legend-row">
              <DataBadge provenance="recorded" />
              <span>Notebook log</span>
            </div>
            <div className="legend-row">
              <DataBadge provenance="structural" />
              <span>Model truth</span>
            </div>
            <div className="legend-row">
              <DataBadge provenance="sample" />
              <span>Demo / sample</span>
            </div>
          </div>
          <div className="sidebar-meta">
            <div>{MODEL_CONFIG.checkpoint_name}</div>
            <div>{apiStatus.baseUrl}</div>
          </div>
        </div>
      </aside>

      <main className="main-workspace">{children}</main>
    </div>
  );
}
