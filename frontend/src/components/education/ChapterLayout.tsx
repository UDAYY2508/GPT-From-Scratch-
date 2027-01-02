import type { ReactNode } from 'react';
import { ArrowLeft, ArrowRight, Compass } from 'lucide-react';
import { CURRICULUM_CHAPTERS } from '../../data/curriculumSpec';
import type { SectionId } from '../../types/lab';

interface ChapterLayoutProps {
  chapterNumber: number;
  title: string;
  description: string;
  linkedLab: SectionId;
  linkedLabLabel: string;
  onNavigate: (section: SectionId) => void;
  children: ReactNode;
}

const PEDAGOGY_JUMP_ITEMS = [
  { id: 'sec-definition', label: '1. Definition & Intuition' },
  { id: 'sec-math', label: '2. Mathematics' },
  { id: 'sec-visual', label: '3. Visualization & Shapes' },
  { id: 'sec-code', label: '4. PyTorch Code' },
  { id: 'sec-experiment', label: '5. Experiment & Quiz' },
];

export function ChapterLayout({
  chapterNumber,
  title,
  description,
  linkedLab,
  linkedLabLabel,
  onNavigate,
  children,
}: ChapterLayoutProps) {
  const prevChapter = CURRICULUM_CHAPTERS.find(
    (c) => c.number === chapterNumber - 1
  );
  const nextChapter = CURRICULUM_CHAPTERS.find(
    (c) => c.number === chapterNumber + 1
  );

  const jumpTo = (id: string) => {
    const el = document.getElementById(id);
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  };

  return (
    <article className="stack-lg">
      <header className="page-header">
        <div>
          <div className="page-eyebrow">
            Chapter 0{chapterNumber} of 07 · Engineering Textbook
          </div>
          <h1 className="page-title">{title}</h1>
          <p className="page-desc">{description}</p>
        </div>
        <button
          type="button"
          className="btn btn-primary"
          onClick={() => onNavigate(linkedLab)}
        >
          <Compass size={15} />
          Open {linkedLabLabel}
        </button>
      </header>

      <nav className="chapter-jump-bar" aria-label="Chapter sections">
        <span
          className="mono"
          style={{
            fontSize: 11.5,
            fontWeight: 600,
            color: 'var(--text-muted)',
            marginRight: 4,
          }}
        >
          SECTIONS:
        </span>
        {PEDAGOGY_JUMP_ITEMS.map((item) => (
          <button
            key={item.id}
            type="button"
            className="chapter-jump-link"
            onClick={() => jumpTo(item.id)}
          >
            {item.label}
          </button>
        ))}
      </nav>

      {children}

      <footer className="chapter-footer-nav">
        {prevChapter ? (
          <button
            type="button"
            className="chapter-nav-btn"
            onClick={() => onNavigate(prevChapter.sectionId)}
          >
            <span
              className="mono"
              style={{
                fontSize: 11.5,
                color: 'var(--text-muted)',
                display: 'inline-flex',
                alignItems: 'center',
                gap: 5,
              }}
            >
              <ArrowLeft size={13} />
              Previous Chapter
            </span>
            <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
              0{prevChapter.number}. {prevChapter.title}
            </span>
          </button>
        ) : (
          <div />
        )}

        {nextChapter ? (
          <button
            type="button"
            className="chapter-nav-btn next"
            onClick={() => onNavigate(nextChapter.sectionId)}
          >
            <span
              className="mono"
              style={{
                fontSize: 11.5,
                color: 'var(--accent-primary)',
                display: 'inline-flex',
                alignItems: 'center',
                gap: 5,
                justifyContent: 'flex-end',
              }}
            >
              Next Chapter
              <ArrowRight size={13} />
            </span>
            <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
              0{nextChapter.number}. {nextChapter.title}
            </span>
          </button>
        ) : (
          <button
            type="button"
            className="chapter-nav-btn next"
            onClick={() => onNavigate('generation')}
          >
            <span
              className="mono"
              style={{
                fontSize: 11.5,
                color: 'var(--accent-primary)',
                display: 'inline-flex',
                alignItems: 'center',
                gap: 5,
                justifyContent: 'flex-end',
              }}
            >
              Final Interactive Lab
              <ArrowRight size={13} />
            </span>
            <span style={{ fontWeight: 600, color: 'var(--text-primary)' }}>
              Generation Playground (Live API)
            </span>
          </button>
        )}
      </footer>
    </article>
  );
}
