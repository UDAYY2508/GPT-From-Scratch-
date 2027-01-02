import { useState } from 'react';
import { AppShell } from './components/layout/AppShell';
import { ArchitectureExplorer } from './features/architecture/ArchitectureExplorer';
import { AttentionExplorer } from './features/attention/AttentionExplorer';
import { Chapter1Foundations } from './features/chapters/Chapter1Foundations';
import { Chapter2Tokenization } from './features/chapters/Chapter2Tokenization';
import { Chapter3SelfAttention } from './features/chapters/Chapter3SelfAttention';
import { Chapter4MultiHead } from './features/chapters/Chapter4MultiHead';
import { Chapter5TransformerBlock } from './features/chapters/Chapter5TransformerBlock';
import { Chapter6ArchitectureTraining } from './features/chapters/Chapter6ArchitectureTraining';
import { Chapter7Inference } from './features/chapters/Chapter7Inference';
import { GenerationPlayground } from './features/generation/GenerationPlayground';
import { OverviewPage } from './features/overview/OverviewPage';
import { TensorVisualizer } from './features/tensors/TensorVisualizer';
import { TrainingLab } from './features/training/TrainingLab';
import { useBackendStatus } from './hooks/useBackendStatus';
import type { SectionId } from './types/lab';

function App() {
  const [activeSection, setActiveSection] = useState<SectionId>('overview');
  const { status: apiStatus, refresh: refreshApi } = useBackendStatus();

  const navigateTo = (section: SectionId) => {
    setActiveSection(section);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <AppShell
      activeSection={activeSection}
      onSelectSection={navigateTo}
      apiStatus={apiStatus}
      onRefreshApi={() => void refreshApi()}
    >
      {activeSection === 'overview' && (
        <OverviewPage apiStatus={apiStatus} onNavigate={navigateTo} />
      )}
      {activeSection === 'chapter-1' && (
        <Chapter1Foundations onNavigate={navigateTo} />
      )}
      {activeSection === 'chapter-2' && (
        <Chapter2Tokenization onNavigate={navigateTo} />
      )}
      {activeSection === 'chapter-3' && (
        <Chapter3SelfAttention onNavigate={navigateTo} />
      )}
      {activeSection === 'chapter-4' && (
        <Chapter4MultiHead onNavigate={navigateTo} />
      )}
      {activeSection === 'chapter-5' && (
        <Chapter5TransformerBlock onNavigate={navigateTo} />
      )}
      {activeSection === 'chapter-6' && (
        <Chapter6ArchitectureTraining onNavigate={navigateTo} />
      )}
      {activeSection === 'chapter-7' && (
        <Chapter7Inference
          apiStatus={apiStatus}
          onNavigate={navigateTo}
          onRefreshApi={() => void refreshApi()}
        />
      )}
      {activeSection === 'architecture' && <ArchitectureExplorer />}
      {activeSection === 'tensors' && <TensorVisualizer />}
      {activeSection === 'attention' && <AttentionExplorer />}
      {activeSection === 'training' && <TrainingLab />}
      {activeSection === 'generation' && (
        <GenerationPlayground
          apiStatus={apiStatus}
          onRefreshApi={() => void refreshApi()}
        />
      )}
    </AppShell>
  );
}

export default App;
