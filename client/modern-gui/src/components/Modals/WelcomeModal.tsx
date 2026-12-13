import React from 'react';
import { t } from '../../locales';
import { LoadingProgressContent } from './LoadingScreen';
import type { LoadingPanelData } from '../../scripts/loadingPanel';

interface WelcomeModalProps {
  loadingPanel?: LoadingPanelData | null;
}

const WelcomeModal: React.FC<WelcomeModalProps> = ({ loadingPanel }) => {
  return (
    <div className={`text-center ${loadingPanel ? 'py-3' : 'py-6'} flex flex-col items-center select-none`}>
      <h2 className="text-4xl font-black text-on-surface tracking-widest mb-4">
        <span className="bg-gradient-to-r from-primary to-tertiary bg-clip-text text-transparent">AuraEcho</span>
      </h2>
      <p className="text-xs text-on-surface-variant tracking-wider max-w-xs leading-relaxed font-medium">
        {t('welcomeModalDesc')}
      </p>
      {loadingPanel && (
        <div
          className="w-full max-w-sm mt-5 rounded-2xl bg-surface-container/80 border p-4 text-left"
          style={{ borderColor: 'rgba(255, 255, 255, 0.08)' }}
        >
          <LoadingProgressContent state={loadingPanel} />
        </div>
      )}
    </div>
  );
};

export default WelcomeModal;