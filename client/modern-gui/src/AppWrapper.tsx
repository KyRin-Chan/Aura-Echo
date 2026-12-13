import React from 'react';
import { t, subscribeLang } from './locales';
import { AppContextProvider } from './context/AppContext';
import App from './App';
import GenericModal from './components/Modals/GenericModal';
import WelcomeModal from './components/Modals/WelcomeModal';
import { UIContextProvider, useLoadingPanel, useUIContext } from './context/UIContext';
import { ThemeProvider } from './context/ThemeContext';
import { AppRootProvider, useAppRoot } from './context/AppRootProvider';

const WELCOME_DISMISSED_KEY = 'aura_welcome_dismissed';

interface StartupOverlayProps {
  fadeOut: boolean;
  onComplete: () => void;
}

const StartupOverlay: React.FC<StartupOverlayProps> = ({ fadeOut, onComplete }) => {
  const { isLoading } = useUIContext();
  const loadingPanel = useLoadingPanel();
  const { audioContextState } = useAppRoot();
  const isModelLoading = isLoading && Boolean(loadingPanel);

  const hadModelLoadingRef = React.useRef(false);
  const completedRef = React.useRef(false);

  const triggerComplete = React.useCallback(() => {
    if (completedRef.current) return;
    completedRef.current = true;
    const audioContext = audioContextState.audioContext;
    if (audioContext && audioContext.state === 'suspended') {
      void audioContext.resume().catch(() => {});
    }
    onComplete();
  }, [audioContextState.audioContext, onComplete]);

  React.useEffect(() => {
    if (isModelLoading) {
      hadModelLoadingRef.current = true;
    } else if (hadModelLoadingRef.current) {
      triggerComplete();
    }
  }, [isModelLoading, triggerComplete]);

  const fadeClass = `transition-all duration-300 ease-in-out ${
    fadeOut ? 'opacity-0 scale-95 pointer-events-none' : 'opacity-100'
  }`;

  return (
    <>
      {/* Welcome screen background gradient overlay */}
      <div className={`fixed inset-0 z-30 w-screen h-screen bg-surface ${fadeClass}`}>
        {/* Subtle primary radial gradient glow at the top */}
        <div
          className="absolute inset-0 bg-[radial-gradient(ellipse_at_top,_var(--tw-gradient-stops))] from-primary to-transparent opacity-15 pointer-events-none"
        />
      </div>
      <GenericModal
        isOpen={true}
        transparent={true}
        size="small"
        onClose={triggerComplete}
        closeOnOutsideClick={!isModelLoading}
        closeOnEscape={!isModelLoading}
        showHeader={false}
        showCloseButton={!isModelLoading}
        className={fadeClass}
        primaryButton={
          isModelLoading
            ? undefined
            : {
                text: t('continueLabel'),
                onClick: triggerComplete
              }
        }
      >
        <WelcomeModal loadingPanel={isModelLoading ? loadingPanel : null} />
      </GenericModal>
    </>
  );
};

const AppContent: React.FC = () => {
  // ---------------- State ----------------
  const [showWelcome, setShowWelcome] = React.useState<boolean>(() => !sessionStorage.getItem(WELCOME_DISMISSED_KEY));
  const [fadeOut, setFadeOut] = React.useState<boolean>(false);
  const [, setLangTick] = React.useState<number>(0);
  const dismissTimerRef = React.useRef<ReturnType<typeof setTimeout> | null>(null);

  React.useEffect(() => {
    return subscribeLang(() => setLangTick((n) => n + 1));
  }, []);

  React.useEffect(() => {
    return () => {
      if (dismissTimerRef.current) {
        clearTimeout(dismissTimerRef.current);
      }
    };
  }, []);

  // ---------------- Functions ----------------

  // Handle welcome modal completion
  const handleWelcomeComplete = React.useCallback(() => {
    if (dismissTimerRef.current) return;
    sessionStorage.setItem(WELCOME_DISMISSED_KEY, '1');
    setFadeOut(true);
    dismissTimerRef.current = setTimeout(() => {
      dismissTimerRef.current = null;
      setShowWelcome(false);
    }, 300); // 300ms matches the transition duration
  }, []);

  // ---------------- Render ----------------

  return (
    <AppContextProvider>
      <UIContextProvider suppressLoadingModal={showWelcome}>
        <App />
        {showWelcome && <StartupOverlay fadeOut={fadeOut} onComplete={handleWelcomeComplete} />}
      </UIContextProvider>
    </AppContextProvider>
  );
};

// Wrapper around the AppContent with relevant context providers
export const AppWrapper: React.FC = () => {
  // ---------------- Render ----------------

  return (
    <ThemeProvider>
      <AppRootProvider>
        <AppContent />
      </AppRootProvider>
    </ThemeProvider>
  );
};
