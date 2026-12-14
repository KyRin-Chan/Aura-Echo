import React, { createContext, ReactNode, useContext, useState, useRef, useCallback, useEffect } from 'react';
import LoadingScreen from '../components/Modals/LoadingScreen';
import ErrorNotifications from '../components/Modals/ErrorNotifications';
import { useAppState } from './AppContext';
import { useModelLoadingProgress } from '../scripts/useModelLoadingProgress';
import { completeLoadingPanel, createLoadingPanelForTask, createLoadingPanelFromProgress } from '../scripts/loadingPanel';
import type { LoadingPanelData } from '../scripts/loadingPanel';

type ErrorType = 'Error' | 'Warning' | 'Confirm';

interface UIError {
  id: number;
  message: string;
  type: ErrorType;
}

export interface UIContextType {
  startLoading: (message?: string) => void;
  stopLoading: () => void;
  showError: (message: string, type?: ErrorType | string) => void;
  setIsConverting: (isConverting: boolean) => void;
  isConverting: boolean;
  isLoading: boolean;

  assetVersion: number;
  bumpAssetVersion: (modelId?: string) => void;
  modelAssetVersions: Record<string, number>;

  reloadDeviceInfo: () => Promise<void>;
  inputAudioDeviceInfo: MediaDeviceInfo[];
  outputAudioDeviceInfo: MediaDeviceInfo[];
  audioInputForGUI: string;
  audioOutputForGUI: string;
  audioMonitorForGUI: string;
  audioOutputForAnalyzer: string;
  setAudioInputForGUI: (audioInputForGUI: string) => void;
  setAudioOutputForGUI: (audioOutputForGUI: string) => void;
  setAudioMonitorForGUI: (audioMonitorForGUI: string) => void;
  setAudioOutputForAnalyzer: (audioOutputForAnalyzer: string) => void;
}

// Create context
const UIContext = createContext<UIContextType | undefined>(undefined);
const LoadingPanelContext = createContext<LoadingPanelData | null>(null);

// Create hook
export const useUIContext = (): UIContextType => {
  const context = useContext(UIContext);
  if (!context) {
    throw new Error('useUIContext must be used within a UIContextProvider');
  }
  return context;
};

export const useLoadingPanel = (): LoadingPanelData | null => useContext(LoadingPanelContext);

// Create provider
export const UIContextProvider: React.FC<{ children: ReactNode; suppressLoadingModal?: boolean }> = ({
  children,
  suppressLoadingModal = false,
}) => {
  // ---------------- States ----------------
  const appState = useAppState();

  const [isLoading, setIsLoading] = useState(false);
  const [isConverting, setIsConverting] = useState<boolean>(false);
  const [loadingPanel, setLoadingPanel] = useState<LoadingPanelData | null>(null);
  const [assetVersion, setAssetVersion] = useState<number>(() => Date.now());
  const [modelAssetVersions, setModelAssetVersions] = useState<Record<string, number>>({});
  const [inputAudioDeviceInfo, setInputAudioDeviceInfo] = useState<MediaDeviceInfo[]>([]);
  const [outputAudioDeviceInfo, setOutputAudioDeviceInfo] = useState<MediaDeviceInfo[]>([]);
  const [audioOutputForAnalyzer, setAudioOutputForAnalyzer] = useState<string>("none");
  const [audioInputForGUI, setAudioInputForGUI] = useState<string>("none");
  const [audioOutputForGUI, setAudioOutputForGUI] = useState<string>("none");
  const [audioMonitorForGUI, setAudioMonitorForGUI] = useState<string>("none");

  const isLoadingRef = useRef(false);
  const loadingSourceRef = useRef<'manual' | 'progress' | null>(null);
  const loadingCompletionTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [errors, setErrors] = useState<UIError[]>([]);
  const idRef = useRef(0);
  const errorTimersRef = useRef<Map<number, ReturnType<typeof setTimeout>>>(new Map());

  // ---------------- Functions ----------------

  // Start loading screen
  const startLoading = useCallback((message?: string) => {
    if (loadingCompletionTimerRef.current) {
      clearTimeout(loadingCompletionTimerRef.current);
      loadingCompletionTimerRef.current = null;
    }
    loadingSourceRef.current = 'manual';
    isLoadingRef.current = true;
    setLoadingPanel(createLoadingPanelForTask(message));
    setIsLoading(true);
  }, []);

  // Stop loading screen
  const stopLoading = useCallback(() => {
    if (loadingCompletionTimerRef.current) {
      clearTimeout(loadingCompletionTimerRef.current);
      loadingCompletionTimerRef.current = null;
    }
    loadingSourceRef.current = null;
    isLoadingRef.current = false;
    setIsLoading(false);
    setLoadingPanel(null);
  }, []);

  const bumpAssetVersion = useCallback((modelId?: string) => {
    if (modelId) {
      setModelAssetVersions((prev) => ({ ...prev, [modelId]: Date.now() }));
      return;
    }
    setAssetVersion(Date.now());
  }, []);

  // Normalize notification type from legacy or localized strings
  const normalizeErrorType = (rawType?: ErrorType | string): ErrorType => {
    if (!rawType) return 'Error';
    const lower = rawType.trim().toLowerCase();
    if (lower === 'confirm' || rawType === '确认' || rawType === '成功' || rawType === '確認') {
      return 'Confirm';
    }
    if (lower === 'warning' || rawType === '警告' || rawType === '提示') {
      return 'Warning';
    }
    return 'Error';
  };

  // Show error toast (top right)
  const showError = useCallback((message: string, type: ErrorType | string = 'Error') => {
    const normalizedType = normalizeErrorType(type);
    idRef.current += 1;
    const id = idRef.current;
    setErrors(prev => [...prev, { id, message, type: normalizedType }]);
    const timer = setTimeout(() => {
      errorTimersRef.current.delete(id);
      setErrors(prev => prev.filter(err => err.id !== id));
    }, 5000);
    errorTimersRef.current.set(id, timer);
  }, []);

  // Remove error toast
  const removeError = useCallback((id: number) => {
    const timer = errorTimersRef.current.get(id);
    if (timer) {
      clearTimeout(timer);
      errorTimersRef.current.delete(id);
    }
    setErrors(prev => prev.filter(err => err.id !== id));
  }, []);

  useEffect(() => () => {
    errorTimersRef.current.forEach((timer) => clearTimeout(timer));
    errorTimersRef.current.clear();
  }, []);

  // Check if device is available
  const checkDeviceAvailable = useRef<boolean>(false);

  // Reload device list
  const _reloadDeviceInfo = async () => {
    // Check if device is available
    if (checkDeviceAvailable.current == false) {
      try {
        const ms = await navigator.mediaDevices.getUserMedia({ video: false, audio: true });
        ms.getTracks().forEach((x) => {
          x.stop();
        });
        checkDeviceAvailable.current = true;
      } catch (e) {
        console.warn("Enumerate device error:", e);
      }
    }

    // Enumerate devices
    const mediaDeviceInfos = await navigator.mediaDevices.enumerateDevices();

    // Get audio input devices
    const audioInputs = mediaDeviceInfos.filter((x) => {
      return x.kind == "audioinput";
    });

    // Get audio output devices
    const audioOutputs = mediaDeviceInfos.filter((x) => {
      return x.kind == "audiooutput";
    });

    return [audioInputs, audioOutputs];
  };

  // Reload device list and update state
  const reloadDeviceInfo = useCallback(async () => {
    const audioInfo = await _reloadDeviceInfo();
    setInputAudioDeviceInfo(audioInfo[0]);
    setOutputAudioDeviceInfo(audioInfo[1]);
  }, []);

  // ---------------- Hooks ----------------

  // Subscribe to model loading progress events
  const protocol = (appState.setting?.workletNodeSetting?.protocol ?? 'sio') as 'sio' | 'ws' | 'rest';
  const serverUrl = appState.setting?.workletNodeSetting?.serverUrl ?? '';
  const activeModelId = appState.serverSetting?.serverSetting?.activeModelId;
  const activeModelSubtitle = appState.serverSetting?.serverSetting?.modelSlots?.find(
    (slot) => slot.modelId === activeModelId,
  )?.name ?? '';
  useModelLoadingProgress({
    protocol,
    serverUrl,
    onProgress: (progress) => {
      if (!progress) return;
      if (progress.total <= 0) {
        // Warmup completion is sent as an empty progress event. Keep the final
        // frame visible briefly, then dismiss panels opened by progress alone.
        setLoadingPanel((previous) => completeLoadingPanel(previous));
        if (isLoadingRef.current && loadingSourceRef.current === 'progress') {
          if (loadingCompletionTimerRef.current) {
            clearTimeout(loadingCompletionTimerRef.current);
          }
          loadingCompletionTimerRef.current = setTimeout(() => stopLoading(), 500);
        }
        return;
      }
      if (!isLoadingRef.current) {
        loadingSourceRef.current = 'progress';
        isLoadingRef.current = true;
        setIsLoading(true);
      }
      if (loadingCompletionTimerRef.current) {
        clearTimeout(loadingCompletionTimerRef.current);
        loadingCompletionTimerRef.current = null;
      }
      setLoadingPanel((previous) =>
        createLoadingPanelFromProgress(progress, previous, activeModelSubtitle),
      );
    },
  });

  // Check if server is running (needed if page is reloaded and servermode still enabled)
  useEffect(() => {
    if (appState.serverSetting.serverSetting.enableServerAudio == 1) {
      setIsConverting(appState.serverSetting.serverSetting.serverAudioStated == 1);
    }
  }, [
    appState.serverSetting.serverSetting.enableServerAudio,
    appState.serverSetting.serverSetting.serverAudioStated,
  ]);

  // Enumerate devices on mount and listen to native devicechange events
  useEffect(() => {
    let isMounted = true;

    const refreshDevices = async () => {
      if (!navigator.mediaDevices?.enumerateDevices) return;
      try {
        const audioInfo = await _reloadDeviceInfo();
        if (!isMounted) return;

        setInputAudioDeviceInfo((prev) => {
          const prevIds = prev.map((d) => `${d.deviceId}:${d.label}`).join('|');
          const nextIds = audioInfo[0].map((d) => `${d.deviceId}:${d.label}`).join('|');
          return prevIds === nextIds ? prev : audioInfo[0];
        });

        setOutputAudioDeviceInfo((prev) => {
          const prevIds = prev.map((d) => `${d.deviceId}:${d.label}`).join('|');
          const nextIds = audioInfo[1].map((d) => `${d.deviceId}:${d.label}`).join('|');
          return prevIds === nextIds ? prev : audioInfo[1];
        });
      } catch (err) {
        console.error("An error occurred during enumeration of devices:", err);
      }
    };

    refreshDevices();

    const mediaDevices = navigator.mediaDevices;
    if (mediaDevices?.addEventListener) {
      mediaDevices.addEventListener('devicechange', refreshDevices);
    }

    return () => {
      isMounted = false;
      if (mediaDevices?.removeEventListener) {
        mediaDevices.removeEventListener('devicechange', refreshDevices);
      }
    };
  }, []);

  // ---------------- Render ----------------

  const value = React.useMemo<UIContextType>(() => ({
    startLoading,
    stopLoading,
    showError,
    setIsConverting,
    isConverting,
    isLoading,
    assetVersion,
    modelAssetVersions,
    bumpAssetVersion,
    reloadDeviceInfo,
    inputAudioDeviceInfo,
    outputAudioDeviceInfo,
    audioInputForGUI,
    audioOutputForGUI,
    audioMonitorForGUI,
    audioOutputForAnalyzer,
    setAudioInputForGUI,
    setAudioOutputForGUI,
    setAudioMonitorForGUI,
    setAudioOutputForAnalyzer,
  }), [
    startLoading,
    stopLoading,
    showError,
    setIsConverting,
    isConverting,
    isLoading,
    assetVersion,
    modelAssetVersions,
    bumpAssetVersion,
    reloadDeviceInfo,
    inputAudioDeviceInfo,
    outputAudioDeviceInfo,
    audioInputForGUI,
    audioOutputForGUI,
    audioMonitorForGUI,
    audioOutputForAnalyzer,
    setAudioInputForGUI,
    setAudioOutputForGUI,
    setAudioMonitorForGUI,
    setAudioOutputForAnalyzer,
  ]);

  return (
    <LoadingPanelContext.Provider value={loadingPanel}>
      <UIContext.Provider value={value}>
        {children}
        {!suppressLoadingModal && isLoading && loadingPanel && <LoadingScreen state={loadingPanel} />}
        <ErrorNotifications errors={errors} removeError={removeError} />
      </UIContext.Provider>
    </LoadingPanelContext.Provider>
  );
};
