import React, { JSX, useState, useRef, useEffect, useCallback } from 'react';
import { FontAwesomeIcon } from '@fortawesome/react-fontawesome';
import {
  faPlay,
  faPause,
  faStop,
  faRepeat,
  faUpload,
  faTrash,
  faFolderOpen,
  faFileAudio,
  faChevronUp,
  faChevronDown
} from '@fortawesome/free-solid-svg-icons';
import { AUDIO_KEYS, CSS_CLASSES } from '../../styles/constants';
import { ClientState } from '@dannadori/voice-changer-client-js';
import { useUIContext } from '../../context/UIContext';
import { t } from '../../locales';

interface ServerIOProps {
  appState: ClientState;
}

interface ServerTestAudioStatus {
  success?: boolean;
  loaded?: boolean;
  filename?: string;
  duration?: number;
  position?: number;
  sample_rate?: number;
  is_playing?: boolean;
  loop?: boolean;
  error?: string;
}

function ServerIO({ appState }: ServerIOProps): JSX.Element {
  // ---------------- States ----------------
  const {
    isConverting,
    setIsConverting,
    showError,
    audioInputForGUI,
    audioOutputForGUI
  } = useUIContext();

  const isServerMode = appState.serverSetting.serverSetting.enableServerAudio === 1;

  const [isCollapsed, setIsCollapsed] = useState(false);
  const [filename, setFilename] = useState<string>('');
  const [duration, setDuration] = useState<number>(0);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [isLooping, setIsLooping] = useState<boolean>(true);
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [isDragging, setIsDragging] = useState<boolean>(false);

  // ---------------- Refs ----------------
  const fileInputRef = useRef<HTMLInputElement>(null);
  const isSeekingRef = useRef<boolean>(false);
  const prevIsConvertingRef = useRef<boolean>(isConverting);
  const prevIsServerModeRef = useRef<boolean>(isServerMode);

  // Client-mode WebAudio routing refs
  const clientAudioRef = useRef<HTMLAudioElement>(null);
  const clientObjectUrlRef = useRef<string | null>(null);
  const clientAudioCtxRef = useRef<AudioContext | null>(null);
  const clientMediaSourceRef = useRef<MediaElementAudioSourceNode | null>(null);
  const clientStreamDestRef = useRef<MediaStreamAudioDestinationNode | null>(null);
  const clientPlayingRef = useRef<boolean>(false);
  const savedClientInputRef = useRef<string | null>(null);

  // ---------------- Helpers ----------------

  const formatTime = (time: number): string => {
    if (!isFinite(time) || isNaN(time) || time < 0) return '0:00';
    const minutes = Math.floor(time / 60);
    const seconds = Math.floor(time % 60);
    return `${minutes}:${seconds.toString().padStart(2, '0')}`;
  };

  const restoreClientMicInput = useCallback(() => {
    if (!clientPlayingRef.current) return;
    clientPlayingRef.current = false;
    const restoreTarget = savedClientInputRef.current ?? audioInputForGUI;
    savedClientInputRef.current = null;
    appState.setVoiceChangerClientSetting((prev) => ({
      ...prev,
      audioInput: restoreTarget
    }));
  }, [appState, audioInputForGUI]);

  const stopClientAudioPlayback = useCallback(
    (resetPosition: boolean) => {
      const audioEl = clientAudioRef.current;
      if (audioEl) {
        audioEl.pause();
        if (resetPosition) {
          audioEl.currentTime = 0;
          setCurrentTime(0);
        }
      }
      setIsPlaying(false);
      restoreClientMicInput();
    },
    [restoreClientMicInput]
  );

  const postServerControl = useCallback(
    async (payload: { action: string; position?: number; loop?: boolean }): Promise<ServerTestAudioStatus | null> => {
      try {
        const res = await fetch('/test_audio/control', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload)
        });
        const data: ServerTestAudioStatus = await res.json();
        return data;
      } catch (err) {
        console.error('Error controlling server test audio:', err);
        return null;
      }
    },
    []
  );

  const applyServerStatus = useCallback((data: ServerTestAudioStatus) => {
    if (!data) return;
    if (data.loaded) {
      setFilename(data.filename || '');
      setDuration(typeof data.duration === 'number' ? data.duration : 0);
      if (!isSeekingRef.current && typeof data.position === 'number') {
        setCurrentTime(data.position);
      }
      setIsPlaying(Boolean(data.is_playing));
      if (typeof data.loop === 'boolean') {
        setIsLooping(data.loop);
      }
    } else {
      setFilename('');
      setDuration(0);
      setCurrentTime(0);
      setIsPlaying(false);
    }
  }, []);

  // ---------------- Effects ----------------

  // Hydrate server audition status when entering Server Mode, and clean up on mode switch
  useEffect(() => {
    const modeChanged = prevIsServerModeRef.current !== isServerMode;
    prevIsServerModeRef.current = isServerMode;

    if (modeChanged) {
      if (isServerMode) {
        // Switched from Client -> Server: stop any active client audition
        stopClientAudioPlayback(true);
        if (clientObjectUrlRef.current) {
          URL.revokeObjectURL(clientObjectUrlRef.current);
          clientObjectUrlRef.current = null;
        }
        if (clientAudioRef.current) {
          clientAudioRef.current.removeAttribute('src');
          clientAudioRef.current.load();
        }
        setFilename('');
        setDuration(0);
        setCurrentTime(0);
        setIsPlaying(false);
      } else {
        // Switched from Server -> Client: stop server audition
        postServerControl({ action: 'stop' });
        setFilename('');
        setDuration(0);
        setCurrentTime(0);
        setIsPlaying(false);
      }
    }

    if (isServerMode) {
      let cancelled = false;
      fetch('/test_audio/status', { cache: 'no-store' })
        .then((res) => res.json())
        .then((data: ServerTestAudioStatus) => {
          if (!cancelled && data?.success) {
            applyServerStatus(data);
          }
        })
        .catch(() => {});
      return () => {
        cancelled = true;
      };
    }
  }, [isServerMode, applyServerStatus, postServerControl, stopClientAudioPlayback]);

  // Stop audition playback automatically when conversion stops (e.g. user clicks Stop in BottomBar)
  useEffect(() => {
    const wasConverting = prevIsConvertingRef.current;
    prevIsConvertingRef.current = isConverting;

    if (wasConverting && !isConverting && isPlaying) {
      if (isServerMode) {
        postServerControl({ action: 'stop' }).then((data) => {
          if (data?.success) applyServerStatus(data);
          else {
            setIsPlaying(false);
            setCurrentTime(0);
          }
        });
      } else {
        stopClientAudioPlayback(true);
      }
    }
  }, [isConverting, isPlaying, isServerMode, postServerControl, applyServerStatus, stopClientAudioPlayback]);

  // Poll playback progress in Server Mode while playing
  useEffect(() => {
    if (!isServerMode || !isPlaying) return;

    const interval = setInterval(async () => {
      try {
        const res = await fetch('/test_audio/status', { cache: 'no-store' });
        const data: ServerTestAudioStatus = await res.json();
        if (data?.success) {
          if (!isSeekingRef.current && typeof data.position === 'number') {
            setCurrentTime(data.position);
          }
          if (typeof data.duration === 'number') {
            setDuration(data.duration);
          }
          if (!data.is_playing) {
            setIsPlaying(false);
            if (typeof data.position === 'number') {
              setCurrentTime(data.position);
            }
          }
        }
      } catch {
        // Ignore transient polling failures
      }
    }, 200);

    return () => clearInterval(interval);
  }, [isServerMode, isPlaying]);

  // Attach Client Mode <audio> element event listeners
  useEffect(() => {
    const audioEl = clientAudioRef.current;
    if (!audioEl) return;

    const handleLoadedMetadata = () => {
      if (audioEl.duration && isFinite(audioEl.duration)) {
        setDuration(audioEl.duration);
      }
    };

    const handleTimeUpdate = () => {
      if (!isSeekingRef.current && isFinite(audioEl.currentTime)) {
        setCurrentTime(audioEl.currentTime);
      }
    };

    const handleEnded = () => {
      if (!audioEl.loop) {
        setIsPlaying(false);
        setCurrentTime(0);
        audioEl.currentTime = 0;
        restoreClientMicInput();
      }
    };

    audioEl.addEventListener('loadedmetadata', handleLoadedMetadata);
    audioEl.addEventListener('timeupdate', handleTimeUpdate);
    audioEl.addEventListener('ended', handleEnded);

    return () => {
      audioEl.removeEventListener('loadedmetadata', handleLoadedMetadata);
      audioEl.removeEventListener('timeupdate', handleTimeUpdate);
      audioEl.removeEventListener('ended', handleEnded);
    };
  }, [restoreClientMicInput]);

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (clientPlayingRef.current) {
        const restoreTarget = savedClientInputRef.current ?? audioInputForGUI;
        appState.setVoiceChangerClientSetting((prev) => ({
          ...prev,
          audioInput: restoreTarget
        }));
      }
      if (clientObjectUrlRef.current) {
        URL.revokeObjectURL(clientObjectUrlRef.current);
        clientObjectUrlRef.current = null;
      }
      if (clientAudioCtxRef.current && clientAudioCtxRef.current.state !== 'closed') {
        clientAudioCtxRef.current.close().catch(() => {});
        clientAudioCtxRef.current = null;
      }
    };
  }, []);

  // ---------------- File Handling ----------------

  const handleFileSelected = async (file: File) => {
    if (!file) return;

    if (isServerMode) {
      setIsUploading(true);
      try {
        const formData = new FormData();
        formData.append('file', file);
        const res = await fetch('/test_audio/upload', {
          method: 'POST',
          body: formData
        });
        const data: ServerTestAudioStatus = await res.json();
        if (!res.ok || !data?.success) {
          showError(data?.error || t('auditionUploadFailed'), 'Error');
          return;
        }
        applyServerStatus(data);
        await postServerControl({ action: 'loop', loop: isLooping });
      } catch (err) {
        console.error('Error uploading audition audio:', err);
        showError(t('auditionUploadFailed'), 'Error');
      } finally {
        setIsUploading(false);
      }
    } else {
      stopClientAudioPlayback(true);
      if (clientObjectUrlRef.current) {
        URL.revokeObjectURL(clientObjectUrlRef.current);
        clientObjectUrlRef.current = null;
      }
      const url = URL.createObjectURL(file);
      clientObjectUrlRef.current = url;
      const audioEl = clientAudioRef.current;
      if (audioEl) {
        audioEl.src = url;
        audioEl.loop = isLooping;
        audioEl.currentTime = 0;
        audioEl.load();
      }
      setFilename(file.name);
      setDuration(0);
      setCurrentTime(0);
      setIsPlaying(false);
    }
  };

  const handleInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      handleFileSelected(file);
    }
    e.target.value = '';
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      handleFileSelected(file);
    }
  };

  const handleDragOver = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    if (!isDragging) setIsDragging(true);
  };

  const handleDragLeave = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDragging(false);
  };

  // ---------------- Playback Controls ----------------

  const handlePlay = async () => {
    if (!filename || isUploading) return;

    if (isServerMode) {
      if (!isConverting) {
        if (appState.serverSetting.serverSetting.modelSlotIndex === -1) {
          showError(t('selectModelFirst'), 'Warning');
          return;
        }
        if (
          !appState.serverSetting.serverSetting.serverAudioInputDevices.find(
            (device) => device.index === appState.serverSetting.serverSetting.serverInputDeviceId
          )
        ) {
          showError(t('selectAudioInputFirst'), 'Warning');
          return;
        }
        if (
          !appState.serverSetting.serverSetting.serverAudioOutputDevices.find(
            (device) => device.index === appState.serverSetting.serverSetting.serverOutputDeviceId
          )
        ) {
          showError(t('selectAudioOutputFirst'), 'Warning');
          return;
        }

        setIsConverting(true);
        try {
          await appState.serverSetting.updateServerSettings({
            ...appState.serverSetting.serverSetting,
            serverAudioStated: 1
          });
        } catch (err) {
          console.error('Failed to start server audio for audition:', err);
          setIsConverting(false);
          return;
        }
      }

      const data = await postServerControl({ action: 'play' });
      if (data?.success) {
        applyServerStatus(data);
      }
    } else {
      const audioEl = clientAudioRef.current;
      if (!audioEl) return;

      if (!isConverting) {
        if (appState.serverSetting.serverSetting.modelSlotIndex === -1) {
          showError(t('selectModelFirst'), 'Warning');
          return;
        }
        if (audioOutputForGUI === 'none') {
          showError(t('selectAudioOutputFirst'), 'Warning');
          return;
        }
      }

      try {
        if (!clientAudioCtxRef.current || clientAudioCtxRef.current.state === 'closed') {
          clientAudioCtxRef.current = new AudioContext();
        }
        const ctx = clientAudioCtxRef.current;
        if (ctx.state === 'suspended') {
          await ctx.resume();
        }

        if (!clientMediaSourceRef.current) {
          clientMediaSourceRef.current = ctx.createMediaElementSource(audioEl);
        }
        if (clientStreamDestRef.current) {
          try {
            clientMediaSourceRef.current.disconnect(clientStreamDestRef.current);
          } catch {
            // Ignore if already disconnected
          }
        }
        const dest = ctx.createMediaStreamDestination();
        clientStreamDestRef.current = dest;
        clientMediaSourceRef.current.connect(dest);

        if (!clientPlayingRef.current) {
          const curInput = appState.setting.voiceChangerClientSetting.audioInput;
          savedClientInputRef.current = typeof curInput === 'string' ? curInput : audioInputForGUI;
        }
        clientPlayingRef.current = true;

        appState.setVoiceChangerClientSetting((prev) => ({
          ...prev,
          audioInput: dest.stream
        }));

        if (!isConverting) {
          [
            AUDIO_KEYS.AUDIO_ELEMENT_FOR_PLAY_RESULT,
            AUDIO_KEYS.AUDIO_ELEMENT_FOR_PLAY_MONITOR
          ].forEach((elemId) => {
            const el = document.getElementById(elemId) as HTMLAudioElement | null;
            if (el && el.srcObject && el.paused) {
              el.play().catch(() => {});
            }
          });
          // Yield briefly so useClientSetting commits the updated stream before start()
          await new Promise<void>((resolve) => setTimeout(resolve, 20));
          setIsConverting(true);
          try {
            await appState.start();
          } catch (err) {
            console.error('Failed to start client voice changer for audition:', err);
            setIsConverting(false);
            restoreClientMicInput();
            return;
          }
        }

        audioEl.loop = isLooping;
        await audioEl.play();
        setIsPlaying(true);
      } catch (err) {
        console.error('Error playing client audition audio:', err);
        setIsPlaying(false);
        restoreClientMicInput();
      }
    }
  };

  const handlePause = async () => {
    if (isServerMode) {
      const data = await postServerControl({ action: 'pause' });
      if (data?.success) {
        applyServerStatus(data);
      } else {
        setIsPlaying(false);
      }
    } else {
      stopClientAudioPlayback(false);
    }
  };

  const handleStop = async () => {
    if (isServerMode) {
      const data = await postServerControl({ action: 'stop' });
      if (data?.success) {
        applyServerStatus(data);
      } else {
        setIsPlaying(false);
        setCurrentTime(0);
      }
    } else {
      stopClientAudioPlayback(true);
    }
  };

  const handleTogglePlayPause = () => {
    if (isPlaying) {
      handlePause();
    } else {
      handlePlay();
    }
  };

  const handleToggleLoop = async () => {
    const nextLoop = !isLooping;
    setIsLooping(nextLoop);
    if (isServerMode) {
      const data = await postServerControl({ action: 'loop', loop: nextLoop });
      if (data?.success) {
        applyServerStatus(data);
      }
    } else if (clientAudioRef.current) {
      clientAudioRef.current.loop = nextLoop;
    }
  };

  const handleClear = async () => {
    if (isServerMode) {
      await postServerControl({ action: 'clear' });
    } else {
      stopClientAudioPlayback(true);
      if (clientObjectUrlRef.current) {
        URL.revokeObjectURL(clientObjectUrlRef.current);
        clientObjectUrlRef.current = null;
      }
      if (clientAudioRef.current) {
        clientAudioRef.current.removeAttribute('src');
        clientAudioRef.current.load();
      }
    }
    setFilename('');
    setDuration(0);
    setCurrentTime(0);
    setIsPlaying(false);
  };

  const handleSeekChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (!duration || !isFinite(duration)) return;
    const newTime = (parseFloat(e.target.value) / 100) * duration;
    if (isFinite(newTime)) {
      setCurrentTime(newTime);
    }
  };

  const commitSeek = async (valuePercent: number) => {
    isSeekingRef.current = false;
    if (!duration || !isFinite(duration)) return;
    const targetTime = Math.max(0, Math.min((valuePercent / 100) * duration, duration));
    setCurrentTime(targetTime);
    if (isServerMode) {
      const data = await postServerControl({ action: 'seek', position: targetTime });
      if (data?.success) {
        applyServerStatus(data);
      }
    } else if (clientAudioRef.current) {
      clientAudioRef.current.currentTime = targetTime;
    }
  };

  // ---------------- Render ----------------

  const progressPercentage =
    duration > 0 && isFinite(duration) && isFinite(currentTime)
      ? Math.max(0, Math.min(100, (currentTime / duration) * 100))
      : 0;

  return (
    <div className="mt-4 pt-4 border-t border-outline-variant">
      <input
        ref={fileInputRef}
        type="file"
        accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a"
        onChange={handleInputChange}
        className="hidden"
      />
      <audio ref={clientAudioRef} preload="metadata" controls={false} className="hidden" />

      <div className="flex justify-between items-center mb-3">
        <h5 className="text-md font-semibold text-on-surface">
          <FontAwesomeIcon icon={faFileAudio} className="mr-2 text-primary" />
          {t('serverIoAnalyzerLabel')}
        </h5>
        <button
          onClick={() => setIsCollapsed(!isCollapsed)}
          className={CSS_CLASSES.iconButton}
          title={isCollapsed ? t('expandLabel') : t('collapseLabel')}
        >
          <FontAwesomeIcon icon={isCollapsed ? faChevronDown : faChevronUp} className="h-4 w-4" />
        </button>
      </div>

      {!isCollapsed && (
        <div
          onDrop={handleDrop}
          onDragOver={handleDragOver}
          onDragLeave={handleDragLeave}
          className={`space-y-3 bg-surface-container/60 p-3 rounded-lg border transition-colors ${
            isDragging
              ? 'border-primary bg-primary/5'
              : 'border-outline-variant/50'
          }`}
        >
          {!filename ? (
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={isUploading}
              className="w-full py-5 px-4 border-2 border-dashed border-outline-variant/70 hover:border-primary/70 rounded-xl flex flex-col items-center justify-center gap-2 text-on-surface-variant hover:text-on-surface transition-colors cursor-pointer disabled:opacity-60 disabled:cursor-wait"
            >
              {isUploading ? (
                <div className="w-5 h-5 border-2 border-primary border-t-transparent rounded-full animate-spin" />
              ) : (
                <FontAwesomeIcon icon={faUpload} className="text-lg text-primary" />
              )}
              <span className="text-xs font-medium">
                {isUploading ? t('auditionUploading') : t('auditionSelectFileHint')}
              </span>
            </button>
          ) : (
            <div className="bg-surface-container-low border border-outline-variant rounded-xl p-3.5 space-y-3">
              {/* File Info & Actions */}
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2 min-w-0">
                  <FontAwesomeIcon icon={faFileAudio} className="text-sm text-primary flex-shrink-0" />
                  <span className="text-xs font-semibold text-on-surface truncate" title={filename}>
                    {filename}
                  </span>
                </div>
                <div className="flex items-center gap-1 flex-shrink-0">
                  <button
                    type="button"
                    onClick={() => fileInputRef.current?.click()}
                    disabled={isUploading}
                    className={`${CSS_CLASSES.iconButton} px-2 py-1 text-xs flex items-center gap-1 rounded-full`}
                    title={t('auditionReplaceFile')}
                  >
                    <FontAwesomeIcon icon={faFolderOpen} className="text-xs" />
                    <span className="hidden sm:inline">{t('auditionReplaceFile')}</span>
                  </button>
                  <button
                    type="button"
                    onClick={handleClear}
                    disabled={isUploading}
                    className={`${CSS_CLASSES.iconButton} p-1.5 rounded-full text-on-surface-variant hover:text-error`}
                    title={t('auditionClearFile')}
                  >
                    <FontAwesomeIcon icon={faTrash} className="text-xs" />
                  </button>
                </div>
              </div>

              {/* Player Controls */}
              <div className="flex items-center gap-2.5">
                {/* Play / Pause */}
                <button
                  type="button"
                  onClick={handleTogglePlayPause}
                  disabled={isUploading}
                  title={isPlaying ? t('auditionPause') : t('auditionPlay')}
                  className="flex-shrink-0 w-9 h-9 flex items-center justify-center bg-primary hover:bg-primary/90 hover:shadow-elevation-1 disabled:bg-surface-container-highest text-on-primary rounded-full transition-all duration-150 active:scale-95"
                >
                  {isUploading ? (
                    <div className="w-4 h-4 border-2 border-on-primary border-t-transparent rounded-full animate-spin" />
                  ) : (
                    <FontAwesomeIcon icon={isPlaying ? faPause : faPlay} className="text-xs" />
                  )}
                </button>

                {/* Stop */}
                <button
                  type="button"
                  onClick={handleStop}
                  disabled={isUploading || (!isPlaying && currentTime === 0)}
                  title={t('auditionStop')}
                  className="flex-shrink-0 w-8 h-8 flex items-center justify-center bg-surface-container-highest hover:bg-surface-variant text-on-surface disabled:opacity-40 disabled:cursor-not-allowed rounded-full transition-all duration-150 active:scale-95"
                >
                  <FontAwesomeIcon icon={faStop} className="text-xs" />
                </button>

                {/* Progress Bar */}
                <div className="flex-1 min-w-0">
                  <div className="flex justify-between text-[10px] text-on-surface-variant font-semibold mb-1">
                    <span className="tabular-nums">{formatTime(currentTime)}</span>
                    <span className="tabular-nums">{formatTime(duration)}</span>
                  </div>
                  <input
                    type="range"
                    min="0"
                    max="100"
                    step="0.1"
                    value={progressPercentage}
                    onMouseDown={() => {
                      isSeekingRef.current = true;
                    }}
                    onTouchStart={() => {
                      isSeekingRef.current = true;
                    }}
                    onChange={handleSeekChange}
                    onMouseUp={(e) => commitSeek(parseFloat((e.target as HTMLInputElement).value))}
                    onTouchEnd={(e) => commitSeek(parseFloat((e.target as HTMLInputElement).value))}
                    onKeyUp={(e) => commitSeek(parseFloat((e.target as HTMLInputElement).value))}
                    disabled={!duration || !isFinite(duration)}
                    className="w-full h-1.5 rounded-lg appearance-none cursor-pointer accent-primary disabled:opacity-50 disabled:cursor-not-allowed"
                    style={{
                      background: `linear-gradient(to right, var(--md-sys-color-primary) 0%, var(--md-sys-color-primary) ${progressPercentage}%, var(--md-sys-color-surface-container-highest) ${progressPercentage}%, var(--md-sys-color-surface-container-highest) 100%)`
                    }}
                  />
                </div>

                {/* Loop Toggle */}
                <button
                  type="button"
                  onClick={handleToggleLoop}
                  title={t('auditionLoop')}
                  aria-pressed={isLooping}
                  className={`flex-shrink-0 px-2.5 py-1.5 rounded-full text-xs font-medium flex items-center gap-1.5 transition-all duration-150 ${
                    isLooping
                      ? 'bg-primary/15 text-primary border border-primary/40'
                      : 'bg-surface-container-highest text-on-surface-variant border border-outline-variant/40 hover:text-on-surface'
                  }`}
                >
                  <FontAwesomeIcon icon={faRepeat} className="text-xs" />
                  <span className="hidden sm:inline">{t('auditionLoop')}</span>
                </button>
              </div>

              {/* Active Audition Hint */}
              {isPlaying && (
                <div className="flex items-center text-primary pt-0.5">
                  <div className="w-2 h-2 bg-primary rounded-full animate-pulse mr-2 flex-shrink-0" />
                  <span className="text-[11px] font-medium">{t('auditionPlayingHint')}</span>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default ServerIO;
