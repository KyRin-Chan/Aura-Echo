import React, { useEffect, useRef, useState } from 'react';
import type { LoadingPanelData, LoadingStepStatus } from '../../scripts/loadingPanel';

interface LoadingScreenProps {
  state: LoadingPanelData;
}

const StepStatusIcon: React.FC<{ status: LoadingStepStatus }> = ({ status }) => {
  if (status === 'done') {
    return (
      <svg
        viewBox="0 0 16 16"
        className="h-3.5 w-3.5 flex-shrink-0 text-primary/80"
        fill="none"
        aria-hidden="true"
      >
        <circle cx="8" cy="8" r="6" stroke="currentColor" strokeWidth="1.6" />
        <path
          d="M5.5 8.2L7.2 9.9L10.7 6.4"
          stroke="currentColor"
          strokeWidth="1.6"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </svg>
    );
  }

  if (status === 'active') {
    return (
      <svg
        viewBox="0 0 16 16"
        className="h-3.5 w-3.5 flex-shrink-0 text-primary"
        fill="none"
        aria-hidden="true"
      >
        <circle
          cx="8"
          cy="8"
          r="6"
          stroke="currentColor"
          strokeWidth="1.6"
          className="opacity-40 animate-pulse"
        />
        <circle cx="8" cy="8" r="2.75" fill="currentColor" />
      </svg>
    );
  }

  return (
    <svg
      viewBox="0 0 16 16"
      className="h-3.5 w-3.5 flex-shrink-0 text-outline-variant"
      fill="none"
      aria-hidden="true"
    >
      <circle cx="8" cy="8" r="6" stroke="currentColor" strokeWidth="1.5" />
    </svg>
  );
};

const useSmoothLoadingProgress = (
  overallProgress: number,
  smoothCeiling: number | undefined,
  smoothTauSec: number | undefined,
  stageKey: string,
): number => {
  const [displayProgress, setDisplayProgress] = useState(overallProgress);
  const displayRef = useRef(overallProgress);
  const lastCommittedRef = useRef(overallProgress);
  const stageStartRef = useRef(0);
  const previousStageKeyRef = useRef<string | null>(null);

  useEffect(() => {
    if (overallProgress <= 0 && smoothCeiling === undefined) {
      displayRef.current = 0;
      lastCommittedRef.current = 0;
      previousStageKeyRef.current = stageKey;
      setDisplayProgress(0);
      return;
    }

    if (previousStageKeyRef.current !== stageKey) {
      previousStageKeyRef.current = stageKey;
      stageStartRef.current = performance.now();
    }

    let frameId = 0;
    let previousFrameTime = performance.now();
    const hasSmoothCeiling = smoothCeiling !== undefined && smoothCeiling > overallProgress;
    const tau = smoothTauSec && smoothTauSec > 0 ? smoothTauSec : 6.0;

    const animate = (now: number) => {
      const elapsedSec = Math.max(0, now - stageStartRef.current) / 1000;
      const target = hasSmoothCeiling && smoothCeiling !== undefined
        ? Math.min(
            smoothCeiling,
            Math.max(
              overallProgress,
              overallProgress + (smoothCeiling - overallProgress) * (1 - Math.exp(-elapsedSec / tau)),
            ),
          )
        : overallProgress;
      const effectiveTarget = Math.max(displayRef.current, target);
      const dt = Math.max(0, now - previousFrameTime) / 1000;
      previousFrameTime = now;
      const alpha = 1 - Math.exp(-dt * 8);
      const distance = effectiveTarget - displayRef.current;
      displayRef.current = Math.abs(distance) < 0.02
        ? effectiveTarget
        : displayRef.current + distance * alpha;

      if (Math.abs(lastCommittedRef.current - displayRef.current) >= 0.02) {
        lastCommittedRef.current = displayRef.current;
        setDisplayProgress(displayRef.current);
      }

      if (!hasSmoothCeiling && Math.abs(displayRef.current - effectiveTarget) < 0.02) {
        if (Math.abs(lastCommittedRef.current - displayRef.current) >= 0.001) {
          lastCommittedRef.current = displayRef.current;
          setDisplayProgress(displayRef.current);
        }
        return;
      }
      frameId = requestAnimationFrame(animate);
    };

    frameId = requestAnimationFrame(animate);
    return () => cancelAnimationFrame(frameId);
  }, [overallProgress, smoothCeiling, smoothTauSec, stageKey]);

  return displayProgress;
};

export const LoadingProgressContent: React.FC<LoadingScreenProps> = ({ state }) => {
  const stageKey = `${state.title}|${state.subtitle}|${state.currentStageLabel}|${state.overallProgress}|${state.smoothCeiling ?? ''}`;
  const smoothProgress = useSmoothLoadingProgress(
    state.overallProgress,
    state.smoothCeiling,
    state.smoothTauSec,
    stageKey,
  );
  const clampedProgress = Math.max(0, Math.min(100, smoothProgress));
  const percent = Math.round(clampedProgress);
  const showCurrentStageLabel = Boolean(state.currentStageLabel) && !(
    state.steps.length === 1 && state.currentStageLabel === state.steps[0]?.label
  );

  return (
    <div className="flex flex-col w-full gap-4">
      <div className="flex items-center gap-3 w-full min-w-0">
        <div
          aria-hidden="true"
          className="h-6 w-6 flex-shrink-0 border-2 border-primary border-t-transparent rounded-full animate-spin"
        />
        <div className="min-w-0 flex-1">
          <p className="text-on-surface text-sm font-bold leading-tight">{state.title}</p>
          {state.subtitle && (
            <p className="text-on-surface-variant text-xs leading-4 truncate mt-0.5">
              {state.subtitle}
            </p>
          )}
        </div>
        <span className="text-sm font-semibold text-primary leading-none tabular-nums flex-shrink-0">
          {percent}%
        </span>
      </div>

      <div className="w-full flex flex-col gap-[7px]">
        {showCurrentStageLabel && (
          <span className="text-[11px] text-on-surface-variant leading-tight truncate">
            {state.currentStageLabel}
          </span>
        )}
        <div
          className="w-full overflow-hidden rounded-full"
          style={{
            height: 5,
            backgroundColor: 'var(--md-sys-color-surface-container-highest)',
          }}
          role="progressbar"
          aria-label={state.currentStageLabel}
          aria-valuenow={percent}
          aria-valuemin={0}
          aria-valuemax={100}
        >
          <div
            style={{
              height: '100%',
              width: `${clampedProgress.toFixed(2)}%`,
              borderRadius: 'var(--md-sys-shape-corner-full)',
              backgroundColor: 'var(--md-sys-color-primary)',
              boxShadow: '0 0 8px color-mix(in srgb, var(--md-sys-color-primary) 38%, transparent)',
            }}
          />
        </div>
      </div>

      {state.steps.length >= 2 && (
        <div
          className="w-full rounded-[10px] p-2.5 transition-[height] duration-300"
          style={{ backgroundColor: 'rgba(0, 0, 0, 0.22)' }}
        >
          <ol className="flex flex-col gap-1" aria-live="polite">
            {state.steps.map((step) => (
              <li
                key={step.id}
                className={`flex items-center justify-between gap-3 rounded-lg px-1.5 py-1.5 ${
                  step.status === 'active'
                    ? 'bg-white/[0.06]'
                    : step.status === 'done'
                      ? 'opacity-[0.45]'
                      : ''
                }`}
                aria-current={step.status === 'active' ? 'step' : undefined}
              >
                <div className="flex items-center gap-2 min-w-0">
                  <StepStatusIcon status={step.status} />
                  <span
                    className={`text-xs leading-tight truncate ${
                      step.status === 'active'
                        ? 'text-white font-semibold'
                        : 'text-on-surface-variant'
                    }`}
                  >
                    {step.label}
                  </span>
                </div>
                {step.status === 'active' && step.subProgress && (
                  <span className="rounded-full bg-white/[0.08] px-2 py-0.5 text-[10px] font-semibold text-primary leading-none tabular-nums flex-shrink-0">
                    {step.subProgress}
                  </span>
                )}
              </li>
            ))}
          </ol>
        </div>
      )}
    </div>
  );
};

const LoadingScreen: React.FC<LoadingScreenProps> = ({ state }) => {
  return (
    <div className="fixed inset-0 bg-scrim/40 backdrop-blur-sm flex justify-center items-center z-50 p-4 animate-fadeIn">
      <div
        className="bg-surface-container-high/95 p-5 rounded-2xl border shadow-[0_18px_48px_rgba(0,0,0,0.28)] backdrop-blur-md flex flex-col max-w-sm w-full"
        style={{ borderColor: 'rgba(255, 255, 255, 0.08)' }}
      >
        <LoadingProgressContent state={state} />
      </div>
    </div>
  );
};

export default LoadingScreen;
