import React from 'react';
import type { LoadingPanelData } from '../../scripts/loadingPanel';

interface LoadingScreenProps {
  state: LoadingPanelData;
}

export const LoadingProgressContent: React.FC<LoadingScreenProps> = ({ state }) => {
  const percent = Math.max(0, Math.min(100, Math.round(state.overallProgress)));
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
              width: `${percent}%`,
              borderRadius: 'var(--md-sys-shape-corner-full)',
              backgroundColor: 'var(--md-sys-color-primary)',
              boxShadow: '0 0 8px color-mix(in srgb, var(--md-sys-color-primary) 38%, transparent)',
              transition: 'width 300ms ease-out',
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
                  <span aria-hidden="true" className="h-3.5 w-3.5 flex-shrink-0 flex items-center justify-center">
                    {step.status === 'done' ? (
                      <span className="text-primary/80 text-[11px] font-semibold leading-none">✓</span>
                    ) : (
                      <span
                        className={`h-2 w-2 rounded-full ${
                          step.status === 'active'
                            ? 'bg-primary animate-pulse'
                            : 'border border-outline-variant'
                        }`}
                      />
                    )}
                  </span>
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
