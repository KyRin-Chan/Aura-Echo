import { t } from '../locales';
import type { LoadingProgress } from './useModelLoadingProgress';

export type LoadingStepStatus = 'done' | 'active' | 'pending';

export type LoadingPanelStep = {
  id: string;
  label: string;
  status: LoadingStepStatus;
  subProgress?: string;
};

export type LoadingPanelData = {
  title: string;
  subtitle: string;
  overallProgress: number;
  smoothCeiling?: number;
  smoothTauSec?: number;
  currentStageLabel: string;
  steps: LoadingPanelStep[];
};

const getWarmupStageRange = (
  warmup: WarmupProgress,
  stageCount: number,
  activeIndex: number,
): { start: number; end: number; tauSec: number } => {
  if (activeIndex === 0) return { start: 0.0, end: 0.08, tauSec: 1.5 };
  if (warmup.phase === 'pass' && (warmup.pass ?? 1) === 1) {
    return warmup.totalPasses <= 1
      ? { start: 0.08, end: 0.90, tauSec: 6.0 }
      : { start: 0.08, end: 0.78, tauSec: 6.0 };
  }

  const tailStart = warmup.totalPasses <= 1 ? 0.90 : 0.78;
  const tailCount = Math.max(1, stageCount - 2);
  const tailIndex = Math.max(0, activeIndex - 2);
  const segmentSize = (0.98 - tailStart) / tailCount;
  return {
    start: tailStart + tailIndex * segmentSize,
    end: tailStart + (tailIndex + 1) * segmentSize,
    tauSec: 1.5,
  };
};

type WarmupProgress = {
  phase: 'prepare' | 'pass' | 'sync' | 'reset';
  pass?: number;
  totalPasses: number;
};

type StageDefinition = {
  id: string;
  label: string;
};

const getModelStages = (): StageDefinition[] => [
  { id: 'voice-model', label: t('loadingStepVoiceModel') },
  { id: 'embedder', label: t('loadingStepEmbedder') },
  { id: 'pitch-extractor', label: t('loadingStepPitchExtractor') },
  { id: 'faiss-index', label: t('loadingStepFaissIndex') },
  { id: 'warmup', label: t('loadingStepWarmup') },
];

const getWarmupProgress = (label: string): WarmupProgress | null => {
  let match = /^warmup:prepare:(\d+)$/.exec(label);
  if (match) return { phase: 'prepare', totalPasses: Math.max(1, Number(match[1])) };

  match = /^warmup:pass:(\d+):(\d+)$/.exec(label);
  if (match) {
    const totalPasses = Math.max(1, Number(match[2]));
    return {
      phase: 'pass',
      pass: Math.min(totalPasses, Math.max(1, Number(match[1]))),
      totalPasses,
    };
  }

  match = /^warmup:(sync|reset):(\d+)$/.exec(label);
  if (match) {
    return { phase: match[1] as 'sync' | 'reset', totalPasses: Math.max(1, Number(match[2])) };
  }

  return null;
};

const getWarmupStages = (warmup: WarmupProgress): { stages: string[]; activeIndex: number } => {
  const stages = [t('loadingWarmupPrepare')];
  for (let pass = 1; pass <= warmup.totalPasses; pass += 1) {
    stages.push(
      t('loadingWarmupPass')
        .replace('{current}', String(pass))
        .replace('{total}', String(warmup.totalPasses)),
    );
  }

  const hasGpuSync = warmup.totalPasses > 1 || warmup.phase === 'sync';
  if (hasGpuSync) stages.push(t('loadingWarmupSync'));
  stages.push(t('loadingWarmupReset'));

  let activeIndex = 0;
  if (warmup.phase === 'pass') activeIndex = warmup.pass ?? 1;
  if (warmup.phase === 'sync') activeIndex = warmup.totalPasses + 1;
  if (warmup.phase === 'reset') activeIndex = warmup.totalPasses + (hasGpuSync ? 2 : 1);

  return { stages, activeIndex };
};

const getStageIdFromLabel = (label: string): string | null => {
  const lower = label.toLowerCase();
  if (lower.includes('loading voice model') && lower.includes('embedder')) return 'voice-model';
  if (lower.includes('warm') || lower.includes('compil')) return 'warmup';
  if (lower.includes('embedder')) return 'embedder';
  if (lower.includes('pitch extractor')) return 'pitch-extractor';
  if (lower.includes('faiss') || lower.includes('index')) return 'faiss-index';
  if (lower.includes('voice model')) return 'voice-model';
  return null;
};

const getCurrentStageLabel = (label: string, step: number, total: number): string => {
  const modelStages = getModelStages();
  const stageId = getStageIdFromLabel(label);
  if (stageId) return modelStages.find((stage) => stage.id === stageId)?.label ?? label;

  if (total >= 4) return modelStages[Math.max(0, Math.min(modelStages.length - 1, step - 1))].label;
  return label || t('loadingLabel');
};

const getStageDefinitions = (
  progress: LoadingProgress,
  warmup: WarmupProgress | null,
  subtitle: string,
): StageDefinition[] => {
  const modelStages = getModelStages();
  if (progress.total >= 4) return modelStages;
  const lowerText = `${progress.label} ${subtitle}`.toLowerCase();
  if (progress.total === 2 && (warmup || lowerText.includes('pitch extractor'))) {
    return [modelStages[2], modelStages[4]];
  }
  if (warmup && progress.total === 1) return [modelStages[4]];

  const count = Math.max(1, progress.total);
  return Array.from({ length: count }, (_, index) => ({
    id: `stage-${index + 1}`,
    label: index === Math.max(0, progress.step - 1)
      ? getCurrentStageLabel(progress.label, progress.step, progress.total)
      : t('loadingLabel'),
  }));
};

export const createInitialLoadingPanel = (title: string, subtitle = ''): LoadingPanelData => {
  return {
    title,
    subtitle,
    overallProgress: 0,
    currentStageLabel: '',
    steps: [{ id: 'initial', label: title, status: 'active' }],
  };
};

export const createLoadingPanelForTask = (message?: string): LoadingPanelData => {
  const task = message?.trim() ?? '';
  const modelSwitchPrefix = t('loadingSwappingModel');

  if (task.startsWith(modelSwitchPrefix)) {
    return createInitialLoadingPanel(
      t('loadingSwitchModelTitle'),
      task.slice(modelSwitchPrefix.length).trim(),
    );
  }
  if (task === t('warmingUpPipeline')) {
    return createInitialLoadingPanel(t('loadingInitTitle'));
  }

  return createInitialLoadingPanel(task || t('loadingModelTitle'));
};

export const createLoadingPanelFromProgress = (
  progress: LoadingProgress,
  previous?: LoadingPanelData | null,
  fallbackSubtitle = '',
): LoadingPanelData => {
  const warmup = getWarmupProgress(progress.label);
  const title = previous?.title ?? (warmup ? t('loadingInitTitle') : t('loadingModelTitle'));
  const subtitle = previous?.subtitle ?? fallbackSubtitle;
  const stageDefinitions = getStageDefinitions(progress, warmup, subtitle);
  const boundedStep = Math.max(1, Math.min(stageDefinitions.length, progress.step || 1));

  let overallProgress: number;
  let smoothCeiling: number | undefined;
  let smoothTauSec: number | undefined;
  let activeWarmup: ReturnType<typeof getWarmupStages> | null = null;
  if (warmup) {
    activeWarmup = getWarmupStages(warmup);
    const range = getWarmupStageRange(warmup, activeWarmup.stages.length, activeWarmup.activeIndex);
    overallProgress = ((Math.max(0, progress.step - 1) + range.start) / Math.max(1, progress.total)) * 100;
    smoothCeiling = Math.min(100, ((Math.max(0, progress.step - 1) + range.end) / Math.max(1, progress.total)) * 100);
    smoothTauSec = range.tauSec;
  } else {
    const lowerLabel = progress.label.toLowerCase();
    const isCompletionLabel = lowerLabel.includes('loaded');
    const isInitialPipelineLabel = lowerLabel.includes('loading voice model') && lowerLabel.includes('embedder');
    const completedUnits = isInitialPipelineLabel ? Math.max(0, progress.step - 1) : (isCompletionLabel ? progress.step : progress.step - 1);
    overallProgress = (completedUnits / Math.max(1, progress.total)) * 100;
  }
  overallProgress = Math.max(0, Math.min(100, overallProgress));

  const previousDoneIds = new Set(
    (previous?.steps ?? [])
      .filter((step) => step.status === 'done')
      .map((step) => step.id),
  );
  const currentStageId = getStageIdFromLabel(progress.label);
  const lowerLabel = progress.label.toLowerCase();
  const isCompletionLabel = lowerLabel.includes('loaded');
  if (!warmup && isCompletionLabel && currentStageId) previousDoneIds.add(currentStageId);

  const activeIndex = warmup
    ? Math.max(0, Math.min(stageDefinitions.length - 1, progress.step - 1))
    : isCompletionLabel
      ? stageDefinitions.findIndex((stage) => !previousDoneIds.has(stage.id))
      : currentStageId
        ? stageDefinitions.findIndex((stage) => stage.id === currentStageId)
        : Math.max(0, Math.min(stageDefinitions.length - 1, boundedStep - 1));
  const safeActiveIndex = activeIndex < 0 ? stageDefinitions.length - 1 : activeIndex;

  const steps: LoadingPanelStep[] = stageDefinitions.map((stage, index) => {
    const isWarmupStage = warmup && stage.id === 'warmup';
    const isDone = warmup
      ? index < safeActiveIndex
      : previousDoneIds.has(stage.id) || (!isCompletionLabel && index < Math.max(0, boundedStep - 1));
    const isActive = index === safeActiveIndex && !isDone;

    return {
      ...stage,
      status: isDone ? 'done' : isActive ? 'active' : 'pending',
      ...(isWarmupStage && activeWarmup
        ? { subProgress: `${activeWarmup.activeIndex + 1}/${activeWarmup.stages.length}` }
        : {}),
    };
  });

  const currentStageLabel = warmup && activeWarmup
    ? activeWarmup.stages[Math.min(activeWarmup.activeIndex, activeWarmup.stages.length - 1)]
    : isCompletionLabel && stageDefinitions[safeActiveIndex]
      ? stageDefinitions[safeActiveIndex].label
      : getCurrentStageLabel(progress.label, progress.step, progress.total);

  return {
    title,
    subtitle,
    overallProgress,
    smoothCeiling,
    smoothTauSec,
    currentStageLabel,
    steps,
  };
};

export const completeLoadingPanel = (previous: LoadingPanelData | null): LoadingPanelData | null => {
  if (!previous) return null;
  return {
    ...previous,
    overallProgress: 100,
    smoothCeiling: undefined,
    smoothTauSec: undefined,
    steps: previous.steps.map((step) => ({ ...step, status: 'done', subProgress: undefined })),
  };
};
