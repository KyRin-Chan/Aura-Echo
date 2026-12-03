import { locales, t } from '../locales';

type LocaleKey = keyof typeof locales['en'];

const EMBEDDER_KEY_MAP: Record<string, LocaleKey> = {
  hubert_base: 'embedderHubertBase',
  contentvec: 'embedderHubertBase',
  spin_base: 'embedderSpinBase',
  spin_v2: 'embedderSpinV2',
  chinese_hubert_base: 'embedderChineseHubertBase',
};

const MODEL_TYPE_KEY_MAP: Record<string, LocaleKey> = {
  pyTorchRVC: 'modelTypePyTorchRvcV1',
  pyTorchRVCNono: 'modelTypePyTorchRvcV1NoF0',
  pyTorchRVCv2: 'modelTypePyTorchRvcV2',
  pyTorchRVCv2Nono: 'modelTypePyTorchRvcV2NoF0',
  onnxRVC: 'modelTypeOnnxRvc',
  onnxRVCNono: 'modelTypeOnnxRvcNoF0',
};

/**
 * Formats an embedder identifier into a localized display label.
 */
export function formatEmbedderName(embedder?: string | null, fallbackName?: string): string {
  const raw = embedder?.trim();
  if (raw) {
    const normalized = raw.toLowerCase().replace(/-/g, '_');
    const localeKey = EMBEDDER_KEY_MAP[normalized];
    if (localeKey) {
      return t(localeKey);
    }
  }
  return fallbackName?.trim() || raw || t('notAvailableLabel');
}

/**
 * Formats an RVC model architecture identifier into a localized display label.
 */
export function formatModelType(modelType?: string | null): string {
  const raw = modelType?.trim();
  if (!raw) {
    return t('notAvailableLabel');
  }
  const localeKey = MODEL_TYPE_KEY_MAP[raw];
  return localeKey ? t(localeKey) : raw;
}

export type VocoderType = 'embedded' | 'refinegan' | 'refinegan_next';

/**
 * Normalizes a vocoder identifier into a canonical vocoder type.
 */
export function normalizeVocoderType(vocoder?: string | null): VocoderType {
  const normalized = vocoder?.trim().toLowerCase().replace(/[-_\s()]/g, '');
  if (normalized === 'refinegannext' || normalized === 'refineganlegacy') {
    return 'refinegan_next';
  }
  if (normalized === 'refinegan') {
    return 'refinegan';
  }
  return 'embedded';
}

/**
 * Formats a vocoder identifier into a localized display label.
 */
export function formatVocoderName(vocoder?: string | null): string {
  const normalized = normalizeVocoderType(vocoder);
  if (normalized === 'refinegan_next') {
    return t('vocoderRefineGanNext');
  }
  if (normalized === 'refinegan') {
    return t('vocoderRefineGan');
  }
  return t('vocoderNsfHifigan');
}

/**
 * Formats a sampling rate in Hz into kHz or Hz with a localized fallback.
 */
export function formatSampleRate(samplingRate?: number | null, unit: 'kHz' | 'Hz' = 'kHz'): string {
  if (!samplingRate || samplingRate <= 0) {
    return t('notAvailableLabel');
  }
  return unit === 'kHz' ? `${samplingRate / 1000} kHz` : `${samplingRate} Hz`;
}
