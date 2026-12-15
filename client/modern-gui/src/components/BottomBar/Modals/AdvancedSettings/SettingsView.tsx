import { JSX, useState, useEffect } from 'react';
import { useAppState } from '../../../../context/AppContext';
import { useUIContext } from '../../../../context/UIContext';
import MD3Slider from '../../../Helpers/MD3Slider';
import MD3Select from '../../../Helpers/MD3Select';
import MD3Switch from '../../../Helpers/MD3Switch';
import MD3Checkbox from '../../../Helpers/MD3Checkbox';
import { FontAwesomeIcon } from '@fortawesome/react-fontawesome';
import { faExclamationTriangle } from '@fortawesome/free-solid-svg-icons';
import { InferencePrecision, Protocol, useIndexedDB } from '@dannadori/voice-changer-client-js';
import { CSS_CLASSES } from '../../../../styles/constants';
import { t, currentLang, setLang, LangType } from '../../../../locales';
import { clearLocalFormantCache } from '../../../../utils/formantStorage';
import { useTensorRT } from '../../../../scripts/useTensorRT';

function SettingsView(): JSX.Element {
  // ---------------- States ----------------
  const appState = useAppState();
  const uiState = useUIContext();

  const [localCrossFadeOverlapSize, setLocalCrossFadeOverlapSize] = useState<number>(
    appState.serverSetting?.serverSetting?.crossFadeOverlapSize ?? 0.02
  );
  const [localLookaheadSize, setLocalLookaheadSize] = useState<number>(
    appState.serverSetting?.serverSetting?.lookaheadSize ?? 0.0
  );
  const [localRmsMixRate, setLocalRmsMixRate] = useState<number>(
    appState.serverSetting?.serverSetting?.rmsMixRate ?? 0.4
  );
  const [localProtect, setLocalProtect] = useState<number>(
    appState.serverSetting?.serverSetting?.protect ?? 0.33
  );
  const [localIndexTopK, setLocalIndexTopK] = useState<number>(
    appState.serverSetting?.serverSetting?.indexTopK ?? 8
  );
  const [localIndexGateStrength, setLocalIndexGateStrength] = useState<number>(
    appState.serverSetting?.serverSetting?.indexGateStrength ?? 1.0
  );
  const [localIndexSmooth, setLocalIndexSmooth] = useState<number>(
    appState.serverSetting?.serverSetting?.indexSmooth ?? 0.6
  );
  const [localLang, setLocalLang] = useState<LangType>(currentLang);
  const { removeItem } = useIndexedDB({ clientType: null });
  const {
    status: trtStatus,
    isActive: isTrtActive,
  } = useTensorRT();

  // ---------------- Hooks ----------------

  // Update local state when individual server settings change
  useEffect(() => {
    const crossFade = appState.serverSetting?.serverSetting?.crossFadeOverlapSize;
    if (crossFade != null) setLocalCrossFadeOverlapSize(crossFade);
  }, [appState.serverSetting?.serverSetting?.crossFadeOverlapSize]);

  useEffect(() => {
    const lookahead = appState.serverSetting?.serverSetting?.lookaheadSize;
    if (lookahead != null) setLocalLookaheadSize(lookahead);
  }, [appState.serverSetting?.serverSetting?.lookaheadSize]);

  useEffect(() => {
    const rmsMix = appState.serverSetting?.serverSetting?.rmsMixRate;
    if (rmsMix != null) setLocalRmsMixRate(rmsMix);
  }, [appState.serverSetting?.serverSetting?.rmsMixRate]);

  useEffect(() => {
    const protect = appState.serverSetting?.serverSetting?.protect;
    if (protect != null) setLocalProtect(protect);
  }, [appState.serverSetting?.serverSetting?.protect]);

  useEffect(() => {
    const indexTopK = appState.serverSetting?.serverSetting?.indexTopK;
    if (indexTopK != null) setLocalIndexTopK(indexTopK);
  }, [appState.serverSetting?.serverSetting?.indexTopK]);

  useEffect(() => {
    const indexGateStrength = appState.serverSetting?.serverSetting?.indexGateStrength;
    if (indexGateStrength != null) setLocalIndexGateStrength(indexGateStrength);
  }, [appState.serverSetting?.serverSetting?.indexGateStrength]);

  useEffect(() => {
    const indexSmooth = appState.serverSetting?.serverSetting?.indexSmooth;
    if (indexSmooth != null) setLocalIndexSmooth(indexSmooth);
  }, [appState.serverSetting?.serverSetting?.indexSmooth]);

  // ---------------- Handlers ----------------

  // Handle cross fade overlap size change
  const handleCrossFadeOverlapSizeChange = async (val: number) => {
    const hasModel = Boolean(appState.serverSetting?.serverSetting?.activeModelId);
    if (hasModel) uiState.startLoading(t('warmingUpPipeline'));
    try {
      await appState.serverSetting.updateServerSettings({
        ...appState.serverSetting.serverSetting,
        crossFadeOverlapSize: val
      });
      setLocalCrossFadeOverlapSize(val);
    } finally {
      if (hasModel) uiState.stopLoading();
    }
  };

  // Handle lookahead buffer size change
  const handleLookaheadSizeChange = async (val: number) => {
    const hasModel = Boolean(appState.serverSetting?.serverSetting?.activeModelId);
    if (hasModel) uiState.startLoading(t('warmingUpPipeline'));
    try {
      await appState.serverSetting.updateServerSettings({
        ...appState.serverSetting.serverSetting,
        lookaheadSize: val
      });
      setLocalLookaheadSize(val);
    } finally {
      if (hasModel) uiState.stopLoading();
    }
  };

  // Handle RMS mix rate change
  const handleRmsMixRateChange = async (val: number) => {
    await appState.serverSetting.updateServerSettings({
      ...appState.serverSetting.serverSetting,
      rmsMixRate: val
    });
    setLocalRmsMixRate(val);
  };

  // Handle silence front change
  const handleSilenceFrontChange = async (val: boolean) => {
    const value = val ? 1 : 0;
    uiState.startLoading(value === 1 ? t('enablingSilenceFront') : t('disablingSilenceFront'));
    try {
      await appState.serverSetting.updateServerSettings({
        ...appState.serverSetting.serverSetting,
        silenceFront: value
      });
    } finally {
      uiState.stopLoading();
    }
  };

  // Handle inference precision change
  const handleInferencePrecisionChange = async (val: InferencePrecision) => {
    uiState.startLoading(t('changingInferencePrecision'));
    try {
      await appState.serverSetting.updateServerSettings({
        ...appState.serverSetting.serverSetting,
        inferencePrecision: val
      });
    } finally {
      uiState.stopLoading();
    }
  };

  // Handle disable jit change
  const handleDisableJitChange = async (val: boolean) => {
    const value = val ? 1 : 0;
    uiState.startLoading(value === 1 ? t('disablingJit') : t('enablingJit'));
    try {
      await appState.serverSetting.updateServerSettings({
        ...appState.serverSetting.serverSetting,
        disableJit: value
      });
    } finally {
      uiState.stopLoading();
    }
  };

  // Handle use onnx change
  const handleUseONNXChange = async (val: boolean) => {
    const value = val ? 1 : 0;
    uiState.startLoading(value === 1 ? t('enablingUseOnnx') : t('disablingUseOnnx'));
    try {
      await appState.serverSetting.updateServerSettings({
        ...appState.serverSetting.serverSetting,
        useONNX: value
      });
    } finally {
      uiState.stopLoading();
    }
  };

  // Handle use TensorRT change
  const handleUseTensorRTChange = async (val: boolean) => {
    const value = val ? 1 : 0;
    uiState.startLoading(value === 1 ? t('enablingTensorRt') : t('disablingTensorRt'));
    try {
      await appState.serverSetting.updateServerSettings({
        ...appState.serverSetting.serverSetting,
        useTensorRT: value
      });
    } finally {
      uiState.stopLoading();
    }
  };

  // Handle use CUDA Graph change
  const handleUseCudaGraphChange = async (val: boolean) => {
    const value = val ? 1 : 0;
    uiState.startLoading(value === 1 ? t('enablingCudaGraph') : t('disablingCudaGraph'));
    try {
      await appState.serverSetting.updateServerSettings({
        ...appState.serverSetting.serverSetting,
        useCudaGraph: value
      });
    } finally {
      uiState.stopLoading();
    }
  };

  // Handle protect change
  const handleProtectChange = async (val: number) => {
    await appState.serverSetting.updateServerSettings({
      ...appState.serverSetting.serverSetting,
      protect: val
    });
    setLocalProtect(val);
  };

  const handleIndexTopKChange = async (val: number) => {
    const rounded = Math.round(val);
    await appState.serverSetting.updateServerSettings({
      ...appState.serverSetting.serverSetting,
      indexTopK: rounded
    });
    setLocalIndexTopK(rounded);
  };

  const handleIndexGateStrengthChange = async (val: number) => {
    await appState.serverSetting.updateServerSettings({
      ...appState.serverSetting.serverSetting,
      indexGateStrength: val
    });
    setLocalIndexGateStrength(val);
  };

  const handleIndexSmoothChange = async (val: number) => {
    await appState.serverSetting.updateServerSettings({
      ...appState.serverSetting.serverSetting,
      indexSmooth: val
    });
    setLocalIndexSmooth(val);
  };

  const handleIndexSearchDeviceChange = async (val: "auto" | "gpu" | "cpu") => {
    await appState.serverSetting.updateServerSettings({
      ...appState.serverSetting.serverSetting,
      indexSearchDevice: val
    });
  };

  const handlePassThroughConfirmationSkipChange = async (val: boolean) => {
    appState.setVoiceChangerClientSetting({
      ...appState.setting.voiceChangerClientSetting,
      passThroughConfirmationSkip: val
    });
  };

  const handleAGCChange = async (val: boolean) => {
    appState.setVoiceChangerClientSetting({
      ...appState.setting.voiceChangerClientSetting,
      agcEnabled: val
    });
    await appState.serverSetting.updateServerSettings({
      ...appState.serverSetting.serverSetting,
      agcEnabled: val
    });
  };

  const handlePassThroughEffectsChange = async (val: boolean) => {
    await appState.serverSetting.updateServerSettings({
      ...appState.serverSetting.serverSetting,
      passThroughEffects: val
    });
  };

  const handleExclusiveModeChange = async (val: boolean) => {
    await appState.serverSetting.updateServerSettings({
      ...appState.serverSetting.serverSetting,
      exclusiveMode: val ? 1 : 0
    });
  };

  const handleLangChange = (lang: LangType) => {
    setLang(lang);
    setLocalLang(lang);
  };

  const handleResetSettings = async () => {
    await appState.clearSetting();
    await removeItem('INDEXEDDB_KEY_AUDIO_INPUT');
    await removeItem('INDEXEDDB_KEY_AUDIO_OUTPUT');
    await removeItem('INDEXEDDB_KEY_AUDIO_MONITOR');
    localStorage.removeItem('app_language');
    localStorage.removeItem('aura_card_order');
    clearLocalFormantCache();
    sessionStorage.clear();
    window.location.reload();
  };

  // ---------------- Render ----------------

  const protocolOptions = [
    { value: 'ws', label: t('protocolWsOption') },
    { value: 'sio', label: t('protocolSioOption') },
    { value: 'rest', label: t('protocolRestOption') }
  ];

  const languageOptions = [
    { value: 'zh', label: '简体中文' },
    { value: 'en', label: 'English' },
    { value: 'ja', label: '日本語' }
  ];

  const indexSearchDeviceOptions = [
    { value: 'auto', label: t('indexSearchDeviceAutoOption') },
    { value: 'gpu', label: t('indexSearchDeviceGpuOption') },
    { value: 'cpu', label: t('indexSearchDeviceCpuOption') }
  ];

  const inferencePrecisionOptions = [
    { value: 'amp_fp16', label: t('inferencePrecisionAmpFp16Option') },
    { value: 'amp_bf16', label: t('inferencePrecisionAmpBf16Option') },
    { value: 'fp32', label: t('inferencePrecisionFp32Option') },
    { value: 'fp16', label: t('inferencePrecisionFp16Option') },
    { value: 'bf16', label: t('inferencePrecisionBf16Option') }
  ];

  return (
    <div className="space-y-6 max-h-[500px] overflow-y-auto pr-1.5">
      <div>
        <h3 className="text-sm font-bold uppercase tracking-wider text-primary mb-3 pl-1">
          {t('settingsGroupGeneral')}
        </h3>
        <div className="bg-surface-container-low p-4 rounded-lg border border-outline-variant grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <MD3Select
              id="language"
              label={t('languageLabel')}
              value={localLang}
              onChange={(e) => handleLangChange(e.target.value as LangType)}
              options={languageOptions}
            />
          </div>

          <div>
            <MD3Select
              id="protocol"
              label={t('websocketProtocolLabel')}
              value={appState.setting.workletNodeSetting.protocol}
              onChange={(e) =>
                appState.setWorkletNodeSetting({
                  ...appState.setting.workletNodeSetting,
                  protocol: e.target.value as Protocol
                })
              }
              options={protocolOptions}
            />
          </div>
        </div>
      </div>

      <div>
        <h3 className="text-sm font-bold uppercase tracking-wider text-primary mb-3 pl-1">
          {t('settingsGroupAudioStream')}
        </h3>
        <div className="bg-surface-container-low p-4 rounded-lg border border-outline-variant space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
            <div>
              <label htmlFor="crossfade" className={CSS_CLASSES.label}>
                {t('crossfadeOverlapLabel')}
              </label>
              <MD3Slider
                id="crossfade"
                min={0.02}
                max={0.2}
                step={0.01}
                value={localCrossFadeOverlapSize}
                onImmediateChange={setLocalCrossFadeOverlapSize}
                onChange={async (val) => {
                  await handleCrossFadeOverlapSizeChange(val);
                }}
                flushOnUnmount={true}
                showValue={true}
                valueFormatter={(val) => `${val.toFixed(2)} s`}
              />
            </div>

            <div>
              <label htmlFor="lookaheadSize" className={CSS_CLASSES.label}>
                {t('lookaheadBufferLabel')}
              </label>
              <MD3Slider
                id="lookaheadSize"
                min={0}
                max={0.04}
                step={0.01}
                value={localLookaheadSize}
                onImmediateChange={setLocalLookaheadSize}
                onChange={async (val) => {
                  await handleLookaheadSizeChange(val);
                }}
                disabled={uiState.isConverting}
                flushOnUnmount={true}
                showValue={true}
                valueFormatter={(val) => `${Math.round(val * 1000)} ms`}
              />
            </div>
          </div>

          <div className="space-y-3 pt-3 border-t border-outline-variant/40">
            <MD3Switch
              checked={appState.serverSetting.serverSetting.silenceFront === 1}
              onChange={handleSilenceFrontChange}
              label={t('silenceFrontLabel')}
            />

            <MD3Switch
              checked={appState.setting.voiceChangerClientSetting.agcEnabled ?? false}
              onChange={handleAGCChange}
              label={t('agcLabel')}
            />

            <MD3Switch
              checked={appState.serverSetting.serverSetting.passThroughEffects ?? false}
              onChange={handlePassThroughEffectsChange}
              label={t('passthroughEffectsLabel')}
            />

            <div className="space-y-1.5">
              <MD3Switch
                checked={appState.serverSetting.serverSetting.exclusiveMode === 1}
                onChange={handleExclusiveModeChange}
                label={t('exclusiveModeLabel')}
              />
              <p className="pl-1 text-[11px] text-on-surface-variant/75 leading-snug">{t('exclusiveModeHint')}</p>
            </div>
          </div>
        </div>
      </div>

      <div>
        <h3 className="text-sm font-bold uppercase tracking-wider text-primary mb-3 pl-1">
          {t('settingsGroupVoiceQuality')}
        </h3>
        <div className="bg-surface-container-low p-4 rounded-lg border border-outline-variant grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label htmlFor="rmsMixRate" className={CSS_CLASSES.label}>
              {t('rmsMixRateLabel')}
            </label>
            <MD3Slider
              id="rmsMixRate"
              min={0}
              max={1}
              step={0.05}
              value={localRmsMixRate}
              onImmediateChange={setLocalRmsMixRate}
              onChange={async (val) => {
                await handleRmsMixRateChange(val);
              }}
              flushOnUnmount={true}
              showValue={true}
              valueFormatter={(val) => `${Math.round(val * 100)}%`}
            />
          </div>

          <div>
            <label htmlFor="protect" className={CSS_CLASSES.label}>
              {t('protectLabel')}
            </label>
            <MD3Slider
              id="protect"
              min={0}
              max={0.5}
              step={0.01}
              value={localProtect}
              onImmediateChange={setLocalProtect}
              onChange={async (val) => {
                await handleProtectChange(val);
              }}
              flushOnUnmount={true}
              showValue={true}
              valueFormatter={(val) => val.toFixed(2)}
            />
          </div>

          <div>
            <label htmlFor="indexTopK" className={CSS_CLASSES.label}>
              {t('indexTopKLabel')}
            </label>
            <MD3Slider
              id="indexTopK"
              min={1}
              max={16}
              step={1}
              value={localIndexTopK}
              onImmediateChange={setLocalIndexTopK}
              onChange={async (val) => {
                await handleIndexTopKChange(val);
              }}
              flushOnUnmount={true}
              showValue={true}
              valueFormatter={(val) => `${Math.round(val)}`}
            />
          </div>

          <div>
            <label htmlFor="indexGateStrength" className={CSS_CLASSES.label}>
              {t('indexGateStrengthLabel')}
            </label>
            <MD3Slider
              id="indexGateStrength"
              min={0}
              max={1}
              step={0.05}
              value={localIndexGateStrength}
              onImmediateChange={setLocalIndexGateStrength}
              onChange={async (val) => {
                await handleIndexGateStrengthChange(val);
              }}
              flushOnUnmount={true}
              showValue={true}
              valueFormatter={(val) => `${Math.round(val * 100)}%`}
            />
          </div>

          <div>
            <label htmlFor="indexSmooth" className={CSS_CLASSES.label}>
              {t('indexSmoothLabel')}
            </label>
            <MD3Slider
              id="indexSmooth"
              min={0}
              max={1}
              step={0.05}
              value={localIndexSmooth}
              onImmediateChange={setLocalIndexSmooth}
              onChange={async (val) => {
                await handleIndexSmoothChange(val);
              }}
              flushOnUnmount={true}
              showValue={true}
              valueFormatter={(val) => `${Math.round(val * 100)}%`}
            />
          </div>
        </div>
      </div>

      <div>
        <h3 className="text-sm font-bold uppercase tracking-wider text-primary mb-3 pl-1">
          {t('settingsGroupInference')}
        </h3>
        <div className="bg-surface-container-low p-4 rounded-lg border border-outline-variant space-y-3.5">
          <div className="space-y-1.5">
            <MD3Select
              id="inferencePrecision"
              label={t('inferencePrecisionLabel')}
              value={
                appState.serverSetting.serverSetting.inferencePrecision ??
                (appState.serverSetting.serverSetting.forceFp32 === 1 ? 'fp32' : 'amp_fp16')
              }
              onChange={(e) => handleInferencePrecisionChange(e.target.value as InferencePrecision)}
              options={inferencePrecisionOptions}
            />
            <p className="pl-1 text-[11px] text-on-surface-variant/75 leading-snug">{t('inferencePrecisionHint')}</p>
          </div>

          <MD3Switch
            checked={appState.serverSetting.serverSetting.disableJit === 1}
            onChange={handleDisableJitChange}
            label={t('disableJitLabel')}
          />

          <MD3Switch
            checked={appState.serverSetting.serverSetting.useONNX === 1}
            onChange={handleUseONNXChange}
            label={t('convertToOnnxLabel')}
          />

          <div className="space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <MD3Switch
                checked={appState.serverSetting.serverSetting.useTensorRT === 1}
                onChange={handleUseTensorRTChange}
                disabled={!trtStatus?.installed || isTrtActive || !!trtStatus?.pendingDelete}
                label={t('useTensorRtLabel')}
              />
              {trtStatus?.pendingDelete ? (
                <span className="inline-flex items-center px-2.5 py-0.5 text-[10px] font-semibold bg-error/10 text-error rounded-full shrink-0">
                  {t('tensorRtPendingDeleteLabel')}
                </span>
              ) : trtStatus && !trtStatus.supported ? (
                <span className="inline-flex items-center px-2.5 py-0.5 text-[10px] font-semibold bg-surface-container-highest text-on-surface-variant rounded-full shrink-0">
                  {t('tensorRtUnsupportedLabel')}
                </span>
              ) : null}
            </div>

            {trtStatus && !trtStatus.installed && trtStatus.supported && !trtStatus.pendingDelete && (
              <p className="pl-1 text-[11px] text-on-surface-variant/75 leading-snug">{t('tensorRtGoToDownloaderHint')}</p>
            )}
          </div>

          <div className="space-y-1.5">
            <MD3Switch
              checked={appState.serverSetting.serverSetting.useCudaGraph === 1}
              onChange={handleUseCudaGraphChange}
              label={t('useCudaGraphLabel')}
            />
            <p className="pl-1 text-[11px] text-on-surface-variant/75 leading-snug">{t('useCudaGraphHint')}</p>
          </div>

          <div className="pt-2 border-t border-outline-variant/40 space-y-1.5">
            <MD3Select
              id="indexSearchDevice"
              label={t('indexSearchDeviceLabel')}
              value={appState.serverSetting.serverSetting.indexSearchDevice ?? 'auto'}
              onChange={(e) => handleIndexSearchDeviceChange(e.target.value as "auto" | "gpu" | "cpu")}
              options={indexSearchDeviceOptions}
            />
            <p className="pl-1 text-[11px] text-on-surface-variant/75 leading-snug">{t('indexSearchDeviceHint')}</p>
          </div>
        </div>
      </div>

      <div>
        <h3 className="text-sm font-bold uppercase tracking-wider text-primary mb-3 pl-1">
          {t('settingsGroupExperimental')}
        </h3>
        <div className="bg-surface-container-low p-4 rounded-lg border border-outline-variant space-y-3.5">
          <p className="pl-1 text-[11px] text-on-surface-variant/75 leading-snug">
            {t('experimentalSettingsHint')}
          </p>

          <div className="space-y-1.5">
            <MD3Switch
              checked={appState.serverSetting.serverSetting.expFeatAlignEnabled}
              onChange={async (enabled) => {
                await appState.serverSetting.updateServerSettings({
                  ...appState.serverSetting.serverSetting,
                  expFeatAlignEnabled: enabled
                });
              }}
              label={t('expFeatAlignEnabledLabel')}
            />
            <p className="pl-1 text-[11px] text-on-surface-variant/75 leading-snug">
              {t('expFeatAlignEnabledDesc')}
            </p>
            <div className="pt-1">
              <p className="pl-1 mb-1 text-xs font-medium text-on-surface">{t('expFeatAlignStrengthLabel')}</p>
              <MD3Slider
                id="expFeatAlignStrength"
                min={0}
                max={1}
                step={0.05}
                value={appState.serverSetting.serverSetting.expFeatAlignStrength}
                onChange={async (value) => {
                  await appState.serverSetting.updateServerSettings({
                    ...appState.serverSetting.serverSetting,
                    expFeatAlignStrength: value
                  });
                }}
                disabled={!appState.serverSetting.serverSetting.expFeatAlignEnabled}
                showValue
                valueFormatter={(value) => `${Math.round(value * 100)}%`}
              />
              <p className="pl-1 mt-1 text-[11px] text-on-surface-variant/75 leading-snug">
                {t('expFeatAlignStrengthDesc')}
              </p>
            </div>
          </div>

          <div className="pt-2 border-t border-outline-variant/40 space-y-1.5">
            <MD3Switch
              checked={appState.serverSetting.serverSetting.expF0VarMatchEnabled}
              onChange={async (enabled) => {
                await appState.serverSetting.updateServerSettings({
                  ...appState.serverSetting.serverSetting,
                  expF0VarMatchEnabled: enabled
                });
              }}
              label={t('expF0VarMatchEnabledLabel')}
            />
            <p className="pl-1 text-[11px] text-on-surface-variant/75 leading-snug">
              {t('expF0VarMatchEnabledDesc')}
            </p>
            <div className="pt-1">
              <p className="pl-1 mb-1 text-xs font-medium text-on-surface">{t('expF0VarMatchDampingLabel')}</p>
              <MD3Slider
                id="expF0VarMatchDamping"
                min={0}
                max={1}
                step={0.05}
                value={appState.serverSetting.serverSetting.expF0VarMatchDamping}
                onChange={async (value) => {
                  await appState.serverSetting.updateServerSettings({
                    ...appState.serverSetting.serverSetting,
                    expF0VarMatchDamping: value
                  });
                }}
                disabled={!appState.serverSetting.serverSetting.expF0VarMatchEnabled}
                showValue
                valueFormatter={(value) => `${Math.round(value * 100)}%`}
              />
              <p className="pl-1 mt-1 text-[11px] text-on-surface-variant/75 leading-snug">
                {t('expF0VarMatchDampingDesc')}
              </p>
            </div>
          </div>

          <div className="pt-2 border-t border-outline-variant/40 space-y-1.5">
            <MD3Switch
              checked={appState.serverSetting.serverSetting.expIndexVoicedBoost}
              onChange={async (enabled) => {
                await appState.serverSetting.updateServerSettings({
                  ...appState.serverSetting.serverSetting,
                  expIndexVoicedBoost: enabled
                });
              }}
              label={t('expIndexVoicedBoostLabel')}
            />
            <p className="pl-1 text-[11px] text-on-surface-variant/75 leading-snug">
              {t('expIndexVoicedBoostDesc')}
            </p>
          </div>

          <div className="pt-2 border-t border-outline-variant/40 space-y-1.5">
            <MD3Switch
              checked={appState.serverSetting.serverSetting.expPreVtlnEnabled}
              onChange={async (enabled) => {
                await appState.serverSetting.updateServerSettings({
                  ...appState.serverSetting.serverSetting,
                  expPreVtlnEnabled: enabled
                });
              }}
              label={t('expPreVtlnEnabledLabel')}
            />
            <p className="pl-1 text-[11px] text-on-surface-variant/75 leading-snug">
              {t('expPreVtlnEnabledDesc')}
            </p>
            <div className="pt-1">
              <p className="pl-1 mb-1 text-xs font-medium text-on-surface">{t('expPreVtlnWarpLabel')}</p>
              <MD3Slider
                id="expPreVtlnWarp"
                min={0.80}
                max={1.25}
                step={0.01}
                value={appState.serverSetting.serverSetting.expPreVtlnWarp}
                onChange={async (value) => {
                  await appState.serverSetting.updateServerSettings({
                    ...appState.serverSetting.serverSetting,
                    expPreVtlnWarp: value
                  });
                }}
                disabled={!appState.serverSetting.serverSetting.expPreVtlnEnabled}
                showValue
                valueFormatter={(value) => value.toFixed(2)}
              />
              <p className="pl-1 mt-1 text-[11px] text-on-surface-variant/75 leading-snug">
                {t('expPreVtlnWarpDesc')}
              </p>
            </div>
          </div>
        </div>
      </div>

      <div className="border border-error/30 p-4 rounded-xl bg-error/5 space-y-4">
        {/* Title */}
        <div className="flex items-center text-error text-xs font-bold uppercase tracking-wider pb-2 border-b border-error/10">
          <FontAwesomeIcon icon={faExclamationTriangle} className="mr-2 text-sm" />
          <span>{t('dangerZoneLabel')}</span>
        </div>

        {/* Row 1: Skip Passthrough Confirmation */}
        <div className="flex items-center justify-between py-1">
          <div className="flex flex-col space-y-0.5 max-w-[70%]">
            <span className="text-sm font-semibold text-on-surface">
              {t('skipPassthroughConfirmLabel')}
            </span>
            <span className="text-[11px] text-on-surface-variant/70">
              {t('skipPassthroughConfirmDesc')}
            </span>
          </div>
          <MD3Switch
            checked={appState.setting.voiceChangerClientSetting.passThroughConfirmationSkip ?? false}
            onChange={handlePassThroughConfirmationSkipChange}
          />
        </div>

        {/* Row 2: Reset Settings */}
        <div className="flex items-center justify-between py-2 border-t border-outline-variant/30">
          <div className="flex flex-col space-y-0.5 max-w-[70%]">
            <span className="text-sm font-semibold text-on-surface">
              {t('resetSettingsLabel')}
            </span>
            <span className="text-[11px] text-on-surface-variant/70">
              {t('resetSettingsDesc')}
            </span>
          </div>
          <button
            onClick={handleResetSettings}
            className="px-4 py-2 bg-error hover:bg-error/90 text-on-error text-xs font-semibold rounded-full shadow-elevation-1 hover:shadow-elevation-2 active:scale-97 transition-all duration-150 whitespace-nowrap"
          >
            {t('resetSettings')}
          </button>
        </div>
      </div>
    </div>
  );
}

export default SettingsView;
