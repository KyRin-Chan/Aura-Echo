import { JSX, useState, useEffect } from 'react';
import { FontAwesomeIcon } from '@fortawesome/react-fontawesome';
import { faChevronUp, faChevronDown } from '@fortawesome/free-solid-svg-icons';
import { RVCModelSlot, ClientState } from '@dannadori/voice-changer-client-js';
import { useAppState } from '../../context/AppContext';
import { useUIContext } from '../../context/UIContext';
import DragHandle from '../Helpers/DragHandle';
import { CSS_CLASSES } from '../../styles/constants';
import { useInitialPlaceholder } from '../../scripts/usePlaceholder';
import ModelInfo from './ModelInfo';
import ModelSettings from './ModelSettings';
import { t } from '../../locales';
import { withCacheBuster } from '../../utils/cacheBuster';

interface ModelSettingsCardProps {
  dndAttributes?: Record<string, any>;
  dndListeners?: Record<string, any>;
}

function ModelSettingsCard({ dndAttributes, dndListeners }: ModelSettingsCardProps): JSX.Element {
  // ---------------- State ----------------
  const appState = useAppState() as ClientState;
  const uiContext = useUIContext();
  const [isCollapsed, setIsCollapsed] = useState(false);
  const [model, setModel] = useState<RVCModelSlot>();

  const icon = (model?.iconFile && model?.iconFile.length > 0) ? withCacheBuster("/model_dir/" + model.modelId + "/" + model.iconFile.split(/[\/\\]/).pop(), uiContext.assetVersion) : "";
  const placeholder = useInitialPlaceholder(model?.name || "");

  // ---------------- Hooks ----------------

  // Update model state when activeModelId or modelSlots changes
  useEffect(() => {
    const activeId = appState.serverSetting.serverSetting.activeModelId;
    const found = activeId
      ? appState.serverSetting.serverSetting.modelSlots.find((m) => m.modelId === activeId)
      : undefined;
    setModel(found);
  }, [appState.serverSetting?.serverSetting?.activeModelId, appState.serverSetting?.serverSetting?.modelSlots]);

  // ---------------- Handler ----------------

  // Handle pitch change
  const handlePitchChange = (val: number) => {
    appState.serverSetting.updateServerSettings({
      ...appState.serverSetting.serverSetting,
      tran: val
    });
  };

  // Handle physical formant shift change
  const handleFormantShiftChange = (val: number) => {
    appState.serverSetting.updateServerSettings({
      ...appState.serverSetting.serverSetting,
      formantShift: val
    });
  };

  // Handle index ratio change
  const handleIndexRatioChange = (val: number) => {
    appState.serverSetting.updateServerSettings({
      ...appState.serverSetting.serverSetting,
      indexRatio: val
    });
  };

  // Handle speaker change
  const handleSpeakerChange = (val: number) => {
    appState.serverSetting.updateServerSettings({
      ...appState.serverSetting.serverSetting,
      dstId: val
    });
  };

  // Handle save settings
  const handleSaveSettings = async () => {
    await appState.serverSetting.updateModelDefault();
    uiContext.showError(t('modelUpdateSuccess'), 'Confirm');
  };

  // ---------------- Render ----------------

  return (
    <div
      className={`${CSS_CLASSES.card} flex-1 min-h-0 flex flex-col ${isCollapsed ? 'h-auto' : ''}`}
    >
      <div className={CSS_CLASSES.cardHeader}>
        <h4 className={CSS_CLASSES.heading}>{t('modelSettingsTitle')}</h4>
        <div className="flex space-x-1 items-center">
          <button onClick={() => setIsCollapsed(!isCollapsed)} className={CSS_CLASSES.iconButton} title={isCollapsed ? t('expandLabel') : t('collapseLabel')}>
            <FontAwesomeIcon icon={isCollapsed ? faChevronDown : faChevronUp} className="h-5 w-5" />
          </button>
          <DragHandle attributes={dndAttributes} listeners={dndListeners} title={t('dragLabel')} />
        </div>
      </div>
      {!isCollapsed && (
        <>
          {model ? (
            <ModelInfo
              model={model}
              icon={icon || placeholder}
              fallbackIcon={placeholder}
            />
          ) : (
            <div className="flex items-center justify-center mb-6 p-8 rounded-md bg-surface-container min-h-[160px]">
              <p className="text-on-surface-variant italic text-center">{t('selectModelToSeeSettings')}</p>
            </div>
          )}
          {
            model && (
              <>
                <ModelSettings
                  model={model}
                  handlePitchChange={handlePitchChange}
                  handleFormantShiftChange={handleFormantShiftChange}
                  handleIndexRatioChange={handleIndexRatioChange}
                  handleSpeakerChange={handleSpeakerChange}
                  setModel={setModel}
                />
                <div className="flex justify-end mt-4">
                  <button
                    onClick={handleSaveSettings}
                    className={CSS_CLASSES.primaryButton}
                  >
                    {t('saveSettingsBtn')}
                  </button>
                </div>
              </>
            )
          }
        </>
      )}
    </div>
  );
}

export default ModelSettingsCard;