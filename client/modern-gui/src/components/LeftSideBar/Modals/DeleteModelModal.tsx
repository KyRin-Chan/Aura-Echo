import React, { JSX, useState } from 'react';
import GenericModal from '../../Modals/GenericModal';
import { RVCModelSlot } from '@dannadori/voice-changer-client-js';
import { useAppState } from '../../../context/AppContext';
import { useUIContext } from '../../../context/UIContext';
import { FontAwesomeIcon } from '@fortawesome/react-fontawesome';
import { faTrash } from '@fortawesome/free-solid-svg-icons';
import { useInitialPlaceholder } from '../../../scripts/usePlaceholder';
import { t } from '../../../locales';
import { withCacheBuster } from '../../../utils/cacheBuster';
import {
  formatEmbedderName,
  formatSampleRate,
  formatVocoderName,
} from '../../../utils/modelMetadata';

interface DeleteModelModalProps {
  model: RVCModelSlot;
  showModal: boolean;
  setShowDelete: (show: boolean) => void;
  modelDir: string;
}

function DeleteModelModal({ model, showModal, setShowDelete, modelDir }: DeleteModelModalProps): JSX.Element {
  // ---------------- State ----------------
  const appState = useAppState();
  const guiState = useUIContext();
  const [isDeleting, setIsDeleting] = useState(false);
  const isDeletingActiveModel =
    appState.serverSetting.serverSetting.activeModelId === model.modelId;
  const isConvertingActive =
    guiState.isConverting || appState.serverSetting.serverSetting.serverAudioStated === 1;
  const willStopConversion = isDeletingActiveModel && isConvertingActive;

  const icon =
    model.iconFile.length > 0
      ? withCacheBuster('/model_dir/' + model.modelId + '/' + model.iconFile.split(/[\/\\]/).pop(), guiState.assetVersion)
      : '';
  const placeholder = useInitialPlaceholder(model.name);

  // ---------------- Handlers ----------------

  // Handle confirm button click
  const handleConfirm = async () => {
    if (isDeleting) return;
    setIsDeleting(true);
    try {
      if (willStopConversion) {
        guiState.setIsConverting(false);
        if (appState.serverSetting.serverSetting.enableServerAudio == 0) {
          await appState.stop();
        } else {
          await appState.serverSetting.updateServerSettings({
            ...appState.serverSetting.serverSetting,
            serverAudioStated: 0,
          });
        }
        appState.resetErrorMessage();
      }

      await appState.serverSetting.deleteModel(model.modelId);
      if (willStopConversion) appState.resetErrorMessage();

      guiState.showError(t('modelDeleteSuccess'), 'Confirm');
      setShowDelete(false);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      guiState.showError(`${t('modelDeleteFailed')}: ${msg}`, 'Error');
    } finally {
      setIsDeleting(false);
    }
  };

  // Handle cancel button click
  const handleCancel = () => {
    setShowDelete(false);
  };

  // ---------------- Render ----------------

  return (
    <GenericModal
      isOpen={showModal}
      onClose={handleCancel}
      title={t('deleteModelTitle')}
      size="small"
      primaryButton={{
        text: t('btnDelete'),
        onClick: handleConfirm,
        className: 'bg-error text-on-error hover:shadow-elevation-1 rounded-full px-6 py-2.5 font-semibold text-xs active:scale-97 transition-all'
      }}
      secondaryButton={{
        text: t('cancelLabel'),
        onClick: handleCancel,
        className: 'border border-outline text-primary hover:bg-primary/8 rounded-full px-6 py-2.5 font-semibold text-xs active:scale-97 transition-all'
      }}
    >
      <div className="space-y-6 pt-1">
        <div className="flex items-start space-x-4">
          <div className="flex-shrink-0 w-12 h-12 bg-error/10 rounded-full flex items-center justify-center">
            <FontAwesomeIcon icon={faTrash} className="w-6 h-6 text-error" />
          </div>
          <div className="flex-1">
            <h3 className="text-base font-semibold text-on-surface mb-1.5">{t('permanentlyDeleteModelTitle')}</h3>
            <p className="text-xs text-on-surface-variant">
              {t('deleteModelConfirmDesc')}
            </p>
          </div>
        </div>

        {willStopConversion && (
          <div className="bg-warning/10 border border-warning/30 text-warning rounded-xl px-3.5 py-2.5 text-xs">
            {t('deleteActiveModelConvertingNotice')}
          </div>
        )}

        <div className="bg-surface-container-low border border-outline-variant rounded-xl p-4">
          <div className="flex items-center space-x-3">
            <img
              src={icon.length > 0 ? icon : placeholder}
              alt={model.name}
              onError={(e) => {
                if (e.currentTarget.src !== placeholder) {
                  e.currentTarget.src = placeholder;
                }
              }}
              className="w-10 h-10 rounded-full object-cover flex-shrink-0 border border-outline-variant/30"
            />
            <div>
              <p className="text-sm font-semibold text-on-surface">{model.name}</p>
              <p className="text-[10px] text-on-surface-variant font-medium mt-0.5">
                {formatEmbedderName(model.embedder)} • {formatSampleRate(model.samplingRate, 'kHz')} •{' '}
                {model.voiceChangerType || 'RVC'}
                {model.version || '1'} • {formatVocoderName(model.vocoder)}
              </p>
            </div>
          </div>
        </div>
      </div>
    </GenericModal>
  );
}

export default DeleteModelModal;
