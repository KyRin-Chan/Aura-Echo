import { RVCModelSlot } from "@dannadori/voice-changer-client-js";
import { FontAwesomeIcon } from "@fortawesome/react-fontawesome";
import { faCopyright, faPen } from "@fortawesome/free-solid-svg-icons";
import { useState } from "react";
import EditModelModal from "../LeftSideBar/Modals/EditModelModal";
import { t } from '../../locales';
import {
  formatEmbedderName,
  formatModelType,
  formatSampleRate,
  formatVocoderName,
} from '../../utils/modelMetadata';

interface ModelInfoProps {
  model: RVCModelSlot;
  icon: string;
  fallbackIcon?: string;
}
function ModelInfo({ model, icon, fallbackIcon }: ModelInfoProps) {
  // ---------------- State ----------------
  const [showEdit, setShowEdit] = useState<boolean>(false);

  const isONNX = model?.isONNX ?? false;
  const modelTypeDisplay = isONNX
    ? model?.modelTypeOnnx || model?.modelType
    : model?.modelType;
  const authorDisplay = (model?.author || "").trim();

  // ---------------- Render ----------------

  return (
    <>
      {model ? (
        <>
          <EditModelModal
            model={model}
            showModal={showEdit}
            setShowEdit={setShowEdit}
            icon={icon}
          />
          <div
            className="flex flex-col items-center text-center mb-6 p-4 rounded-xl bg-surface-container border border-outline-variant/40"
          >
            <div className="flex w-full items-start">
              <img
                src={icon}
                alt={model.name}
                onError={(e) => {
                  if (fallbackIcon && e.currentTarget.src !== fallbackIcon) {
                    e.currentTarget.src = fallbackIcon;
                  }
                }}
                className="w-28 h-28 rounded-full object-cover shadow-elevation-2 mb-3 mr-4 flex-shrink-0 border-4 border-outline-variant"
              />
              <div className="flex-grow min-w-0 text-left">
                <div className="flex items-center justify-between gap-2 mb-1">
                  <div className="flex items-center min-w-0">
                    <h3 className="text-xl font-bold break-words mr-2 text-on-surface">{model.name}</h3>
                    <button
                      onClick={() => setShowEdit(true)}
                      className="p-1.5 rounded-full focus:outline-none focus:ring-2 focus:ring-primary text-primary hover:bg-primary/10 transition-all flex-shrink-0"
                      title={t('editModelTooltip')}
                    >
                      <FontAwesomeIcon icon={faPen} className="h-4 w-4" />
                    </button>
                  </div>
                  {authorDisplay && (
                    <span
                      className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-xs font-medium bg-primary/10 text-primary border border-primary/25 max-w-[160px] flex-shrink-0"
                      title={`${t('authorLabel')}: ${authorDisplay}`}
                    >
                      <FontAwesomeIcon icon={faCopyright} className="h-3 w-3 flex-shrink-0" />
                      <span className="truncate">{authorDisplay}</span>
                    </span>
                  )}
                </div>
                <div className="space-y-1">
                  <div className="text-xs text-on-surface-variant">
                    <span className="font-semibold">{t('embedderLabel')}:</span> {formatEmbedderName(model.embedder)}
                  </div>
                  <div className="text-xs text-on-surface-variant">
                    <span className="font-semibold">{t('modelTypeLabel')}:</span> {formatModelType(modelTypeDisplay)}
                  </div>
                  <div className="text-xs text-on-surface-variant">
                    <span className="font-semibold">{t('sampleRateLabel')}:</span> {formatSampleRate(model.samplingRate, 'kHz')}
                  </div>
                  <div className="text-xs text-on-surface-variant">
                    <span className="font-semibold">{t('vocoderLabel')}:</span>{' '}
                    {formatVocoderName(model.vocoder)}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </>
      ) : (
        <div
          className="flex items-center justify-center mb-6 p-8 rounded-xl min-h-[160px] bg-surface-container border border-outline-variant/40"
        >
          <p className="italic text-center text-on-surface-variant">{t('selectModelToSeeSettings')}</p>
        </div>
      )}
    </>
  )
}

export default ModelInfo;
