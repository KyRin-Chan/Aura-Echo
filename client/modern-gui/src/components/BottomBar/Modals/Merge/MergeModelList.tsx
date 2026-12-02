import { JSX } from 'react';
import { RVCModelSlot } from '@dannadori/voice-changer-client-js';
import MD3Checkbox from '../../../Helpers/MD3Checkbox';
import MD3Slider from '../../../Helpers/MD3Slider';
import { t } from '../../../../locales';
import { useUIContext } from '../../../../context/UIContext';
import { withCacheBuster } from '../../../../utils/cacheBuster';
import { generateInitialPlaceholder } from '../../../../scripts/usePlaceholder';
import {
  formatEmbedderName,
  formatSampleRate,
  formatVocoderName,
} from '../../../../utils/modelMetadata';

interface ModelMergeInfo {
  slot: RVCModelSlot;
  percentage: number;
}

interface MergeModelListProps {
  models: RVCModelSlot[];
  selectedModels: ModelMergeInfo[];
  onModelToggle: (slot: RVCModelSlot) => void;
  onPercentageChange: (modelId: string, percentage: number) => void;
  modelDir: string;
}

function MergeModelList({
  models,
  selectedModels,
  onModelToggle,
  onPercentageChange,
  modelDir
}: MergeModelListProps): JSX.Element {
  const { assetVersion } = useUIContext();

  // ---------------- Functions ----------------

  // Check if a model is selected
  const isModelSelected = (slot: RVCModelSlot) => {
    return selectedModels.some((m) => m.slot.modelId === slot.modelId);
  };

  // Get model percentage
  const getModelPercentage = (slot: RVCModelSlot) => {
    const found = selectedModels.find((m) => m.slot.modelId === slot.modelId);
    return found ? found.percentage : 50;
  };

  // Handle model card click
  const handleModelCardClick = (model: RVCModelSlot) => {
    const isSelected = isModelSelected(model);
    if (!isSelected) {
      onModelToggle(model);
    }
  };

  // ---------------- Render ----------------

  return (
    <div className="space-y-3">
      <h4 className="text-sm font-bold text-on-surface uppercase tracking-wider pl-1">{t('availableModelsLabel')}</h4>

      {models.length === 0 ? (
        <div className="text-center py-12 text-on-surface-variant/60 italic bg-surface-container-low rounded-lg border border-outline-variant text-sm">
          <p>{t('noModelsMatchFilter')}</p>
        </div>
      ) : (
        <div className="space-y-2">
          {models.map((model) => {
            const isSelected = isModelSelected(model);
            const percentage = getModelPercentage(model);
            const icon =
              model.iconFile.length > 0
                ? withCacheBuster('/model_dir/' + model.modelId + '/' + model.iconFile.split(/[\/\\]/).pop(), assetVersion)
                : '';
            const placeholder = generateInitialPlaceholder(model.name, { size: 36 });

            return (
              <div
                key={model.modelId}
                className={`p-3 rounded-lg border transition-all duration-150 ${
                  isSelected
                    ? 'bg-primary/8 border-primary shadow-elevation-1'
                    : 'bg-surface-container-low border-outline-variant hover:border-outline hover:bg-primary/4 cursor-pointer'
                }`}
                onClick={() => handleModelCardClick(model)}
              >
                <div className="flex items-center justify-between mb-2">
                  <div className="flex items-center space-x-3">
                    <div onClick={(e) => e.stopPropagation()}>
                      <MD3Checkbox checked={isSelected} onChange={() => onModelToggle(model)} />
                    </div>
                    <img
                      src={icon.length > 0 ? icon : placeholder}
                      alt={model.name}
                      onError={(e) => {
                        if (e.currentTarget.src !== placeholder) {
                          e.currentTarget.src = placeholder;
                        }
                      }}
                      className="w-9 h-9 rounded-md object-cover flex-shrink-0 border border-outline-variant/30"
                    />
                    <div>
                      <div className="font-semibold text-on-surface text-sm">
                        {model.name || `Model ${model.modelId}`}
                      </div>
                      <div className="text-[11px] text-on-surface-variant">
                        {formatEmbedderName(model.embedder)} • {formatSampleRate(model.samplingRate, 'kHz')} •{' '}
                        {model.voiceChangerType || 'RVC'}
                        {model.version || '1'} • {formatVocoderName(model.vocoder)}
                      </div>
                    </div>
                  </div>

                  {isSelected && (
                    <div className="text-sm font-semibold text-primary ml-2">{percentage}%</div>
                  )}
                </div>

                {isSelected && (
                  <div className="mt-3.5 px-1.5" onClick={(e) => e.stopPropagation()}>
                    <MD3Slider
                      min={0}
                      max={100}
                      step={1}
                      value={percentage}
                      onChange={(val) => onPercentageChange(model.modelId, val)}
                    />
                    <div className="flex justify-between text-[10px] text-on-surface-variant font-semibold mt-1">
                      <span>0%</span>
                      <span>50%</span>
                      <span>100%</span>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}

      {selectedModels.length > 0 && (
        <div className="pt-3 border-t border-outline-variant flex justify-between items-center text-xs text-on-surface-variant font-semibold px-1">
          <div>{t('selectedCountLabel')}<span className="text-primary font-bold">{selectedModels.length}</span></div>
          <div>{t('totalWeightLabel')}<span className="text-primary font-bold">{selectedModels.reduce((sum, m) => sum + m.percentage, 0)}%</span></div>
        </div>
      )}
    </div>
  );
}

export default MergeModelList;