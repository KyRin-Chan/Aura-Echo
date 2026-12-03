import { useState, JSX } from 'react';
import { ClientState, ModelFileKind, ModelUploadSetting, RVCModelSlot, VoiceChangerType } from '@dannadori/voice-changer-client-js';
import { CSS_CLASSES } from '../../../../styles/constants';
import GenericModal from '../../../Modals/GenericModal';
import { UIContextType } from '../../../../context/UIContext';
import MergeFilter from './MergeFilter';
import { t } from '../../../../locales';
import MergeModelList from './MergeModelList';
import MergeConfiguration from './MergeConfiguration';
import { fetchNoCache } from '../../../../utils/cacheBuster';
import { normalizeVocoderType } from '../../../../utils/modelMetadata';

interface ModelMergeInfo {
  slot: RVCModelSlot;
  percentage: number;
}

interface MergeLabModalProps {
  appState: ClientState;
  guiState: UIContextType;
  showMerge: boolean;
  setShowMerge: (showMerge: boolean) => void;
}

function MergeLabModal({ appState, guiState, showMerge, setShowMerge }: MergeLabModalProps): JSX.Element {
  // ---------------- States ----------------

  const [sampleRate, setSampleRate] = useState<number>(40000);
  const [selectedEmbedder, setSelectedEmbedder] = useState<string>('hubert_base');
  const [selectedVocoder, setSelectedVocoder] = useState<string>('embedded');
  const [searchText, setSearchText] = useState<string>('');
  const [selectedModels, setSelectedModels] = useState<ModelMergeInfo[]>([]);

  // Merge configuration state
  const [downloadModel, setDownloadModel] = useState<boolean>(true);
  const [saveToModelList, setSaveToModelList] = useState<boolean>(false);

  // ---------------- Functions ----------------

  // Get filtered models
  const getFilteredModels = (): RVCModelSlot[] => {
    if (!appState.serverSetting.serverSetting.modelSlots) return [];

    return appState.serverSetting.serverSetting.modelSlots.filter((slot: RVCModelSlot) => {
      if (!slot.name || slot.name.length === 0) return false;

      if (slot.samplingRate && slot.samplingRate !== sampleRate) return false;

      if (slot.embedder && slot.embedder !== selectedEmbedder) return false;

      if (normalizeVocoderType(slot.vocoder) !== selectedVocoder) return false;

      if (searchText && !slot.name.toLowerCase().includes(searchText.toLowerCase())) return false;

      return true;
    });
  };

  // ---------------- Handlers ----------------

  // Handle filter change
  const handleFilterChange = () => {
    setSelectedModels([]);
  };

  // Handle model toggle
  const handleModelToggle = (slot: RVCModelSlot) => {
    const isSelected = selectedModels.some(m => m.slot.modelId === slot.modelId);

    if (isSelected) {
      setSelectedModels(selectedModels.filter(m => m.slot.modelId !== slot.modelId));
    } else {
      setSelectedModels([...selectedModels, { slot, percentage: 50 }]);
    }
  };

  // Handle percentage change
  const handlePercentageChange = (modelId: string, percentage: number) => {
    setSelectedModels(selectedModels.map(m =>
      m.slot.modelId === modelId
        ? { ...m, percentage }
        : m
    ));
  };

  // Handle close
  const handleClose = () => {
    if (appState.serverSetting.isUploading) return;
    setShowMerge(false);
    setSelectedModels([]);
    setSelectedEmbedder('hubert_base');
    setSelectedVocoder('embedded');
    setSampleRate(40000);
    setSearchText('');
    setDownloadModel(true);
    setSaveToModelList(false);
  };

  // Handle merge
  const handleMerge = async () => {
    try {
      if (downloadModel || saveToModelList) {
        // Handle file operations efficiently - fetch once if needed
        let mergedModelBlob: Blob | null = null;

        // Get a list of selected models for merging
        const validMergeElements = selectedModels.filter((x) => {
          return x.percentage > 0;
        });

        // Start the merge process
        await appState.serverSetting.mergeModel({
          voiceChangerType: VoiceChangerType.RVC,
          command: "mix",
          files: validMergeElements.map(x => ({
            modelId: x.slot.modelId,
            strength: x.percentage / 100
          })),
        });

        guiState.showError(t('modelsMergedSuccess'), 'Confirm');

        // Fetch the merged model file once
        const response = await fetchNoCache("/tmp/merged.pth");
        mergedModelBlob = await response.blob();

        // Download to local drive if requested
        if (downloadModel) {
          const url = URL.createObjectURL(mergedModelBlob);
          const a = document.createElement("a");
          a.href = url;
          a.download = "merged.pth";
          document.body.appendChild(a);
          a.click();
          document.body.removeChild(a);
          URL.revokeObjectURL(url); // Clean up
          guiState.showError(t('modelsDownloadedSuccess'), 'Confirm');
        }

        // Upload to model list if requested
        if (saveToModelList) {
          // Create a File object from the already fetched blob
          const mergedModelFile = new File([mergedModelBlob], "merged.pth", { type: "application/octet-stream" });

          const uploadSettingsData: ModelUploadSetting & { embedder: string } = {
            voiceChangerType: VoiceChangerType.RVC,
            files: [{ kind: "rvcModel" as ModelFileKind, file: mergedModelFile, dir: "" }],
            params: {},
            embedder: selectedEmbedder
          };

          await appState.serverSetting.uploadModel(uploadSettingsData);
          guiState.showError(t("mergeSuccess"), 'Confirm');
          handleClose();
        }
      } else {
        guiState.showError(t("mergeNoAction"), 'Error');
      }
    } catch (error) {
      console.error('Error merging models:', error);
      guiState.showError(`${t("mergeError")}${error instanceof Error ? error.message : String(error)}`, 'Error');
    }
  };

  // ---------------- Render ----------------

  const filteredModels = getFilteredModels();

  return (
    <GenericModal
      isOpen={showMerge}
      onClose={handleClose}
      title={t('mergeLabTitle')}
      closeOnOutsideClick={false}
      primaryButton={{
        text: `${appState.serverSetting.isUploading ? `${t('mergingLabel')} (${appState.serverSetting.uploadProgress.toFixed(1)}%)` : t('mergeActionBtn')}`,
        onClick: handleMerge,
        disabled: ((selectedModels.length === 0) || appState.serverSetting.isUploading),
        className: CSS_CLASSES.modalPrimaryButton,
      }}
      secondaryButton={{
        text: t('closeLabel'),
        onClick: handleClose,
        className: CSS_CLASSES.modalSecondaryButton,
        disabled: appState.serverSetting.isUploading
      }}
    >
      <div className="space-y-6 max-h-[60vh] overflow-y-auto pr-2">
        <MergeFilter
          embedders={appState.serverSetting.serverSetting.embedders}
          sampleRate={sampleRate}
          setSampleRate={setSampleRate}
          selectedEmbedder={selectedEmbedder}
          setSelectedEmbedder={setSelectedEmbedder}
          selectedVocoder={selectedVocoder}
          setSelectedVocoder={setSelectedVocoder}
          searchText={searchText}
          setSearchText={setSearchText}
          onFilterChange={handleFilterChange}
        />

        <MergeConfiguration
          downloadModel={downloadModel}
          setDownloadModel={setDownloadModel}
          saveToModelList={saveToModelList}
          setSaveToModelList={setSaveToModelList}
        />

        <MergeModelList
          models={filteredModels}
          selectedModels={selectedModels}
          onModelToggle={handleModelToggle}
          onPercentageChange={handlePercentageChange}
          modelDir={appState.serverSetting.serverSetting.voiceChangerParams.model_dir}
        />
      </div>
    </GenericModal>
  );
}

export default MergeLabModal; 