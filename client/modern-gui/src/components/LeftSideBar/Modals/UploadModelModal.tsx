import { useState, useRef, ChangeEvent, useEffect } from 'react';
import { FontAwesomeIcon } from '@fortawesome/react-fontawesome';
import { faCropSimple } from '@fortawesome/free-solid-svg-icons';
import {
  ClientState,
  ModelFileKind,
  ModelUploadSetting,
  RVCModelSlot
} from '@dannadori/voice-changer-client-js';
import { CSS_CLASSES } from '../../../styles/constants';
import GenericModal from '../../Modals/GenericModal';
import ImageCropModal from '../../Modals/ImageCropModal';
import { UIContextType } from '../../../context/UIContext';
import { t } from '../../../locales';
import MD3Select from '../../Helpers/MD3Select';
import MD3Switch from '../../Helpers/MD3Switch';
import { formatEmbedderName } from '../../../utils/modelMetadata';

type ThumbnailSource = {
  src: string;
  fileName: string;
  mimeType: string;
};

type CropSession = ThumbnailSource & {
  fromFileInput: boolean;
};

export interface UploadFinalForm {
  modelName: string;
  thumbnailFile: File | null;
  voiceChangerType: string;
  files: { kind: ModelFileKind; file: File; dir: string }[];
  params: any;
  embedder: string;
}

interface UploadModelModalProps {
  appState: ClientState;
  guiState: UIContextType;
  showUpload: boolean;
  setShowUpload: (showUpload: boolean) => void;
}

function UploadModelModal({ appState, guiState, showUpload, setShowUpload }: UploadModelModalProps) {
  // ---------------- Component State ----------------
  const [uploadSettings, setUploadSettings] = useState<UploadFinalForm>({
    modelName: '',
    thumbnailFile: null,
    voiceChangerType: 'RVC',
    files: [],
    params: {},
    embedder: Object.keys(appState.serverSetting?.serverSetting?.embedders || {})[0] || 'hubert_base'
  });
  const [autoSelectModel, setAutoSelectModel] = useState<boolean>(false);

  const thumbnailInputRef = useRef<HTMLInputElement | null>(null);
  const [thumbnailPreview, setThumbnailPreview] = useState<string | null>(null);
  const [rawThumbnail, setRawThumbnail] = useState<ThumbnailSource | null>(null);
  const [cropSession, setCropSession] = useState<CropSession | null>(null);
  const [isThumbnailExpanded, setIsThumbnailExpanded] = useState(false);
  const [previewMode, setPreviewMode] = useState<'settings' | 'list'>('settings');

  // ---------------- Side Effects ----------------

  // Auto-expand thumbnail preview when selected
  useEffect(() => {
    if (thumbnailPreview) {
      setIsThumbnailExpanded(true);
    }
  }, [thumbnailPreview]);

  // ---------------- File Upload Handlers ----------------

  const handleModelFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    if (event.target.files && event.target.files[0]) {
      const file = event.target.files[0];
      const isZip = file.name.toLowerCase().endsWith('.zip');

      const newFile = { kind: 'rvcModel' as ModelFileKind, file: file, dir: '' };

      setUploadSettings((prev) => {
        const updatedFiles = prev.files.filter(
          (f) => f.kind !== 'rvcModel' && (!isZip || f.kind !== 'rvcIndex')
        );
        updatedFiles.push(newFile);
        return {
          ...prev,
          files: updatedFiles,
          modelName: file.name.replace(/\.[^/.]+$/, '')
        };
      });
    } else {
      setUploadSettings((prev) => ({
        ...prev,
        files: prev.files.filter((f) => f.kind !== 'rvcModel'),
        modelName: ''
      }));
    }
  };

  const handleIndexFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    if (event.target.files && event.target.files[0]) {
      const newFile = { kind: 'rvcIndex' as ModelFileKind, file: event.target.files[0], dir: '' };

      setUploadSettings((prev) => {
        const updatedFiles = prev.files.filter((f) => f.kind !== 'rvcIndex');
        updatedFiles.push(newFile);
        return {
          ...prev,
          files: updatedFiles
        };
      });
    } else {
      setUploadSettings((prev) => ({
        ...prev,
        files: prev.files.filter((f) => f.kind !== 'rvcIndex')
      }));
    }
  };

  const handleThumbnailFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    if (event.target.files && event.target.files[0]) {
      const file = event.target.files[0];
      const reader = new FileReader();
      reader.onloadend = () => {
        if (typeof reader.result === 'string') {
          setCropSession({
            src: reader.result,
            fileName: file.name,
            mimeType: file.type,
            fromFileInput: true
          });
        }
      };
      reader.readAsDataURL(file);
    } else {
      setUploadSettings((prev) => ({ ...prev, thumbnailFile: null }));
      setThumbnailPreview(null);
      setRawThumbnail(null);
    }
  };

  const handleOpenRecrop = () => {
    if (rawThumbnail) {
      setCropSession({
        ...rawThumbnail,
        fromFileInput: false
      });
    } else if (thumbnailPreview) {
      setCropSession({
        src: thumbnailPreview,
        fileName: uploadSettings.thumbnailFile?.name || 'thumbnail.png',
        mimeType: uploadSettings.thumbnailFile?.type || 'image/png',
        fromFileInput: false
      });
    }
  };

  const handleCropConfirm = (croppedFile: File, previewUrl: string) => {
    if (cropSession?.fromFileInput) {
      setRawThumbnail({
        src: cropSession.src,
        fileName: cropSession.fileName,
        mimeType: cropSession.mimeType
      });
    }
    setUploadSettings((prev) => ({ ...prev, thumbnailFile: croppedFile }));
    setThumbnailPreview(previewUrl);
    setIsThumbnailExpanded(true);
    setCropSession(null);
  };

  const handleCropCancel = () => {
    if (cropSession?.fromFileInput && thumbnailInputRef.current) {
      thumbnailInputRef.current.value = '';
    }
    setCropSession(null);
  };

  // ---------------- Modal Actions ----------------

  const handleUploadCloseModal = () => {
    if (!appState.serverSetting.isUploading) {
      setShowUpload(false);
      setUploadSettings({
        modelName: '',
        thumbnailFile: null,
        voiceChangerType: 'RVC',
        files: [],
        params: {},
        embedder: Object.keys(appState.serverSetting?.serverSetting?.embedders || {})[0] || 'hubert_base'
      });
      setAutoSelectModel(false);
      setThumbnailPreview(null);
      setRawThumbnail(null);
      setCropSession(null);
      setIsThumbnailExpanded(false);
      if (thumbnailInputRef.current) {
        thumbnailInputRef.current.value = '';
      }
    }
  };

  const handleUploadModal = async () => {
    if (!uploadSettings.files) {
      guiState.showError(t('modelUploadSelectFile'), 'Error');
      return;
    }
    const trimmedModelName = uploadSettings.modelName.trim();
    if (!trimmedModelName) {
      guiState.showError(t('modelUploadEnterName'), 'Error');
      return;
    }

    try {
      const renameWithExt = (f: File, bn: string) => {
        const dotPos = f.name.lastIndexOf('.');
        const ext = dotPos >= 0 ? f.name.substring(dotPos).toLowerCase() : '';
        const newName = `${bn}${ext}`;
        return new File([f], newName, { type: f.type, lastModified: f.lastModified });
      };

      const modelEntry = uploadSettings.files.find((f) => f.kind === 'rvcModel');
      const indexEntry = uploadSettings.files.find((f) => f.kind === 'rvcIndex');

      const filesForUpload: { kind: ModelFileKind; file: File; dir: string }[] = [];
      if (modelEntry) {
        filesForUpload.push({
          kind: 'rvcModel' as ModelFileKind,
          file: renameWithExt(modelEntry.file, 'model'),
          dir: ''
        });
      }
      if (indexEntry) {
        filesForUpload.push({
          kind: 'rvcIndex' as ModelFileKind,
          file: renameWithExt(indexEntry.file, 'model'),
          dir: ''
        });
      }

      const uploadSettingsData: ModelUploadSetting = {
        voiceChangerType: 'RVC',
        files: filesForUpload,
        params: { name: trimmedModelName },
        embedder: uploadSettings.embedder
      };

      console.log('Uploading model with settings:', uploadSettingsData);
      const serverInfo = await appState.serverSetting.uploadModel(uploadSettingsData);

      const uploadedModelId = serverInfo?.uploadedModelId;
      const uploadedModel = uploadedModelId
        ? serverInfo?.modelSlots?.find((m) => m.modelId === uploadedModelId)
        : undefined;
      const hasModelFile = uploadedModel && 'modelFile' in uploadedModel && uploadedModel.modelFile;

      if (uploadedModelId && hasModelFile) {
        console.log('Model uploaded successfully.');

        if (uploadSettings.thumbnailFile) {
          console.log(`Uploading icon to model ${uploadedModelId}...`);
          const thumb = uploadSettings.thumbnailFile;
          const dotPos = thumb.name.lastIndexOf('.');
          const extOnly = dotPos >= 0 ? thumb.name.substring(dotPos + 1).toLowerCase() : '';
          const thumbName = extOnly ? `thumbnail.${extOnly}` : 'thumbnail';
          const renamedThumb = new File([thumb], thumbName, { type: thumb.type, lastModified: thumb.lastModified });
          await appState.serverSetting.uploadAssets(uploadedModelId, 'iconFile', renamedThumb);
          console.log('Icon uploaded.');
        }

        guiState.bumpAssetVersion();
        guiState.showError(t('modelUploadSuccess'), 'Confirm');

        if (autoSelectModel) {
          guiState.startLoading(t('loadingSwappingModel') + uploadSettings.modelName);
          await appState.serverSetting.updateServerSettings({
            ...appState.serverSetting.serverSetting,
            activeModelId: uploadedModelId
          });
          guiState.stopLoading();
        }
      } else {
        console.error('Model upload failed - no model file found after upload');
        guiState.showError(t('modelUploadFailed'), 'Error');
        return;
      }

      handleUploadCloseModal();
    } catch (error) {
      console.error('Error uploading model:', error);
      guiState.showError(
        `Error uploading model: ${error instanceof Error ? error.message : String(error)}`,
        'Error'
      );
    }
  };

  // ---------------- Component Render ----------------

  const embedders = appState.serverSetting?.serverSetting?.embedders || {};
  const downloadedEmbedders = Object.entries(embedders).filter(([_, embedder]) => embedder.downloaded === true);
  const embedderOptions =
    downloadedEmbedders.length === 0
      ? [{ value: '', label: t('noDownloadedEmbedders') }]
      : downloadedEmbedders.map(([key, embedder]) => ({
          value: key,
          label: formatEmbedderName(key, embedder.name)
        }));

  return (
    <>
      <GenericModal
      isOpen={showUpload}
      onClose={handleUploadCloseModal}
      title={t('uploadModelTitle')}
      closeOnOutsideClick={false}
      primaryButton={{
        text: `${
          appState.serverSetting.isUploading
            ? `${t('uploadingLabel')} (${appState.serverSetting.uploadProgress.toFixed(1)}%)`
            : t('uploadLabel')
        }`,
        onClick: handleUploadModal,
        className:
          'bg-primary text-on-primary hover:shadow-elevation-1 rounded-full px-6 py-2.5 font-semibold text-xs active:scale-97 transition-all',
        disabled: appState.serverSetting.isUploading
      }}
      secondaryButton={{
        text: t('cancelLabel'),
        onClick: handleUploadCloseModal,
        className:
          'border border-outline text-primary hover:bg-primary/8 rounded-full px-6 py-2.5 font-semibold text-xs active:scale-97 transition-all',
        disabled: appState.serverSetting.isUploading
      }}
    >
      <div className="space-y-4 pt-1 max-h-[70vh] overflow-y-auto pr-1.5">
        {/* Main model file input */}
        <div>
          <label htmlFor="modelFile" className={CSS_CLASSES.label}>
            {t('modelFileLabel')}
          </label>
          <input
            type="file"
            id="modelFile"
            accept=".pth,.safetensors,.onnx,.zip"
            onChange={handleModelFileChange}
            className={CSS_CLASSES.fileInput}
            disabled={appState.serverSetting.isUploading}
          />
        </div>

        {/* Model configuration options */}
        {uploadSettings.files.find((x) => x.kind === 'rvcModel') && (
          <div className="space-y-4 pl-3 border-l-2 border-outline-variant animate-fadeIn">
            {/* Model name input */}
            <div className="space-y-1">
              <label htmlFor="modelName" className={CSS_CLASSES.label}>
                {t('modelNameLabel')}
              </label>
              <input
                type="text"
                id="modelName"
                value={uploadSettings.modelName}
                onChange={(e) => setUploadSettings((prev) => ({ ...prev, modelName: e.target.value }))}
                className={CSS_CLASSES.input}
                placeholder={t('enterModelNamePlaceholder')}
                disabled={appState.serverSetting.isUploading}
              />
            </div>

            {/* Embedder selection */}
            <div>
              <MD3Select
                id="embedderType"
                label={t('embedderTypeLabel')}
                value={uploadSettings.embedder}
                onChange={(e) => setUploadSettings((prev) => ({ ...prev, embedder: e.target.value }))}
                options={embedderOptions}
                disabled={appState.serverSetting.isUploading}
              />
            </div>
          </div>
        )}

        {/* Optional index file */}
        <div>
          <label htmlFor="indexFile" className={CSS_CLASSES.label}>
            {t('indexFileLabel')}
          </label>
          <input
            type="file"
            id="indexFile"
            accept=".index"
            onChange={handleIndexFileChange}
            className={CSS_CLASSES.fileInput}
            disabled={appState.serverSetting.isUploading}
          />
        </div>

        {/* Optional thumbnail image */}
        <div>
          <label htmlFor="thumbnailFile" className={CSS_CLASSES.label}>
            {t('thumbnailImageLabel')}
          </label>
          <input
            ref={thumbnailInputRef}
            type="file"
            id="thumbnailFile"
            accept="image/*"
            onChange={handleThumbnailFileChange}
            className={CSS_CLASSES.fileInput}
            disabled={appState.serverSetting.isUploading}
          />
        </div>

        {/* Thumbnail preview section */}
        {thumbnailPreview && (
          <div className="space-y-3 pt-1">
            <button
              type="button"
              onClick={() => setIsThumbnailExpanded(!isThumbnailExpanded)}
              className="flex items-center justify-between w-full text-xs font-semibold text-on-surface hover:text-primary transition-colors disabled:opacity-50"
              disabled={appState.serverSetting.isUploading}
            >
              <span>{t('previewThumbnailLabel')}</span>
              <svg
                className={`ml-2 h-4 w-4 transition-transform duration-200 ${
                  isThumbnailExpanded ? 'rotate-180' : ''
                }`}
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
              >
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M19 9l-7 7-7-7" />
              </svg>
            </button>

            {isThumbnailExpanded && (
              <div className="space-y-4 p-4 bg-surface-container-low rounded-lg border border-outline-variant animate-fadeIn">
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <span className="text-xs font-bold text-on-surface-variant uppercase tracking-wider">
                    {t('previewShapeLabel')}
                  </span>
                  <div className="flex items-center space-x-2">
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleOpenRecrop();
                      }}
                      className="inline-flex items-center gap-1.5 px-3 py-1 text-[10px] font-semibold rounded-full border border-outline-variant text-primary hover:bg-primary/10 transition-all"
                      disabled={appState.serverSetting.isUploading}
                    >
                      <FontAwesomeIcon icon={faCropSimple} className="h-3 w-3" />
                      <span>{t('recropImageButton')}</span>
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setPreviewMode('settings');
                      }}
                      className={`px-3 py-1 text-[10px] font-semibold rounded-full transition-all ${
                        previewMode === 'settings'
                          ? 'bg-secondary-container text-on-secondary-container shadow-elevation-1'
                          : 'text-on-surface-variant hover:bg-surface-variant/20'
                      }`}
                      disabled={appState.serverSetting.isUploading}
                    >
                      {t('circularLabel')}
                    </button>
                    <button
                      type="button"
                      onClick={(e) => {
                        e.stopPropagation();
                        setPreviewMode('list');
                      }}
                      className={`px-3 py-1 text-[10px] font-semibold rounded-full transition-all ${
                        previewMode === 'list'
                          ? 'bg-secondary-container text-on-secondary-container shadow-elevation-1'
                          : 'text-on-surface-variant hover:bg-surface-variant/20'
                      }`}
                      disabled={appState.serverSetting.isUploading}
                    >
                      {t('roundedLabel')}
                    </button>
                  </div>
                </div>

                <div className="flex items-center justify-center p-2">
                  <div
                    className={`transition-all duration-200 ${
                      previewMode === 'settings'
                        ? 'w-24 h-24 rounded-full p-1 border border-outline-variant'
                        : 'w-24 h-24 rounded-xl p-1 border border-outline-variant'
                    } bg-surface-container-high overflow-hidden shadow-inner`}
                  >
                    <img
                      src={thumbnailPreview}
                      alt="Thumbnail preview"
                      className={`w-full h-full object-cover ${
                        previewMode === 'settings' ? 'rounded-full' : 'rounded-lg'
                      }`}
                    />
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {/* Auto-select model after upload */}
        <div className="pt-2">
          <MD3Switch
            id="auto-select"
            checked={autoSelectModel}
            onChange={setAutoSelectModel}
            label={t('selectModelAfterUploadLabel')}
          />
        </div>
      </div>
    </GenericModal>
    <ImageCropModal
      isOpen={Boolean(cropSession)}
      imageSrc={cropSession?.src || null}
      fileName={cropSession?.fileName}
      mimeType={cropSession?.mimeType}
      initialShape={previewMode === 'settings' ? 'circular' : 'rounded'}
      onCancel={handleCropCancel}
      onConfirm={handleCropConfirm}
    />
    </>
  );
}

export default UploadModelModal;
