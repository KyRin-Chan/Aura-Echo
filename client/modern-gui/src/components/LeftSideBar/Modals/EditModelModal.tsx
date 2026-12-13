import { JSX, useEffect, useState, useRef, ChangeEvent } from 'react';
import { FontAwesomeIcon } from '@fortawesome/react-fontawesome';
import { faCropSimple } from '@fortawesome/free-solid-svg-icons';
import GenericModal from '../../Modals/GenericModal';
import ImageCropModal from '../../Modals/ImageCropModal';
import { CSS_CLASSES } from '../../../styles/constants';
import { RVCModelSlot } from '@dannadori/voice-changer-client-js';
import { useAppState } from '../../../context/AppContext';
import { useUIContext } from '../../../context/UIContext';
import MD3Select from '../../Helpers/MD3Select';
import { t } from '../../../locales';
import { withCacheBuster } from '../../../utils/cacheBuster';
import { formatEmbedderName } from '../../../utils/modelMetadata';

type ThumbnailSource = {
  src: string;
  fileName: string;
  mimeType: string;
};

type CropSession = ThumbnailSource & {
  fromFileInput: boolean;
};

type EditFormState = {
  modelName: string;
  thumbnailFile: File | null;
  embedder: string;
};

interface EditModelModalProps {
  model: RVCModelSlot;
  showModal: boolean;
  setShowEdit: (show: boolean) => void;
  modelDir?: string;
  icon?: string;
}

function EditModelModal({ model, showModal, setShowEdit, modelDir, icon }: EditModelModalProps): JSX.Element {
  // ---------------- State ----------------
  const appState = useAppState();
  const guiState = useUIContext();

  const [form, setForm] = useState<EditFormState>({
    modelName: model.name || '',
    thumbnailFile: null,
    embedder: (model as any).embedder || (Object.values(appState.serverSetting.serverSetting.embedders || {})[0]?.name || '')
  });

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [thumbnailPreview, setThumbnailPreview] = useState<string | null>(null);
  const [rawThumbnail, setRawThumbnail] = useState<ThumbnailSource | null>(null);
  const [cropSession, setCropSession] = useState<CropSession | null>(null);
  const [isThumbnailExpanded, setIsThumbnailExpanded] = useState(false);
  const [previewMode, setPreviewMode] = useState<'settings' | 'list'>('settings');

  // Auto-expand thumbnail on select
  useEffect(() => {
    if (thumbnailPreview) setIsThumbnailExpanded(true);
  }, [thumbnailPreview]);

  // Prefill thumbnail preview from existing icon if available
  useEffect(() => {
    if (!showModal) return;
    if (form.thumbnailFile) return; // user selected new file
    let currentIcon = icon || '';
    if (!currentIcon && model.iconFile && model.iconFile.length > 0) {
      const last = model.iconFile.split(/[\\/\\]/).pop() as string;
      currentIcon = withCacheBuster(`/model_dir/${model.modelId}/${last}`, guiState.modelAssetVersions[model.modelId] ?? guiState.assetVersion);
    }
    setThumbnailPreview(currentIcon || null);
  }, [showModal, icon, model.iconFile, model.modelId, guiState.assetVersion, guiState.modelAssetVersions]);

  // ---------------- Handlers ----------------
  const resetCropAndFileState = () => {
    setRawThumbnail(null);
    setCropSession(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleCancel = () => {
    if (!appState.serverSetting.isUploading) {
      setShowEdit(false);
      setForm({ modelName: model.name || '', thumbnailFile: null, embedder: (model as any).embedder || 'hubert_base' });
      setThumbnailPreview(null);
      resetCropAndFileState();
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
      setForm((prev) => ({ ...prev, thumbnailFile: null }));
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
      const fallbackName = model.iconFile?.split(/[\\/]/).pop() || 'thumbnail.png';
      const isJpeg = fallbackName.toLowerCase().endsWith('.jpg') || fallbackName.toLowerCase().endsWith('.jpeg');
      setCropSession({
        src: thumbnailPreview,
        fileName: fallbackName,
        mimeType: isJpeg ? 'image/jpeg' : 'image/png',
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
    setForm((prev) => ({ ...prev, thumbnailFile: croppedFile }));
    setThumbnailPreview(previewUrl);
    setIsThumbnailExpanded(true);
    setCropSession(null);
  };

  const handleCropCancel = () => {
    if (cropSession?.fromFileInput && fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    setCropSession(null);
  };

  const handleSave = async () => {
    const trimmedName = form.modelName.trim();
    if (!trimmedName) {
      guiState.showError(t('modelUploadEnterName'), 'Error');
      return;
    }
    try {
      if (form.thumbnailFile) {
        const thumb = form.thumbnailFile;
        const dotPos = thumb.name.lastIndexOf('.');
        const extOnly = dotPos >= 0 ? thumb.name.substring(dotPos + 1).toLowerCase() : '';
        const thumbName = extOnly ? `thumbnail.${extOnly}` : 'thumbnail';
        const renamedThumb = new File([thumb], thumbName, { type: thumb.type, lastModified: thumb.lastModified });
        await appState.serverSetting.uploadAssets(model.modelId, 'iconFile', renamedThumb);
      }
    } catch (e) {
      console.warn('Thumbnail upload failed (continuing):', e);
    }

    try {
      await appState.serverSetting.updateModelInfo(model.modelId, 'name', trimmedName);
    } catch (e) {
      console.warn('Name update failed (continuing):', e);
    }
    try {
      await appState.serverSetting.updateModelInfo(model.modelId, 'embedder', form.embedder);
    } catch (e) {
      console.warn('Embedder update failed (continuing):', e);
    }

    await appState.serverSetting.reloadServerInfo();
    guiState.bumpAssetVersion(model.modelId);
    guiState.showError(t('modelUpdateSuccess'), 'Confirm');
    setForm((prev) => ({ ...prev, thumbnailFile: null }));
    resetCropAndFileState();
    setShowEdit(false);
  };

  // ---------------- Render ----------------

  const embedders = appState.serverSetting.serverSetting.embedders || {};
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
      isOpen={showModal}
      onClose={handleCancel}
      title={`${t('editModelTooltip')} - ${model.name}`}
      closeOnOutsideClick={false}
      primaryButton={{
        text: `${
          appState.serverSetting.isUploading
            ? `${t('savingProgressLabel')} (${appState.serverSetting.uploadProgress.toFixed(1)}%)`
            : t('saveLabel')
        }`,
        onClick: handleSave,
        className:
          'bg-primary text-on-primary hover:shadow-elevation-1 rounded-full px-6 py-2.5 font-semibold text-xs active:scale-97 transition-all',
        disabled: appState.serverSetting.isUploading
      }}
      secondaryButton={{
        text: t('cancelLabel'),
        onClick: handleCancel,
        className:
          'border border-outline text-primary hover:bg-primary/8 rounded-full px-6 py-2.5 font-semibold text-xs active:scale-97 transition-all',
        disabled: appState.serverSetting.isUploading
      }}
    >
      <div className="space-y-4 pt-1 max-h-[70vh] overflow-y-auto pr-1.5">
        {/* Model name and embedder */}
        <div className="space-y-4 pl-3 border-l-2 border-outline-variant">
          <div className="space-y-1">
            <label htmlFor="editModelName" className={CSS_CLASSES.label}>
              {t('modelNameLabel')}
            </label>
            <input
              type="text"
              id="editModelName"
              value={form.modelName}
              onChange={(e) => setForm({ ...form, modelName: e.target.value })}
              className={CSS_CLASSES.input}
              placeholder={t('enterModelNamePlaceholder')}
              disabled={appState.serverSetting.isUploading}
            />
          </div>

          <div>
            <MD3Select
              id="editEmbedder"
              label={t('embedderTypeLabel')}
              value={form.embedder}
              onChange={(e) => setForm({ ...form, embedder: e.target.value })}
              options={embedderOptions}
              disabled={appState.serverSetting.isUploading}
            />
          </div>
        </div>

        {/* Thumbnail file */}
        <div>
          <label htmlFor="editThumbnailFile" className={CSS_CLASSES.label}>
            {t('thumbnailImageLabel')}
          </label>
          <input
            ref={fileInputRef}
            type="file"
            id="editThumbnailFile"
            accept="image/*"
            onChange={handleThumbnailFileChange}
            className={CSS_CLASSES.fileInput}
            disabled={appState.serverSetting.isUploading}
          />
        </div>

        {/* Thumbnail preview */}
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
                      <span>{rawThumbnail || form.thumbnailFile ? t('recropImageButton') : t('cropImageButton')}</span>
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

export default EditModelModal;
