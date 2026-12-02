import { JSX } from 'react';
import { FontAwesomeIcon } from '@fortawesome/react-fontawesome';
import { faCog } from '@fortawesome/free-solid-svg-icons';
import MD3Switch from '../../../Helpers/MD3Switch';
import { t } from '../../../../locales';

interface MergeConfigurationProps {
  downloadModel: boolean;
  setDownloadModel: (download: boolean) => void;
  saveToModelList: boolean;
  setSaveToModelList: (save: boolean) => void;
}

function MergeConfiguration({
  downloadModel,
  setDownloadModel,
  saveToModelList,
  setSaveToModelList,
}: MergeConfigurationProps): JSX.Element {
  // ---------------- Render ----------------

  return (
    <div className="space-y-4 p-4 bg-surface-container-low rounded-lg border border-outline-variant">
      <div className="flex justify-between items-center pb-2 border-b border-outline-variant/30">
        <h4 className="text-sm font-bold text-on-surface uppercase tracking-wider">{t('mergeOptionsLabel')}</h4>
        <FontAwesomeIcon icon={faCog} className="h-4 w-4 text-primary" />
      </div>

      <div className="space-y-3.5">
        <MD3Switch
          id="download-model"
          checked={downloadModel}
          onChange={setDownloadModel}
          label={t('downloadMergedModelLabel')}
        />

        <MD3Switch
          id="save-model-list"
          checked={saveToModelList}
          onChange={setSaveToModelList}
          label={t('saveToModelListLabel')}
        />
      </div>
    </div>
  );
}

export default MergeConfiguration;