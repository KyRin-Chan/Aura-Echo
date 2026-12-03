import { ClientState, ModelSlotUnion, RVCModelSlot, VoiceChangerType } from "@dannadori/voice-changer-client-js";
import { faFilter, faSearch, faSort, faTimes, faArrowUpAZ, faArrowDownAZ } from "@fortawesome/free-solid-svg-icons";
import { FontAwesomeIcon } from "@fortawesome/react-fontawesome";
import { useMemo, useState, useEffect } from "react";
import { CSS_CLASSES } from "../../styles/constants";
import MD3Select from "../Helpers/MD3Select";
import { t } from "../../locales";
import { formatEmbedderName, formatVocoderName, normalizeVocoderType, VocoderType } from "../../utils/modelMetadata";

interface ModelFilterProps {
  appState: ClientState;
  setFilteredAndSortedModels: (models: RVCModelSlot[]) => void;
  setIsDragSortEnabled?: (enabled: boolean) => void;
}

type SortOption = 'custom' | 'name';
type SampleRateFilter = number | 'All';

function ModelFilter({ appState, setFilteredAndSortedModels, setIsDragSortEnabled }: ModelFilterProps) {
  const sortOptions = [
    { value: 'custom', label: t('sortCustomOption') },
    { value: 'name', label: t('sortNameOption') }
  ];
  // ---------------- State ----------------
  const [searchTerm, setSearchTerm] = useState('');
  const [currentSort, setCurrentSort] = useState<SortOption>('custom');
  const [vocoderFilter, setVocoderFilter] = useState<string>('All');
  const [rateFilter, setRateFilter] = useState<SampleRateFilter>('All');
  const [embedderFilter, setEmbedderFilter] = useState<string>('All');
  const [isSortFilterVisible, setIsSortFilterVisible] = useState(false);
  const [sortDirection, setSortDirection] = useState<'asc' | 'desc'>('asc');

  // ---------------- Hooks ----------------

  // Extract and validate RVC models from server state (preserving server order)
  const localModels: RVCModelSlot[] = useMemo(() => {
    if (appState.serverSetting?.serverSetting?.modelSlots) {
      return appState.serverSetting.serverSetting.modelSlots.filter(
        (slot: ModelSlotUnion): slot is RVCModelSlot =>
          slot.voiceChangerType === VoiceChangerType.RVC &&
          slot.name !== '' &&
          typeof slot.modelId === 'string' &&
          slot.modelId.length > 0
      );
    }
    return [];
  }, [appState.serverSetting?.serverSetting?.modelSlots]);

  // Generate dynamic filter options based on available models
  const vocoderOptions = useMemo(() => {
    const vocoders = new Set<VocoderType>();
    localModels.forEach((model) => {
      vocoders.add(normalizeVocoderType(model.vocoder));
    });
    const order: VocoderType[] = ['embedded', 'refinegan', 'refinegan_next'];
    return ['All', ...order.filter((v) => vocoders.has(v))];
  }, [localModels]);

  // Extract unique sample rates from models and sort numerically
  const sampleRateOptions = useMemo(() => {
    const rates = new Set<number>();
    localModels.forEach((model) => {
      if (model.samplingRate) {
        rates.add(model.samplingRate);
      }
    });
    return ['All' as SampleRateFilter, ...Array.from(rates).sort((a, b) => a - b)];
  }, [localModels]);

  // Generate list of available embedder types from models
  const embedderOptions = useMemo(() => {
    const embedders = new Set<string>();
    localModels.forEach((model) => {
      if (model.embedder) {
        embedders.add(model.embedder);
      }
    });
    return ['All', ...Array.from(embedders).sort()];
  }, [localModels]);

  // Main processing logic: applies all filters and sorting
  const filteredAndSortedModels = useMemo(() => {
    let processedModels = [...localModels];

    if (searchTerm) {
      processedModels = processedModels.filter((model) =>
        model.name.toLowerCase().includes(searchTerm.toLowerCase())
      );
    }

    if (vocoderFilter !== 'All') {
      processedModels = processedModels.filter(
        (model) => normalizeVocoderType(model.vocoder) === vocoderFilter
      );
    }

    if (rateFilter !== 'All') {
      processedModels = processedModels.filter((model) => model.samplingRate === rateFilter);
    }

    if (embedderFilter !== 'All') {
      processedModels = processedModels.filter((model) => model.embedder === embedderFilter);
    }

    if (currentSort === 'custom') {
      if (sortDirection === 'desc') {
        processedModels.reverse();
      }
    } else if (currentSort === 'name') {
      processedModels.sort((a, b) => {
        const comparison = a.name.localeCompare(b.name);
        return sortDirection === 'asc' ? comparison : -comparison;
      });
    }

    return processedModels;
  }, [localModels, searchTerm, currentSort, vocoderFilter, rateFilter, embedderFilter, sortDirection]);

  // Update parent component with processed model list
  useEffect(() => {
    setFilteredAndSortedModels(filteredAndSortedModels);
  }, [filteredAndSortedModels, setFilteredAndSortedModels]);

  // Notify parent whether free drag-and-drop reordering is active
  useEffect(() => {
    if (!setIsDragSortEnabled) return;
    const isUnfilteredCustomAsc =
      currentSort === 'custom' &&
      sortDirection === 'asc' &&
      searchTerm === '' &&
      vocoderFilter === 'All' &&
      rateFilter === 'All' &&
      embedderFilter === 'All';
    setIsDragSortEnabled(isUnfilteredCustomAsc);
  }, [
    currentSort,
    sortDirection,
    searchTerm,
    vocoderFilter,
    rateFilter,
    embedderFilter,
    setIsDragSortEnabled
  ]);

  // ---------------- Render ----------------

  const vocoderFilterOptions = vocoderOptions.map((opt) => ({
    value: opt,
    label: opt === 'All' ? t('filterAllOption') : formatVocoderName(opt)
  }));
  const rateOptions = sampleRateOptions.map((opt) => ({
    value: opt === 'All' ? 'All' : opt,
    label: opt === 'All' ? t('filterAllOption') : `${opt / 1000}kHz`
  }));
  const embedderFilterOptions = embedderOptions.map((opt) => ({
    value: opt,
    label: opt === 'All' ? t('filterAllOption') : formatEmbedderName(opt)
  }));

  return (
    <>
      {/* Search Field */}
      <div className="relative mb-2.5">
        <input
          type="search"
          placeholder={t('searchModelsPlaceholder')}
          value={searchTerm}
          onChange={(e) => setSearchTerm(e.target.value)}
          className="w-full p-2.5 pr-10 rounded-full focus:outline-none focus:ring-1 focus:ring-primary text-xs bg-surface-container border border-outline-variant text-on-surface [&::-webkit-search-cancel-button]:appearance-none [&::-webkit-search-cancel-button]:hidden"
        />
        <FontAwesomeIcon
          icon={faSearch}
          className="absolute right-3.5 top-1/2 transform -translate-y-1/2 text-on-surface-variant/50"
        />
      </div>

      {/* Filter and Sort Toggle Button */}
      <div className="mb-2.5">
        <button
          onClick={() => setIsSortFilterVisible(!isSortFilterVisible)}
          className="w-full flex items-center justify-between px-3 py-2 text-xs font-semibold rounded-full bg-surface-container border border-outline-variant text-on-surface hover:bg-primary/8 transition-all"
        >
          <span>
            <FontAwesomeIcon icon={faFilter} className="mr-2 text-primary" /> {t('filterAndSort')}
          </span>
          <FontAwesomeIcon icon={isSortFilterVisible ? faTimes : faSort} className="text-on-surface-variant" />
        </button>
      </div>

      {/* Filter and Sort Controls - Conditional Rendering */}
      {isSortFilterVisible && (
        <div className="space-y-3.5 mb-3.5 p-3.5 rounded-lg border border-outline-variant bg-surface-container-low animate-fadeIn">
          {/* Sort Controls */}
          <div className="space-y-2 pb-2.5 border-b border-outline-variant/30">
            <label className="text-[10px] font-bold text-on-surface-variant flex items-center uppercase tracking-wider">
              <FontAwesomeIcon icon={faSort} className="mr-1.5 text-primary" />
              {t('sortBy')}
            </label>
            <div className="flex gap-2 items-center">
              <div className="flex-1">
                <MD3Select
                  id="sortOption"
                  value={currentSort}
                  onChange={(e) => setCurrentSort(e.target.value as SortOption)}
                  options={sortOptions}
                />
              </div>
              <button
                onClick={() => setSortDirection((prev) => (prev === 'asc' ? 'desc' : 'asc'))}
                className="p-2 rounded-full border border-outline-variant text-on-surface hover:bg-primary/8 transition-all"
                title={sortDirection === 'asc' ? t('sortDescending') : t('sortAscending')}
              >
                <FontAwesomeIcon icon={sortDirection === 'asc' ? faArrowUpAZ : faArrowDownAZ} className="text-xs" />
              </button>
            </div>
          </div>

          {/* Filter Controls */}
          <div className="space-y-2">
            <p className="text-[10px] font-bold text-on-surface-variant flex items-center uppercase tracking-wider">
              <FontAwesomeIcon icon={faFilter} className="mr-1.5 text-primary" />
              {t('filterBy')}
            </p>
            <div className="space-y-2">
              <MD3Select
                id="vocoderFilter"
                label={t('vocoderLabel')}
                value={vocoderFilter}
                onChange={(e) => setVocoderFilter(e.target.value)}
                options={vocoderFilterOptions}
              />
              <MD3Select
                id="rateFilter"
                label={t('filterRateLabel')}
                value={rateFilter === 'All' ? 'All' : rateFilter}
                onChange={(e) =>
                  setRateFilter(e.target.value === 'All' ? 'All' : (Number(e.target.value) as SampleRateFilter))
                }
                options={rateOptions}
              />
              <MD3Select
                id="embedderFilter"
                label={t('embedderLabel')}
                value={embedderFilter}
                onChange={(e) => setEmbedderFilter(e.target.value)}
                options={embedderFilterOptions}
              />
            </div>
          </div>
        </div>
      )}
    </>
  );
}

export default ModelFilter;