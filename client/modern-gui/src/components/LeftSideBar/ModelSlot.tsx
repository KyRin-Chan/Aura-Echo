import { RVCModelSlot } from "@dannadori/voice-changer-client-js";
import { faGripVertical, faPen, faTrash } from "@fortawesome/free-solid-svg-icons";
import { FontAwesomeIcon } from "@fortawesome/react-fontawesome";
import { useSortable } from "@dnd-kit/sortable";
import { CSS } from "@dnd-kit/utilities";
import { useInitialPlaceholder } from "../../scripts/usePlaceholder";
import { useState } from "react";
import DeleteModelModal from "./Modals/DeleteModelModal";
import EditModelModal from "./Modals/EditModelModal";
import { t } from "../../locales";
import { useUIContext } from "../../context/UIContext";
import { withCacheBuster } from "../../utils/cacheBuster";

interface ModelSlotProps {
  selected: boolean;
  model: RVCModelSlot;
  modelDir: string;
  handleSelectModel: (model: RVCModelSlot) => void;
  isDragSortEnabled: boolean;
  sortableId?: string;
}

function ModelSlot(props: ModelSlotProps) {
  // ---------------- State ----------------
  const [showEdit, setShowEdit] = useState<boolean>(false);
  const [showDelete, setShowDelete] = useState<boolean>(false);

  const { assetVersion, modelAssetVersions } = useUIContext();

  const {
    attributes,
    listeners,
    setNodeRef,
    transform,
    transition,
    isDragging
  } = useSortable({
    id: props.sortableId ?? props.model.modelId,
    disabled: !props.isDragSortEnabled
  });

  const sortableStyle = {
    transform: CSS.Transform.toString(transform),
    transition,
    opacity: isDragging ? 0.55 : 1
  };

  // Generate icon URL from model directory and icon file path (or placeholder if not existing)
  const iconVersion = modelAssetVersions[props.model.modelId] ?? assetVersion;
  const icon = props.model.iconFile.length > 0 ? withCacheBuster("/model_dir/" + props.model.modelId + "/" + props.model.iconFile.split(/[\/\\]/).pop(), iconVersion) : "";
  const placeholder = useInitialPlaceholder(props.model.name);

  // ---------------- Render ----------------

  return (
    <>
      {/* Edit modal for updating model settings */}
      <EditModelModal
        model={props.model}
        showModal={showEdit}
        setShowEdit={setShowEdit}
        modelDir={props.modelDir}
      />
      {/* Delete confirmation modal */}
      <DeleteModelModal
        model={props.model}
        showModal={showDelete}
        setShowDelete={setShowDelete}
        modelDir={props.modelDir}
      />
      {/* Main model slot container with conditional styling for selection state */}
      <li
        ref={setNodeRef}
        style={sortableStyle}
        className={`relative py-2.5 px-2.5 text-xs cursor-pointer flex items-center group transition-colors duration-150 rounded-full mx-0.5 my-1 ${
          props.selected
            ? 'bg-primary text-on-primary font-bold shadow-elevation-1'
            : 'bg-transparent text-on-surface hover:bg-surface-variant/20'
        }`}
        onClick={() => {
          props.handleSelectModel(props.model);
        }}
      >
        {props.isDragSortEnabled && (
          <button
            type="button"
            {...attributes}
            {...listeners}
            onClick={(e) => e.stopPropagation()}
            className={`mr-1 -ml-0.5 p-0.5 flex-shrink-0 rounded-full cursor-grab active:cursor-grabbing opacity-0 group-hover:opacity-70 hover:!opacity-100 transition-opacity ${
              props.selected ? 'text-on-primary' : 'text-on-surface-variant'
            }`}
            title={t('dragToReorderTooltip')}
          >
            <FontAwesomeIcon icon={faGripVertical} className="h-3 w-3" />
          </button>
        )}
        {/* Model thumbnail with fallback to generated placeholder */}
        <img
          src={icon.length > 0 ? icon : placeholder}
          alt={props.model.name}
          onError={(e) => {
            if (e.currentTarget.src !== placeholder) {
              e.currentTarget.src = placeholder;
            }
          }}
          className="w-8 h-8 rounded-full mr-2 object-cover flex-shrink-0 border border-outline-variant/30"
        />
        {/* Model name with text truncation for long names */}
        <span className="truncate min-w-0 flex-1 pr-1" title={props.model.name}>
          {props.model.name}
        </span>
        <div
          className={`absolute right-1.5 top-1/2 -translate-y-1/2 flex space-x-0.5 items-center pl-2 pr-1 py-0.5 rounded-full opacity-0 pointer-events-none group-hover:opacity-100 group-hover:pointer-events-auto focus-within:opacity-100 focus-within:pointer-events-auto transition-opacity ${
            props.selected ? 'bg-primary' : 'bg-surface-container'
          }`}
        >
          {/* Edit button - Opens model settings modal */}
          <button
            onClick={(e) => {
              e.stopPropagation();
              setShowEdit(true);
            }}
            className={`p-1.5 rounded-full transition-all hover:bg-surface-variant/30 ${
              props.selected ? 'text-on-primary' : 'text-secondary'
            }`}
            title={t('editModelTooltip')}
          >
            <FontAwesomeIcon icon={faPen} className="h-3 w-3" />
          </button>
          {/* Delete button - Opens confirmation modal */}
          <button
            onClick={(e) => {
              e.stopPropagation();
              setShowDelete(true);
            }}
            className={`p-1.5 rounded-full transition-all hover:bg-surface-variant/30 ${
              props.selected ? 'text-on-primary' : 'text-error'
            }`}
            title={t('deleteModelTitle')}
          >
            <FontAwesomeIcon icon={faTrash} className="h-3 w-3" />
          </button>
        </div>
      </li>
    </>
  );
}

export default ModelSlot;
