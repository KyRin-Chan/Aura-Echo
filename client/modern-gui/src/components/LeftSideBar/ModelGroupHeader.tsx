import { useEffect, useRef, useState } from "react";
import { ModelLayoutGroupItem } from "@dannadori/voice-changer-client-js";
import { useSortable } from "@dnd-kit/sortable";
import { CSS } from "@dnd-kit/utilities";
import { FontAwesomeIcon } from "@fortawesome/react-fontawesome";
import {
  faChevronDown,
  faChevronRight,
  faGripVertical,
  faPen,
  faTrash
} from "@fortawesome/free-solid-svg-icons";
import { t } from "../../locales";

interface ModelGroupHeaderProps {
  group: ModelLayoutGroupItem;
  sortableId: string;
  modelCount: number;
  containsSelectedModel: boolean;
  isDragSortEnabled: boolean;
  autoEdit?: boolean;
  onAutoEditConsumed?: () => void;
  onToggleCollapse: (groupId: string) => void;
  onRename: (groupId: string, nextName: string) => void;
  onDelete: (groupId: string) => void;
}

function ModelGroupHeader({
  group,
  sortableId,
  modelCount,
  containsSelectedModel,
  isDragSortEnabled,
  autoEdit = false,
  onAutoEditConsumed,
  onToggleCollapse,
  onRename,
  onDelete
}: ModelGroupHeaderProps) {
  const [isEditing, setIsEditing] = useState(false);
  const [draftName, setDraftName] = useState(group.name);
  const inputRef = useRef<HTMLInputElement | null>(null);

  const {
    attributes,
    listeners,
    setNodeRef,
    transform,
    transition,
    isDragging
  } = useSortable({
    id: sortableId,
    disabled: !isDragSortEnabled || isEditing
  });

  const sortableStyle = {
    transform: CSS.Transform.toString(transform),
    transition,
    opacity: isDragging ? 0.55 : 1
  };

  useEffect(() => {
    if (!isEditing) {
      setDraftName(group.name);
    }
  }, [group.name, isEditing]);

  useEffect(() => {
    if (autoEdit) {
      setDraftName(group.name);
      setIsEditing(true);
      onAutoEditConsumed?.();
    }
  }, [autoEdit, group.name, onAutoEditConsumed]);

  useEffect(() => {
    if (isEditing && inputRef.current) {
      inputRef.current.focus();
      inputRef.current.select();
    }
  }, [isEditing]);

  const commitEdit = () => {
    const trimmed = draftName.trim();
    if (trimmed && trimmed !== group.name) {
      onRename(group.id, trimmed);
    } else {
      setDraftName(group.name);
    }
    setIsEditing(false);
  };

  const cancelEdit = () => {
    setDraftName(group.name);
    setIsEditing(false);
  };

  return (
    <li
      ref={setNodeRef}
      style={sortableStyle}
      className="relative py-1.5 px-2 mx-0.5 mt-2 mb-0.5 flex items-center gap-1.5 rounded-lg group cursor-pointer select-none hover:bg-surface-variant/20 transition-colors"
      onClick={() => {
        if (!isEditing) {
          onToggleCollapse(group.id);
        }
      }}
      title={group.collapsed ? t("expandGroupTooltip") : t("collapseGroupTooltip")}
    >
      {isDragSortEnabled && (
        <button
          type="button"
          {...attributes}
          {...listeners}
          onClick={(e) => e.stopPropagation()}
          className="-ml-0.5 p-0.5 flex-shrink-0 rounded-full cursor-grab active:cursor-grabbing opacity-0 group-hover:opacity-70 hover:!opacity-100 transition-opacity text-on-surface-variant"
          title={t("dragToReorderTooltip")}
        >
          <FontAwesomeIcon icon={faGripVertical} className="h-3 w-3" />
        </button>
      )}

      <FontAwesomeIcon
        icon={group.collapsed ? faChevronRight : faChevronDown}
        className="h-2.5 w-2.5 flex-shrink-0 text-on-surface-variant/80"
      />

      {isEditing ? (
        <input
          ref={inputRef}
          type="text"
          value={draftName}
          onChange={(e) => setDraftName(e.target.value)}
          onClick={(e) => e.stopPropagation()}
          onPointerDown={(e) => e.stopPropagation()}
          onBlur={commitEdit}
          onKeyDown={(e) => {
            e.stopPropagation();
            if (e.key === "Enter") {
              e.preventDefault();
              commitEdit();
            } else if (e.key === "Escape") {
              e.preventDefault();
              cancelEdit();
            }
          }}
          className="min-w-0 flex-1 px-1.5 py-0.5 text-[11px] font-semibold rounded bg-surface-container-highest text-on-surface border border-primary focus:outline-none"
        />
      ) : (
        <span
          className="text-[11px] font-semibold text-on-surface-variant truncate max-w-[140px]"
          onDoubleClick={(e) => {
            e.stopPropagation();
            setDraftName(group.name);
            setIsEditing(true);
          }}
          title={group.name}
        >
          {group.name}
        </span>
      )}

      <span className="text-[10px] text-on-surface-variant/70 flex-shrink-0">
        ({modelCount})
      </span>

      {group.collapsed && containsSelectedModel && (
        <span
          className="w-1.5 h-1.5 rounded-full bg-primary flex-shrink-0"
          aria-hidden="true"
        />
      )}

      <div className="flex-1 h-px bg-outline-variant/50 ml-1" />

      {!isEditing && (
        <div className="flex items-center space-x-0.5 opacity-0 pointer-events-none group-hover:opacity-100 group-hover:pointer-events-auto focus-within:opacity-100 focus-within:pointer-events-auto transition-opacity flex-shrink-0">
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              setDraftName(group.name);
              setIsEditing(true);
            }}
            className="p-1 rounded-full transition-all hover:bg-surface-variant/30 text-secondary"
            title={t("renameGroupTooltip")}
          >
            <FontAwesomeIcon icon={faPen} className="h-2.5 w-2.5" />
          </button>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onDelete(group.id);
            }}
            className="p-1 rounded-full transition-all hover:bg-surface-variant/30 text-error"
            title={t("deleteGroupTooltip")}
          >
            <FontAwesomeIcon icon={faTrash} className="h-2.5 w-2.5" />
          </button>
        </div>
      )}
    </li>
  );
}

export default ModelGroupHeader;
