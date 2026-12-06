import { useEffect, useMemo, useState } from "react";
import {
  DndContext,
  DragEndEvent,
  PointerSensor,
  closestCenter,
  useSensor,
  useSensors
} from "@dnd-kit/core";
import {
  SortableContext,
  verticalListSortingStrategy
} from "@dnd-kit/sortable";
import ModelSlot from "./ModelSlot";
import ModelGroupHeader from "./ModelGroupHeader";
import { ClientState, ModelLayoutItem, RVCModelSlot } from "@dannadori/voice-changer-client-js";
import { t } from "../../locales";

interface ModelListProps {
  filteredAndSortedModels: RVCModelSlot[];
  modelLayout: ModelLayoutItem[];
  onUpdateModelLayout: (nextLayout: ModelLayoutItem[]) => Promise<void>;
  editingGroupId: string | null;
  onClearEditingGroupId: () => void;
  handleSelectModel: (slot: RVCModelSlot) => Promise<void>;
  confirmedSelectedModelId: string | null;
  isDragSortEnabled: boolean;
  appState: ClientState;
}

const dndId = (item: ModelLayoutItem): string =>
  item.type === "group" ? `group:${item.id}` : `model:${item.id}`;

function normalizeLayoutForModels(
  rawLayout: ModelLayoutItem[],
  models: RVCModelSlot[]
): ModelLayoutItem[] {
  const validIds = new Set(models.map((m) => m.modelId));
  const seenModels = new Set<string>();
  const seenGroups = new Set<string>();
  const result: ModelLayoutItem[] = [];

  for (const item of rawLayout) {
    if (item.type === "group") {
      if (!item.id || seenGroups.has(item.id)) continue;
      seenGroups.add(item.id);
      result.push(item);
    } else if (item.type === "model") {
      if (!validIds.has(item.id) || seenModels.has(item.id)) continue;
      seenModels.add(item.id);
      result.push(item);
    }
  }

  for (const model of models) {
    if (!seenModels.has(model.modelId)) {
      seenModels.add(model.modelId);
      result.push({ type: "model", id: model.modelId });
    }
  }

  return result;
}

function ModelList({
  filteredAndSortedModels,
  modelLayout,
  onUpdateModelLayout,
  editingGroupId,
  onClearEditingGroupId,
  handleSelectModel,
  confirmedSelectedModelId,
  isDragSortEnabled,
  appState
}: ModelListProps) {
  const normalizedPropLayout = useMemo(
    () => normalizeLayoutForModels(modelLayout, filteredAndSortedModels),
    [modelLayout, filteredAndSortedModels]
  );

  const [localLayout, setLocalLayout] = useState<ModelLayoutItem[]>(normalizedPropLayout);

  useEffect(() => {
    setLocalLayout(normalizedPropLayout);
  }, [normalizedPropLayout]);

  const sensors = useSensors(
    useSensor(PointerSensor, {
      activationConstraint: {
        distance: 5
      }
    })
  );

  const modelById = useMemo(() => {
    const map = new Map<string, RVCModelSlot>();
    for (const model of filteredAndSortedModels) {
      map.set(model.modelId, model);
    }
    return map;
  }, [filteredAndSortedModels]);

  const groupMeta = useMemo(() => {
    const meta = new Map<string, { count: number; containsSelected: boolean }>();
    for (let i = 0; i < localLayout.length; i++) {
      const item = localLayout[i];
      if (item.type !== "group") continue;
      let count = 0;
      let containsSelected = false;
      for (let j = i + 1; j < localLayout.length; j++) {
        const next = localLayout[j];
        if (next.type === "group") break;
        if (modelById.has(next.id)) {
          count++;
          if (next.id === confirmedSelectedModelId) {
            containsSelected = true;
          }
        }
      }
      meta.set(item.id, { count, containsSelected });
    }
    return meta;
  }, [localLayout, modelById, confirmedSelectedModelId]);

  const visibleItems = useMemo(() => {
    const items: ModelLayoutItem[] = [];
    let inCollapsedGroup = false;
    for (const item of localLayout) {
      if (item.type === "group") {
        items.push(item);
        inCollapsedGroup = item.collapsed;
      } else if (!inCollapsedGroup && modelById.has(item.id)) {
        items.push(item);
      }
    }
    return items;
  }, [localLayout, modelById]);

  const applyLayoutChange = (nextLayout: ModelLayoutItem[]) => {
    setLocalLayout(nextLayout);
    void onUpdateModelLayout(nextLayout);
  };

  const handleToggleCollapse = (groupId: string) => {
    const nextLayout = localLayout.map((item) =>
      item.type === "group" && item.id === groupId
        ? { ...item, collapsed: !item.collapsed }
        : item
    );
    applyLayoutChange(nextLayout);
  };

  const handleRenameGroup = (groupId: string, nextName: string) => {
    const nextLayout = localLayout.map((item) =>
      item.type === "group" && item.id === groupId
        ? { ...item, name: nextName }
        : item
    );
    applyLayoutChange(nextLayout);
  };

  const handleDeleteGroup = (groupId: string) => {
    const nextLayout = localLayout.filter(
      (item) => !(item.type === "group" && item.id === groupId)
    );
    applyLayoutChange(nextLayout);
  };

  const handleDragEnd = (event: DragEndEvent) => {
    if (!isDragSortEnabled) return;
    const { active, over } = event;
    if (!over || active.id === over.id) return;

    const activeKey = String(active.id);
    const overKey = String(over.id);

    const activeVisIdx = visibleItems.findIndex((item) => dndId(item) === activeKey);
    const overVisIdx = visibleItems.findIndex((item) => dndId(item) === overKey);
    if (activeVisIdx === -1 || overVisIdx === -1 || activeVisIdx === overVisIdx) return;

    const movingDown = overVisIdx > activeVisIdx;

    const activeFullIdx = localLayout.findIndex((item) => dndId(item) === activeKey);
    if (activeFullIdx === -1) return;

    const activeItem = localLayout[activeFullIdx];
    const draggedBlock: ModelLayoutItem[] = [activeItem];
    if (activeItem.type === "group" && activeItem.collapsed) {
      for (let i = activeFullIdx + 1; i < localLayout.length; i++) {
        if (localLayout[i].type === "group") break;
        draggedBlock.push(localLayout[i]);
      }
    }

    const draggedKeys = new Set(draggedBlock.map(dndId));
    const remaining = localLayout.filter((item) => !draggedKeys.has(dndId(item)));

    const overStartIdx = remaining.findIndex((item) => dndId(item) === overKey);
    if (overStartIdx === -1) return;

    let overEndIdx = overStartIdx;
    const overItem = remaining[overStartIdx];
    if (overItem.type === "group" && overItem.collapsed) {
      while (overEndIdx + 1 < remaining.length && remaining[overEndIdx + 1].type === "model") {
        overEndIdx++;
      }
    }

    const insertAt = movingDown ? overEndIdx + 1 : overStartIdx;
    const nextLayout = [
      ...remaining.slice(0, insertAt),
      ...draggedBlock,
      ...remaining.slice(insertAt)
    ];

    applyLayoutChange(nextLayout);
  };

  const modelDir = appState.serverSetting.serverSetting.voiceChangerParams.model_dir;

  // ---------------- Render ----------------

  if (!isDragSortEnabled) {
    return (
      <ul className="space-y-0.5 flex-grow overflow-y-auto min-h-[100px] pr-1">
        {filteredAndSortedModels.length > 0 ? (
          filteredAndSortedModels.map((model) => (
            <ModelSlot
              key={model.modelId}
              model={model}
              handleSelectModel={handleSelectModel}
              modelDir={modelDir}
              selected={model.modelId === confirmedSelectedModelId}
              isDragSortEnabled={false}
            />
          ))
        ) : (
          <p className="text-center text-xs text-on-surface-variant/60 italic py-6">
            {t("noModelsFoundLabel")}
          </p>
        )}
      </ul>
    );
  }

  return (
    <DndContext sensors={sensors} collisionDetection={closestCenter} onDragEnd={handleDragEnd}>
      <SortableContext
        items={visibleItems.map(dndId)}
        strategy={verticalListSortingStrategy}
      >
        <ul className="space-y-0.5 flex-grow overflow-y-auto min-h-[100px] pr-1">
          {visibleItems.length > 0 ? (
            visibleItems.map((item) => {
              if (item.type === "group") {
                const info = groupMeta.get(item.id) ?? { count: 0, containsSelected: false };
                return (
                  <ModelGroupHeader
                    key={`group:${item.id}`}
                    group={item}
                    sortableId={`group:${item.id}`}
                    modelCount={info.count}
                    containsSelectedModel={info.containsSelected}
                    isDragSortEnabled={isDragSortEnabled}
                    autoEdit={editingGroupId === item.id}
                    onAutoEditConsumed={onClearEditingGroupId}
                    onToggleCollapse={handleToggleCollapse}
                    onRename={handleRenameGroup}
                    onDelete={handleDeleteGroup}
                  />
                );
              }
              const model = modelById.get(item.id);
              if (!model) return null;
              return (
                <ModelSlot
                  key={`model:${model.modelId}`}
                  sortableId={`model:${model.modelId}`}
                  model={model}
                  handleSelectModel={handleSelectModel}
                  modelDir={modelDir}
                  selected={model.modelId === confirmedSelectedModelId}
                  isDragSortEnabled={isDragSortEnabled}
                />
              );
            })
          ) : (
            <p className="text-center text-xs text-on-surface-variant/60 italic py-6">
              {t("noModelsFoundLabel")}
            </p>
          )}
        </ul>
      </SortableContext>
    </DndContext>
  );
}

export default ModelList;
