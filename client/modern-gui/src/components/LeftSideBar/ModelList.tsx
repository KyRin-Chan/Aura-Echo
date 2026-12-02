import { useEffect, useState } from "react";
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
  arrayMove,
  verticalListSortingStrategy
} from "@dnd-kit/sortable";
import ModelSlot from "./ModelSlot";
import { ClientState, RVCModelSlot } from "@dannadori/voice-changer-client-js";
import { t } from "../../locales";

interface ModelListProps {
  filteredAndSortedModels: RVCModelSlot[];
  handleSelectModel: (slot: RVCModelSlot) => Promise<void>;
  confirmedSelectedModelId: string | null;
  isDragSortEnabled: boolean;
  onReorderModels: (newOrder: string[]) => Promise<void>;
  appState: ClientState;
}

function ModelList({
  filteredAndSortedModels,
  handleSelectModel,
  confirmedSelectedModelId,
  isDragSortEnabled,
  onReorderModels,
  appState
}: ModelListProps) {
  const [orderedModels, setOrderedModels] = useState<RVCModelSlot[]>(filteredAndSortedModels);

  useEffect(() => {
    setOrderedModels(filteredAndSortedModels);
  }, [filteredAndSortedModels]);

  const sensors = useSensors(
    useSensor(PointerSensor, {
      activationConstraint: {
        distance: 5
      }
    })
  );

  const handleDragEnd = (event: DragEndEvent) => {
    if (!isDragSortEnabled) return;
    const { active, over } = event;
    if (!over || active.id === over.id) return;

    const oldIndex = orderedModels.findIndex((m) => m.modelId === String(active.id));
    const newIndex = orderedModels.findIndex((m) => m.modelId === String(over.id));
    if (oldIndex === -1 || newIndex === -1) return;

    const nextModels = arrayMove(orderedModels, oldIndex, newIndex);
    setOrderedModels(nextModels);
    onReorderModels(nextModels.map((m) => m.modelId));
  };

  // ---------------- Render ----------------

  return (
    <DndContext sensors={sensors} collisionDetection={closestCenter} onDragEnd={handleDragEnd}>
      <SortableContext
        items={orderedModels.map((m) => m.modelId)}
        strategy={verticalListSortingStrategy}
      >
        <ul className="space-y-0.5 flex-grow overflow-y-auto min-h-[100px] pr-1">
          {orderedModels.length > 0 ? (
            orderedModels.map((model) => (
              <ModelSlot
                key={model.modelId}
                model={model}
                handleSelectModel={handleSelectModel}
                modelDir={appState.serverSetting.serverSetting.voiceChangerParams.model_dir}
                selected={model.modelId === confirmedSelectedModelId}
                isDragSortEnabled={isDragSortEnabled}
              />
            ))
          ) : (
            // Empty state: Show when no models match current filter criteria
            <p className="text-center text-xs text-on-surface-variant/60 italic py-6">
              {t('noModelsFoundLabel')}
            </p>
          )}
        </ul>
      </SortableContext>
    </DndContext>
  );
}

export default ModelList;
