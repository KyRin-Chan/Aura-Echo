import { fetchNoCache } from './cacheBuster';

export interface FormantProfile {
  id: string;
  name: string;
  type: 'input' | 'target';
  mode?: 'rvc_output' | 'target' | 'legacy_input';
  envelope: number[];
  envelopes?: {
    open: number[];
    front: number[];
    close: number[];
  };
  sr: number;
  f0?: number;
  f0Log2Mean?: number;
  f0Log2Std?: number;
  f0P10?: number;
  f0P90?: number;
  centroid?: number;
  activeModelId?: string;
  calibratedTran?: number;
  calibratedFormantShift?: number;
  rmsResidualDb?: number;
}

export const serializeProfileEnvelope = (profile: FormantProfile): string => {
  if (Array.isArray(profile.envelope) && profile.envelope.length > 0) {
    return JSON.stringify(profile.envelope);
  }
  return JSON.stringify(profile.envelopes ?? []);
};

export const serializePitchStats = (
  inputProfile?: FormantProfile | null,
  targetProfile?: FormantProfile | null
): string => {
  if (
    !inputProfile ||
    !targetProfile ||
    !inputProfile.f0Log2Mean ||
    !targetProfile.f0Log2Mean ||
    inputProfile.f0Log2Mean <= 0 ||
    targetProfile.f0Log2Mean <= 0
  ) {
    return '{}';
  }
  return JSON.stringify({
    src_mean: inputProfile.f0Log2Mean,
    src_std: inputProfile.f0Log2Std ?? 0,
    tgt_mean: targetProfile.f0Log2Mean,
    tgt_std: targetProfile.f0Log2Std ?? 0,
    tgt_p10: targetProfile.f0P10 ?? 0,
    tgt_p90: targetProfile.f0P90 ?? 0
  });
};

export interface ModelFormantBinding {
  modelId: string;
  inputProfileId?: string;
  targetProfileId?: string;
  active?: boolean;
  strength?: number;
  pitchScale?: number;
  pitchOffset?: number;
  pitchMode?: 'speech' | 'singing';
  formantShift?: number;
  recommendedPitch?: number;
  recommendedFormantShift?: number;
}

const PROFILE_LIST_KEY = 'formant_profile_list';
const PROFILE_KEY_PREFIX = 'formant_profile_';
const BINDING_LIST_KEY = 'formant_binding_slots';
const BINDING_KEY_PREFIX = 'formant_binding_slot_';

// ---------------- Profile Storage ----------------

export const getFormantProfileList = (): string[] => {
  try {
    const raw = localStorage.getItem(PROFILE_LIST_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch (e) {
    console.error('Error reading formant profile list:', e);
    return [];
  }
};

export const getFormantProfile = (id: string): FormantProfile | null => {
  try {
    const raw = localStorage.getItem(`${PROFILE_KEY_PREFIX}${id}`);
    return raw ? JSON.parse(raw) : null;
  } catch (e) {
    console.error(`Error reading formant profile ${id}:`, e);
    return null;
  }
};

export const getAllFormantProfiles = (): FormantProfile[] => {
  const ids = getFormantProfileList();
  const profiles: FormantProfile[] = [];
  for (const id of ids) {
    const profile = getFormantProfile(id);
    if (profile) profiles.push(profile);
  }
  return profiles;
};

export const syncProfilesFromServer = async (): Promise<FormantProfile[]> => {
  try {
    const res = await fetchNoCache('/formant_profiles');
    if (res.ok) {
      const serverProfiles: FormantProfile[] = await res.json();
      if (Array.isArray(serverProfiles)) {
        const ids: string[] = [];
        const validIds = new Set<string>();
        for (const p of serverProfiles) {
          if (p && p.id) {
            localStorage.setItem(`${PROFILE_KEY_PREFIX}${p.id}`, JSON.stringify(p));
            ids.push(p.id);
            validIds.add(p.id);
          }
        }
        for (let i = localStorage.length - 1; i >= 0; i--) {
          const key = localStorage.key(i);
          if (key && key.startsWith(PROFILE_KEY_PREFIX)) {
            const id = key.slice(PROFILE_KEY_PREFIX.length);
            if (!validIds.has(id)) {
              localStorage.removeItem(key);
            }
          }
        }
        localStorage.setItem(PROFILE_LIST_KEY, JSON.stringify(ids));
        return serverProfiles;
      }
    }
  } catch (e) {
    console.warn('Failed to sync formant profiles from server:', e);
  }
  return getAllFormantProfiles();
};

export const saveFormantProfile = (profile: FormantProfile): void => {
  try {
    localStorage.setItem(`${PROFILE_KEY_PREFIX}${profile.id}`, JSON.stringify(profile));
    const ids = getFormantProfileList();
    if (!ids.includes(profile.id)) {
      ids.push(profile.id);
      localStorage.setItem(PROFILE_LIST_KEY, JSON.stringify(ids));
    }
    // Sync to server asynchronously
    fetch('/formant_profiles', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(profile)
    }).catch((e) => console.warn('Failed to save profile to server:', e));
  } catch (e) {
    console.error('Error saving formant profile:', e);
  }
};

export const deleteFormantProfile = (id: string): void => {
  try {
    localStorage.removeItem(`${PROFILE_KEY_PREFIX}${id}`);
    const ids = getFormantProfileList().filter((item) => item !== id);
    localStorage.setItem(PROFILE_LIST_KEY, JSON.stringify(ids));

    // Sync to server asynchronously
    fetch(`/formant_profiles/${encodeURIComponent(id)}`, {
      method: 'DELETE'
    }).catch((e) => console.warn('Failed to delete profile from server:', e));
  } catch (e) {
    console.error(`Error deleting formant profile ${id}:`, e);
  }
};

// ---------------- Binding Storage ----------------

export const getFormantBindingList = (): string[] => {
  try {
    const raw = localStorage.getItem(BINDING_LIST_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch (e) {
    console.error('Error reading formant binding list:', e);
    return [];
  }
};

export const getFormantBinding = (modelId: string): ModelFormantBinding | null => {
  try {
    const raw = localStorage.getItem(`${BINDING_KEY_PREFIX}${modelId}`);
    return raw ? JSON.parse(raw) : null;
  } catch (e) {
    console.error(`Error reading formant binding for model ${modelId}:`, e);
    return null;
  }
};

export const getAllFormantBindings = (): Record<string, ModelFormantBinding> => {
  const modelIds = getFormantBindingList();
  const bindings: Record<string, ModelFormantBinding> = {};
  for (const modelId of modelIds) {
    const binding = getFormantBinding(modelId);
    if (binding) bindings[modelId] = binding;
  }
  return bindings;
};

export const syncBindingsFromServer = async (): Promise<Record<string, ModelFormantBinding>> => {
  try {
    const res = await fetchNoCache('/formant_bindings');
    if (res.ok) {
      const serverBindings: Record<string, ModelFormantBinding> = await res.json();
      if (serverBindings && typeof serverBindings === 'object') {
        const modelIds: string[] = [];
        const validIds = new Set<string>();
        for (const [, b] of Object.entries(serverBindings)) {
          if (b && b.modelId) {
            localStorage.setItem(`${BINDING_KEY_PREFIX}${b.modelId}`, JSON.stringify(b));
            modelIds.push(b.modelId);
            validIds.add(b.modelId);
          }
        }
        for (let i = localStorage.length - 1; i >= 0; i--) {
          const key = localStorage.key(i);
          if (key && key.startsWith(BINDING_KEY_PREFIX)) {
            const idStr = key.slice(BINDING_KEY_PREFIX.length);
            if (!validIds.has(idStr)) {
              localStorage.removeItem(key);
            }
          }
        }
        localStorage.setItem(BINDING_LIST_KEY, JSON.stringify(modelIds));
        return serverBindings;
      }
    }
  } catch (e) {
    console.warn('Failed to sync formant bindings from server:', e);
  }
  return getAllFormantBindings();
};

export const clearLocalFormantCache = (): void => {
  try {
    localStorage.removeItem(PROFILE_LIST_KEY);
    localStorage.removeItem(BINDING_LIST_KEY);
    for (let i = localStorage.length - 1; i >= 0; i--) {
      const key = localStorage.key(i);
      if (
        key &&
        (key.startsWith(PROFILE_KEY_PREFIX) || key.startsWith(BINDING_KEY_PREFIX))
      ) {
        localStorage.removeItem(key);
      }
    }
  } catch (e) {
    console.error('Error clearing formant cache:', e);
  }
};

export const saveFormantBinding = (
  modelId: string,
  partialBinding: Partial<ModelFormantBinding>
): void => {
  try {
    const existing = getFormantBinding(modelId) || { modelId };
    const updated: ModelFormantBinding = {
      ...existing,
      ...partialBinding,
      modelId
    };
    localStorage.setItem(`${BINDING_KEY_PREFIX}${modelId}`, JSON.stringify(updated));

    const modelIds = getFormantBindingList();
    if (!modelIds.includes(modelId)) {
      modelIds.push(modelId);
      localStorage.setItem(BINDING_LIST_KEY, JSON.stringify(modelIds));
    }

    // Sync to server asynchronously
    fetch('/formant_bindings', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(updated)
    }).catch((e) => console.warn('Failed to save binding to server:', e));
  } catch (e) {
    console.error(`Error saving formant binding for model ${modelId}:`, e);
  }
};

export const deleteFormantBinding = (modelId: string): void => {
  try {
    localStorage.removeItem(`${BINDING_KEY_PREFIX}${modelId}`);
    const modelIds = getFormantBindingList().filter((s) => s !== modelId);
    localStorage.setItem(BINDING_LIST_KEY, JSON.stringify(modelIds));

    // Sync to server asynchronously
    fetch(`/formant_bindings/${encodeURIComponent(modelId)}`, {
      method: 'DELETE'
    }).catch((e) => console.warn('Failed to delete binding from server:', e));
  } catch (e) {
    console.error(`Error deleting formant binding for model ${modelId}:`, e);
  }
};
