export declare const VoiceChangerType: {
    readonly RVC: "RVC";
};
export type VoiceChangerType = (typeof VoiceChangerType)[keyof typeof VoiceChangerType];
export declare const InputSampleRate: {
    readonly "48000": 48000;
    readonly "44100": 44100;
    readonly "24000": 24000;
};
export type InputSampleRate = (typeof InputSampleRate)[keyof typeof InputSampleRate];
export declare const ModelSamplingRate: {
    readonly "48000": 48000;
    readonly "40000": 40000;
    readonly "32000": 32000;
};
export type ModelSamplingRate = (typeof InputSampleRate)[keyof typeof InputSampleRate];
export declare const F0Detector: {
    readonly dio: "dio";
    readonly harvest: "harvest";
    readonly crepe_full: "crepe_full";
    readonly crepe_tiny: "crepe_tiny";
    readonly crepe_full_onnx: "crepe_full_onnx";
    readonly crepe_tiny_onnx: "crepe_tiny_onnx";
    readonly rmvpe: "rmvpe";
    readonly rmvpe_onnx: "rmvpe_onnx";
    readonly hpa_rmvpe: "hpa_rmvpe";
    readonly hpa_rmvpe_onnx: "hpa_rmvpe_onnx";
    readonly djcm: "djcm";
    readonly djcm_onnx: "djcm_onnx";
    readonly swiftf0_onnx: "swiftf0_onnx";
    readonly fcpe: "fcpe";
    readonly fcpe_onnx: "fcpe_onnx";
    readonly rmvpe_fcpe: "rmvpe_fcpe";
    readonly hpa_rmvpe_fcpe: "hpa_rmvpe_fcpe";
};
export type F0Detector = (typeof F0Detector)[keyof typeof F0Detector];
export declare const DiffMethod: {
    readonly pndm: "pndm";
    readonly "dpm-solver": "dpm-solver";
};
export type DiffMethod = (typeof DiffMethod)[keyof typeof DiffMethod];
export type AudioChannel = 'input' | 'output';
export interface AudioEffect {
    type: string;
    channel: AudioChannel;
    enabled: boolean;
    parameters: Record<string, number | boolean | string>;
}
export type AudioEffectsConfiguration = AudioEffect[];
export interface AudioEffectParameterDefinition {
    name: string;
    type: 'slider' | 'toggle' | 'select';
    defaultValue: number | boolean | string;
    min?: number;
    max?: number;
    step?: number;
    options?: string[];
    unit?: string;
    description?: string;
}
export interface AudioEffectDefinition {
    name: string;
    description: string;
    provider?: string;
    parameters: Record<string, AudioEffectParameterDefinition>;
}
export type AudioEffectDefinitions = Record<string, AudioEffectDefinition>;
export interface AudioEffectsSchema {
    [effectType: string]: AudioEffectDefinition;
}
export interface AudioEffectsProviderInfo {
    name: string;
    available: boolean;
    supported_effects: string[];
    effect_count: number;
}
export interface AudioEffectsProvidersResponse {
    providers: AudioEffectsProviderInfo[];
    total_effects: number;
}
export declare const RVCModelType: {
    readonly pyTorchRVC: "pyTorchRVC";
    readonly pyTorchRVCNono: "pyTorchRVCNono";
    readonly pyTorchRVCv2: "pyTorchRVCv2";
    readonly pyTorchRVCv2Nono: "pyTorchRVCv2Nono";
    readonly pyTorchWebUI: "pyTorchWebUI";
    readonly pyTorchWebUINono: "pyTorchWebUINono";
    readonly onnxRVC: "onnxRVC";
    readonly onnxRVCNono: "onnxRVCNono";
};
export type RVCModelType = (typeof RVCModelType)[keyof typeof RVCModelType];
export declare const ServerSettingKey: {
    readonly passThrough: "passThrough";
    readonly passThroughEffects: "passThroughEffects";
    readonly agcEnabled: "agcEnabled";
    readonly srcId: "srcId";
    readonly dstId: "dstId";
    readonly gpu: "gpu";
    readonly crossFadeOverlapSize: "crossFadeOverlapSize";
    readonly framework: "framework";
    readonly onnxExecutionProvider: "onnxExecutionProvider";
    readonly f0Factor: "f0Factor";
    readonly f0Detector: "f0Detector";
    readonly recordIO: "recordIO";
    readonly enableServerAudio: "enableServerAudio";
    readonly serverAudioStated: "serverAudioStated";
    readonly serverAudioSampleRate: "serverAudioSampleRate";
    readonly serverInputAudioSampleRate: "serverInputAudioSampleRate";
    readonly serverOutputAudioSampleRate: "serverOutputAudioSampleRate";
    readonly serverMonitorAudioSampleRate: "serverMonitorAudioSampleRate";
    readonly serverInputAudioBufferSize: "serverInputAudioBufferSize";
    readonly serverOutputAudioBufferSize: "serverOutputAudioBufferSize";
    readonly serverInputDeviceId: "serverInputDeviceId";
    readonly serverOutputDeviceId: "serverOutputDeviceId";
    readonly serverMonitorDeviceId: "serverMonitorDeviceId";
    readonly serverReadChunkSize: "serverReadChunkSize";
    readonly serverInputAudioGain: "serverInputAudioGain";
    readonly serverOutputAudioGain: "serverOutputAudioGain";
    readonly serverMonitorAudioGain: "serverMonitorAudioGain";
    readonly asioInputChannel: "asioInputChannel";
    readonly asioOutputChannel: "asioOutputChannel";
    readonly exclusiveMode: "exclusiveMode";
    readonly echoCancel: "echoCancel";
    readonly noiseSuppression: "noiseSuppression";
    readonly noiseSuppression2: "noiseSuppression2";
    readonly noiseSuppression2Strength: "noiseSuppression2Strength";
    readonly tran: "tran";
    readonly formantShift: "formantShift";
    readonly useONNX: "useONNX";
    readonly silentThreshold: "silentThreshold";
    readonly vadEnabled: "vadEnabled";
    readonly vadThreshold: "vadThreshold";
    readonly extraConvertSize: "extraConvertSize";
    readonly lookaheadSize: "lookaheadSize";
    readonly rmsMixRate: "rmsMixRate";
    readonly indexRatio: "indexRatio";
    readonly indexTopK: "indexTopK";
    readonly indexGateStrength: "indexGateStrength";
    readonly indexSmooth: "indexSmooth";
    readonly indexSearchDevice: "indexSearchDevice";
    readonly protect: "protect";
    readonly forceFp32: "forceFp32";
    readonly inferencePrecision: "inferencePrecision";
    readonly disableJit: "disableJit";
    readonly useTensorRT: "useTensorRT";
    readonly useCudaGraph: "useCudaGraph";
    readonly modelSamplingRate: "modelSamplingRate";
    readonly silenceFront: "silenceFront";
    readonly activeModelId: "activeModelId";
    readonly inputSampleRate: "inputSampleRate";
    readonly audioEffects: "audioEffects";
    readonly audioBackgrounds: "audioBackgrounds";
    readonly formantProfileActive: "formantProfileActive";
    readonly formantProfileTargetEnvelope: "formantProfileTargetEnvelope";
    readonly formantProfileTargetSr: "formantProfileTargetSr";
    readonly formantProfileInputEnvelope: "formantProfileInputEnvelope";
    readonly formantProfileInputSr: "formantProfileInputSr";
    readonly formantProfileStrength: "formantProfileStrength";
    readonly formantProfilePitchStats: "formantProfilePitchStats";
    readonly formantProfilePitchScale: "formantProfilePitchScale";
    readonly formantProfilePitchOffset: "formantProfilePitchOffset";
    readonly formantProfilePitchMode: "formantProfilePitchMode";
    readonly formantProfileFormantShift: "formantProfileFormantShift";
    readonly expFeatAlignEnabled: "expFeatAlignEnabled";
    readonly expFeatAlignStrength: "expFeatAlignStrength";
    readonly expF0VarMatchEnabled: "expF0VarMatchEnabled";
    readonly expF0VarMatchDamping: "expF0VarMatchDamping";
    readonly expIndexVoicedBoost: "expIndexVoicedBoost";
    readonly expPreVtlnEnabled: "expPreVtlnEnabled";
    readonly expPreVtlnWarp: "expPreVtlnWarp";
    readonly embedders: "embedders";
    readonly pitchExtractors: "pitchExtractors";
};
export type ServerSettingKey = (typeof ServerSettingKey)[keyof typeof ServerSettingKey];
export type BackgroundTrackMode = 'loop' | 'random';
export type BackgroundRandomConfig = {
    minPauseSec: number;
    maxPauseSec: number;
};
export type BackgroundTrack = {
    id: string;
    name: string;
    enabled: boolean;
    gainDb: number;
    mode: BackgroundTrackMode;
    loopPauseSec?: number;
    random?: BackgroundRandomConfig;
    filename: string;
};
export type BackgroundsConfiguration = BackgroundTrack[];
export type InferencePrecision = "amp_fp16" | "amp_bf16" | "fp32" | "fp16" | "bf16";
export type VoiceChangerServerSetting = {
    passThrough: boolean;
    passThroughEffects: boolean;
    agcEnabled: boolean;
    srcId: number;
    dstId: number;
    gpu: number;
    crossFadeOverlapSize: number;
    f0Factor: number;
    f0Detector: F0Detector;
    recordIO: number;
    enableServerAudio: number;
    serverAudioStated: number;
    serverAudioSampleRate: number;
    serverInputAudioSampleRate: number;
    serverOutputAudioSampleRate: number;
    serverMonitorAudioSampleRate: number;
    serverInputAudioBufferSize: number;
    serverOutputAudioBufferSize: number;
    serverInputDeviceId: number;
    serverOutputDeviceId: number;
    serverMonitorDeviceId: number;
    serverReadChunkSize: number;
    serverInputAudioGain: number;
    serverOutputAudioGain: number;
    serverMonitorAudioGain: number;
    asioInputChannel: number;
    asioOutputChannel: number;
    exclusiveMode: number;
    echoCancel: boolean;
    noiseSuppression: boolean;
    noiseSuppression2: boolean;
    noiseSuppression2Strength: "strong" | "medium" | "weak";
    tran: number;
    formantShift: number;
    useONNX: number;
    silentThreshold: number;
    vadEnabled: boolean;
    vadThreshold: number;
    extraConvertSize: number;
    lookaheadSize: number;
    rmsMixRate: number;
    indexRatio: number;
    indexTopK: number;
    indexGateStrength: number;
    indexSmooth: number;
    indexSearchDevice: "auto" | "gpu" | "cpu";
    protect: number;
    silenceFront: number;
    forceFp32: number;
    inferencePrecision: InferencePrecision;
    disableJit: number;
    useTensorRT: number;
    useCudaGraph: number;
    modelSamplingRate: ModelSamplingRate;
    activeModelId: string;
    inputSampleRate: InputSampleRate;
    audioEffects: AudioEffectsConfiguration;
    audioBackgrounds: BackgroundsConfiguration;
    formantProfileActive: boolean;
    formantProfileTargetEnvelope: string;
    formantProfileTargetSr: number;
    formantProfileInputEnvelope: string;
    formantProfileInputSr: number;
    formantProfileStrength: number;
    formantProfilePitchStats: string;
    formantProfilePitchScale: number;
    formantProfilePitchOffset: number;
    formantProfilePitchMode: string;
    formantProfileFormantShift: number;
    expFeatAlignEnabled: boolean;
    expFeatAlignStrength: number;
    expF0VarMatchEnabled: boolean;
    expF0VarMatchDamping: number;
    expIndexVoicedBoost: boolean;
    expPreVtlnEnabled: boolean;
    expPreVtlnWarp: number;
    embedders: ModelInfoDict;
    pitchExtractors: ModelInfoDict;
};
export interface ModelInfo {
    name: string;
    type: string;
    mandatory: boolean;
    downloaded: boolean;
}
export type ModelInfoDict = {
    [key: string]: ModelInfo;
};
export type TensorRTDownloadState = "idle" | "resolving" | "downloading" | "verifying" | "extracting" | "installed" | "error" | "cancelled";
export interface TensorRTStatus {
    supported: boolean;
    installed: boolean;
    managed: boolean;
    source: "managed" | "system" | "none";
    version: string;
    targetVersion: string;
    installDir: string;
    sizeBytes: number;
    pendingDelete: boolean;
    state: TensorRTDownloadState;
    progress: number;
    downloadedBytes: number;
    totalBytes: number;
    speedBytesPerSec: number;
    error: string | null;
    status?: string;
    message?: string;
}
export declare const embedders: ModelInfoDict;
export declare const pitchExtractors: ModelInfoDict;
type ModelSlot = {
    modelId: string;
    voiceChangerType: VoiceChangerType;
    name: string;
    description: string;
    credit: string;
    termsOfUseUrl: string;
    iconFile: string;
    speakers: {
        [key: number]: string;
    };
    isONNX: boolean;
};
export type RVCModelSlot = ModelSlot & {
    modelFile: string;
    modelFileOnnx: string;
    indexFile: string;
    defaultIndexRatio: number;
    defaultProtect: number;
    defaultTune: number;
    defaultFormantShift: number;
    modelType: RVCModelType;
    modelTypeOnnx: string;
    embedder: string;
    version: string;
    vocoder?: string;
    author?: string;
    embChannels: number;
    f0: boolean;
    samplingRate: number;
    deprecated: boolean;
};
export type ModelLayoutModelItem = {
    type: "model";
    id: string;
};
export type ModelLayoutGroupItem = {
    type: "group";
    id: string;
    name: string;
    collapsed: boolean;
};
export type ModelLayoutItem = ModelLayoutModelItem | ModelLayoutGroupItem;
export type ModelSlotUnion = RVCModelSlot;
export type ServerAudioDevice = {
    index: number;
    name: string;
    hostAPI: string;
    maxInputChannels: number;
    maxOutputChannels: number;
    default_samplerate: number;
};
export type ServerInfo = VoiceChangerServerSetting & {
    status: string;
    modelSlots: ModelSlotUnion[];
    modelLayout?: ModelLayoutItem[];
    uploadedModelId?: string;
    serverAudioInputDevices: ServerAudioDevice[];
    serverAudioOutputDevices: ServerAudioDevice[];
    gpus: {
        id: number;
        name: string;
        memory: number;
    }[];
    maxInputLength: number;
    voiceChangerParams: {
        model_dir: string;
    };
    audioEffectsSchema: AudioEffectsSchema;
    audioEffectsProviders: AudioEffectsProvidersResponse;
};
export declare const DefaultServerSetting: ServerInfo;
export type WorkletSetting = {};
export declare const Protocol: {
    readonly ws: "ws";
    readonly sio: "sio";
    readonly rest: "rest";
};
export type Protocol = (typeof Protocol)[keyof typeof Protocol];
export declare const SendingSampleRate: {
    readonly "48000": 48000;
    readonly "44100": 44100;
    readonly "24000": 24000;
};
export type SendingSampleRate = (typeof SendingSampleRate)[keyof typeof SendingSampleRate];
export declare const DownSamplingMode: {
    readonly decimate: "decimate";
    readonly average: "average";
};
export type DownSamplingMode = (typeof DownSamplingMode)[keyof typeof DownSamplingMode];
export type WorkletNodeSetting = {
    serverUrl: string;
    protocol: Protocol;
    sendingSampleRate: SendingSampleRate;
    inputChunkNum: number;
    downSamplingMode: DownSamplingMode;
    playBufferCushion: number;
};
export declare const SampleRate: {
    readonly "48000": 48000;
};
export type SampleRate = (typeof SampleRate)[keyof typeof SampleRate];
export type VoiceChangerClientSetting = {
    audioInput: string | MediaStream | null;
    sampleRate: SampleRate;
    echoCancel: boolean;
    noiseSuppression: boolean;
    noiseSuppression2: boolean;
    agcEnabled: boolean;
    inputGain: number;
    outputGain: number;
    monitorGain: number;
    passThroughConfirmationSkip: boolean;
};
export type ClientSetting = {
    workletSetting: WorkletSetting;
    workletNodeSetting: WorkletNodeSetting;
    voiceChangerClientSetting: VoiceChangerClientSetting;
};
export declare const DefaultClientSettng: ClientSetting;
export declare const VOICE_CHANGER_CLIENT_EXCEPTION: {
    readonly ERR_SIO_CONNECT_FAILED: "ERR_SIO_CONNECT_FAILED";
    readonly ERR_SIO_INVALID_RESPONSE: "ERR_SIO_INVALID_RESPONSE";
    readonly ERR_REST_INVALID_RESPONSE: "ERR_REST_INVALID_RESPONSE";
    readonly ERR_MIC_STREAM_NOT_INITIALIZED: "ERR_MIC_STREAM_NOT_INITIALIZED";
    readonly ERR_INTERNAL_AUDIO_PROCESS_CALLBACK_IS_NOT_INITIALIZED: "ERR_INTERNAL_AUDIO_PROCESS_CALLBACK_IS_NOT_INITIALIZED";
    readonly ERR_GENERIC_VOICE_CHANGER_EXCEPTION: "ERR_GENERIC_VOICE_CHANGER_EXCEPTION";
};
export type VOICE_CHANGER_CLIENT_EXCEPTION = (typeof VOICE_CHANGER_CLIENT_EXCEPTION)[keyof typeof VOICE_CHANGER_CLIENT_EXCEPTION];
export declare const INDEXEDDB_DB_APP_NAME = "INDEXEDDB_KEY_VOICE_CHANGER";
export declare const INDEXEDDB_DB_NAME = "INDEXEDDB_KEY_VOICE_CHANGER_DB";
export declare const INDEXEDDB_KEY_CLIENT = "INDEXEDDB_KEY_VOICE_CHANGER_LIB_CLIENT";
export declare const INDEXEDDB_KEY_SERVER = "INDEXEDDB_KEY_VOICE_CHANGER_LIB_SERVER";
export declare const INDEXEDDB_KEY_MODEL_DATA = "INDEXEDDB_KEY_VOICE_CHANGER_LIB_MODEL_DATA";
export type OnnxExporterInfo = {
    status: string;
    path: string;
    filename: string;
};
export type MergeElement = {
    modelId: string;
    strength: number;
};
export type MergeModelRequest = {
    voiceChangerType: VoiceChangerType;
    command: "mix";
    files: MergeElement[];
};
export {};
