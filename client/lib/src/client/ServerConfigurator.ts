import { MergeModelRequest, ModelLayoutItem, ServerSettingKey } from "../const";
import { ServerRestClient } from "./ServerRestClient";

export class ServerConfigurator {
    private restClient;

    constructor(serverUrl: string) {
        this.restClient = new ServerRestClient(serverUrl);
    }

    getSettings = async () => {
        return this.restClient.getSettings();
    };

    getPerformance = async () => {
        return this.restClient.getPerformance();
    };

    updateSettings = async (key: ServerSettingKey, val: string) => {
        return this.restClient.updateSettings(key, val);
    };

    uploadFile2 = async (dir: string, file: File, onprogress: (progress: number, end: boolean) => void) => {
        return this.restClient.uploadFile2(dir, file, onprogress);
    };

    uploadFile = async (buf: ArrayBuffer, filename: string, onprogress: (progress: number, end: boolean) => void) => {
        return this.restClient.uploadFile(buf, filename, onprogress);
    };

    concatUploadedFile = async (filename: string, chunkNum: number) => {
        return this.restClient.concatUploadedFile(filename, chunkNum);
    };

    loadModel = async (isHalf: boolean, params: string = "{}") => {
        return this.restClient.loadModel(isHalf, params);
    };

    deleteModel = async (modelId: string) => {
        return this.restClient.deleteModel(modelId);
    };

    reorderModels = async (order: string[]) => {
        return this.restClient.reorderModels(order);
    };

    updateModelLayout = async (layout: ModelLayoutItem[]) => {
        return this.restClient.updateModelLayout(layout);
    };

    uploadAssets = async (params: string) => {
        return this.restClient.uploadAssets(params);
    };

    //-------------- Background Sounds --------------
    loadSound = async (params: string = "{}") => {
        return this.restClient.loadSound(params);
    };

    updateSoundInfo = async (slot: string, key: string, val: string) => {
        return this.restClient.updateSoundInfo(slot, key, val);
    };

    deleteSound = async (slot: string) => {
        return this.restClient.deleteSound(slot);
    };

    getModelType = async () => {
        return this.restClient.getModelType();
    };

    export2onnx = async () => {
        return this.restClient.export2onnx();
    };

    mergeModel = async (req: MergeModelRequest) => {
        return this.restClient.mergeModel(req);
    };

    updateModelDefault = async () => {
        return this.restClient.updateModelDefault();
    };

    updateModelInfo = async (modelId: string, key: string, val: string) => {
        return this.restClient.updateModelInfo(modelId, key, val);
    };

    //-------------- Pretrained Models --------------
    downloadPretrained = async (model_key: string) => {
        return this.restClient.downloadPretrained(model_key);
    };
    deletePretrained = async (model_key: string) => {
        return this.restClient.deletePretrained(model_key);
    };

    //-------------- TensorRT Runtime --------------
    getTensorRTStatus = async () => {
        return this.restClient.getTensorRTStatus();
    };
    downloadTensorRT = async () => {
        return this.restClient.downloadTensorRT();
    };
    cancelTensorRTDownload = async () => {
        return this.restClient.cancelTensorRTDownload();
    };
    deleteTensorRT = async () => {
        return this.restClient.deleteTensorRT();
    };
}
