import { MergeModelRequest, ModelLayoutItem, OnnxExporterInfo, ServerInfo, ServerSettingKey, TensorRTStatus } from "../const";
import { pack, unpack } from 'msgpackr';

type FileChunk = {
    hash: number;
    chunk: ArrayBuffer;
};

export class ServerRestClient {
    private serverUrl = "";

    constructor(serverUrl: string) {
        this.serverUrl = serverUrl;
    }

    private buildCacheBustedUrl = (path: string): string => {
        const base = this.serverUrl + path;
        const sep = base.includes("?") ? "&" : "?";
        return `${base}${sep}_cb=${Date.now()}`;
    };

    getSettings = async () => {
        const url = this.buildCacheBustedUrl("/info");
        const info = await new Promise<ServerInfo>((resolve) => {
            const request = new Request(url, {
                method: "GET",
                cache: "no-store",
            });
            fetch(request).then(async (response) => {
                const json = (await response.json()) as ServerInfo;
                resolve(json);
            });
        });
        return info;
    };

    getPerformance = async () => {
        const url = this.buildCacheBustedUrl("/performance");
        const info = await new Promise<number[]>((resolve) => {
            const request = new Request(url, {
                method: "GET",
                cache: "no-store",
            });
            fetch(request).then(async (response) => {
                const json = (await response.json()) as number[];
                resolve(json);
            });
        });
        return info;
    };

    updateSettings = async (key: ServerSettingKey, val: string) => {
        const url = this.serverUrl + "/update_settings";
        const info = await new Promise<ServerInfo>(async (resolve) => {
            const formData = new FormData();
            formData.append("key", key);
            formData.append("val", val);
            const request = new Request(url, {
                method: "POST",
                body: formData,
            });
            const res = (await (await fetch(request)).json()) as ServerInfo;
            resolve(res);
        });
        return info;
    };

    uploadFile2 = async (dir: string, file: File, onprogress: (progress: number, end: boolean) => void) =>
        new Promise((resolve, reject) => {
            const url = this.serverUrl + "/upload_file";
            const filename = dir + file.name;
            const xhr = new XMLHttpRequest();
            xhr.upload.addEventListener('progress', e => onprogress((e.loaded / e.total) * 100, false));
            xhr.addEventListener('load', () => resolve({ status: xhr.status, body: xhr.responseText }));
            xhr.addEventListener('error', () => reject(new Error('File upload failed')));
            xhr.addEventListener('abort', () => reject(new Error('File upload aborted')));
            xhr.open('POST', url, true);
            const formData = new FormData();
            formData.append("file", file);
            formData.append("filename", filename);
            xhr.send(formData);
        });

    uploadFile = async (buf: ArrayBuffer, filename: string, onprogress: (progress: number, end: boolean) => void) => {
        const url = this.serverUrl + "/upload_file";
        onprogress(0, false);
        const size = 1024 * 1024;
        const fileChunks: FileChunk[] = [];
        let index = 0; // index値
        for (let cur = 0; cur < buf.byteLength; cur += size) {
            fileChunks.push({
                hash: index++,
                chunk: buf.slice(cur, cur + size),
            });
        }

        const chunkNum = fileChunks.length;
        // console.log("FILE_CHUNKS:", chunkNum, fileChunks)

        while (true) {
            const promises: Promise<void>[] = [];
            for (let i = 0; i < 10; i++) {
                const chunk = fileChunks.shift();
                if (!chunk) {
                    break;
                }
                const p = new Promise<void>((resolve) => {
                    const formData = new FormData();
                    formData.append("file", new Blob([chunk.chunk]));
                    formData.append("filename", `${filename}_${chunk.hash}`);
                    const request = new Request(url, {
                        method: "POST",
                        body: formData,
                    });
                    fetch(request).then(async (_response) => {
                        // console.log(await response.text())
                        resolve();
                    });
                });

                promises.push(p);
            }
            await Promise.all(promises);
            if (fileChunks.length == 0) {
                break;
            }
            onprogress(Math.floor(((chunkNum - fileChunks.length) / (chunkNum + 1)) * 100), false);
        }
        return chunkNum;
    };

    concatUploadedFile = async (filename: string, chunkNum: number) => {
        const url = this.serverUrl + "/concat_uploaded_file";
        await new Promise<void>((resolve) => {
            const formData = new FormData();
            formData.append("filename", filename);
            formData.append("filenameChunkNum", "" + chunkNum);
            const request = new Request(url, {
                method: "POST",
                body: formData,
            });
            fetch(request).then(async (response) => {
                console.log(await response.text());
                resolve();
            });
        });
    };

    loadModel = async (isHalf: boolean, params: string = "{}") => {
        if (isHalf == undefined || isHalf == null) {
            console.warn("isHalf is invalid value", isHalf);
            isHalf = false;
        }
        const url = this.serverUrl + "/load_model";
        const info = new Promise<ServerInfo>(async (resolve) => {
            const formData = new FormData();
            formData.append("isHalf", "" + isHalf);
            formData.append("params", params);

            const request = new Request(url, {
                method: "POST",
                body: formData,
            });
            const res = (await (await fetch(request)).json()) as ServerInfo;
            resolve(res);
        });
        return info;
    };

    deleteModel = async (modelId: string) => {
        const url = this.serverUrl + "/delete_model";
        const info = new Promise<ServerInfo>(async (resolve) => {
            const formData = new FormData();
            formData.append("modelId", modelId);

            const request = new Request(url, {
                method: "POST",
                body: formData,
            });
            const res = (await (await fetch(request)).json()) as ServerInfo;
            resolve(res);
        });
        return info;
    };

    reorderModels = async (order: string[]) => {
        const url = this.serverUrl + "/reorder_models";
        const info = new Promise<ServerInfo>(async (resolve) => {
            const formData = new FormData();
            formData.append("order", JSON.stringify(order));

            const request = new Request(url, {
                method: "POST",
                body: formData,
            });
            const res = (await (await fetch(request)).json()) as ServerInfo;
            resolve(res);
        });
        return info;
    };

    updateModelLayout = async (layout: ModelLayoutItem[]) => {
        const url = this.serverUrl + "/update_model_layout";
        const info = new Promise<ServerInfo>(async (resolve) => {
            const formData = new FormData();
            formData.append("layout", JSON.stringify(layout));

            const request = new Request(url, {
                method: "POST",
                body: formData,
            });
            const res = (await (await fetch(request)).json()) as ServerInfo;
            resolve(res);
        });
        return info;
    };

    uploadAssets = async (params: string) => {
        const url = this.serverUrl + "/upload_model_assets";
        const info = new Promise<ServerInfo>(async (resolve) => {
            const formData = new FormData();
            formData.append("params", params);

            const request = new Request(url, {
                method: "POST",
                body: formData,
            });
            const res = (await (await fetch(request)).json()) as ServerInfo;
            resolve(res);
        });
        return info;
    };

    getModelType = async () => {
        const url = this.buildCacheBustedUrl("/model_type");
        const info = await new Promise<ServerInfo>(async (resolve) => {
            const request = new Request(url, {
                method: "GET",
                cache: "no-store",
            });
            const res = (await (await fetch(request)).json()) as ServerInfo;
            resolve(res);
        });
        return info;
    };

    export2onnx = async () => {
        const url = this.buildCacheBustedUrl("/onnx");
        const info = await new Promise<OnnxExporterInfo>(async (resolve) => {
            const request = new Request(url, {
                method: "GET",
                cache: "no-store",
            });
            const res = (await (await fetch(request)).json()) as OnnxExporterInfo;
            resolve(res);
        });
        return info;
    };

    mergeModel = async (req: MergeModelRequest) => {
        const url = this.serverUrl + "/merge_model";
        const info = new Promise<ServerInfo>(async (resolve) => {
            const formData = new FormData();
            formData.append("request", JSON.stringify(req));

            const request = new Request(url, {
                method: "POST",
                body: formData,
            });
            const res = (await (await fetch(request)).json()) as ServerInfo;
            console.log("RESPONSE", res);
            resolve(res);
        });
        return info;
    };

    updateModelDefault = async () => {
        const url = this.serverUrl + "/update_model_default";
        const info = new Promise<ServerInfo>(async (resolve) => {
            const request = new Request(url, {
                method: "POST",
            });
            const res = (await (await fetch(request)).json()) as ServerInfo;
            console.log("RESPONSE", res);
            resolve(res);
        });
        return info;
    };

    updateModelInfo = async (modelId: string, key: string, val: string) => {
        const url = this.serverUrl + "/update_model_info";
        const newData = { modelId, key, val };

        const info = new Promise<ServerInfo>(async (resolve) => {
            const formData = new FormData();
            formData.append("newData", JSON.stringify(newData));

            const request = new Request(url, {
                method: "POST",
                body: formData,
            });
            const res = (await (await fetch(request)).json()) as ServerInfo;
            console.log("RESPONSE", res);
            resolve(res);
        });
        return info;
    };

    //-------------- Background Sounds --------------
    loadSound = async (params: string = "{}") => {
        const url = this.serverUrl + "/load_sound";
        const info = new Promise<ServerInfo>(async (resolve) => {
            const formData = new FormData();
            formData.append("params", params);

            const request = new Request(url, {
                method: "POST",
                body: formData,
            });
            const res = (await (await fetch(request)).json()) as ServerInfo;
            resolve(res);
        });
        return info;
    };

    updateSoundInfo = async (soundId: string, key: string, val: string) => {
        const url = `${this.serverUrl}/update_sound_info`;
        const formData = new FormData();
        formData.append('soundId', soundId);
        formData.append('key', key);
        formData.append('val', val);

        const request = new Request(url, {
            method: "POST",
            body: formData,
        });

        const res = await fetch(request);
        const info = (await res.json()) as ServerInfo;
        return info;
    };

    deleteSound = async (soundId: string) => {
        const url = `${this.serverUrl}/delete_sound`;
        const formData = new FormData();
        formData.append('soundId', soundId);

        const request = new Request(url, {
            method: "POST",
            body: formData,
        });

        const res = await fetch(request);
        const info = (await res.json()) as ServerInfo;
        return info;
    };

    //-------------- Pretrained Models --------------
    downloadPretrained = async (model_key: string) => {
        const url = this.serverUrl + "/download_pretrain";
        const info = new Promise<ServerInfo>(async (resolve) => {
            const formData = new FormData();
            formData.append("model_key", model_key);

            const request = new Request(url, {
                method: "POST",
                body: formData,
            });
            const res = (await (await fetch(request)).json()) as ServerInfo;
            resolve(res);
        });
        return info;
    };
    
    deletePretrained = async (model_key: string) => {
        const url = this.serverUrl + "/delete_pretrain";
        const info = new Promise<ServerInfo>(async (resolve) => {
            const formData = new FormData();
            formData.append("model_key", model_key);

            const request = new Request(url, {
                method: "POST",
                body: formData,
            });
            const res = (await (await fetch(request)).json()) as ServerInfo;
            resolve(res);
        });
        return info;
    };

    //-------------- TensorRT Runtime --------------
    private requestTensorRT = async (path: string, method: "GET" | "POST"): Promise<TensorRTStatus> => {
        const url = method === "GET" ? this.buildCacheBustedUrl(path) : this.serverUrl + path;
        const res = await fetch(url, {
            method,
            cache: "no-store",
        });
        let data: any = null;
        try {
            data = await res.json();
        } catch {
            // ignore non-JSON body
        }
        if (!res.ok) {
            throw new Error(data?.detail || res.statusText || `HTTP ${res.status}`);
        }
        return data as TensorRTStatus;
    };

    getTensorRTStatus = async (): Promise<TensorRTStatus> => {
        return this.requestTensorRT("/tensorrt/status", "GET");
    };

    downloadTensorRT = async (): Promise<TensorRTStatus> => {
        return this.requestTensorRT("/tensorrt/download", "POST");
    };

    cancelTensorRTDownload = async (): Promise<TensorRTStatus> => {
        return this.requestTensorRT("/tensorrt/cancel", "POST");
    };

    deleteTensorRT = async (): Promise<TensorRTStatus> => {
        return this.requestTensorRT("/tensorrt/delete", "POST");
    };

    // VoiceChangerWorkletNodeから呼び出される
    //// Restで音声変換
    postVoice = async (timestamp: number, buffer: ArrayBuffer) => {
        const url = this.serverUrl + "/test";

        const body = pack([timestamp, buffer])
        const res = await fetch(url, {
            method: "POST",
            headers: {
                Accept: "application/octet-stream",
                "Content-Type": "application/octet-stream",
            },
            body,
        });
        const data = new Uint8Array(await res.arrayBuffer());

        return unpack(data)
    };
}
