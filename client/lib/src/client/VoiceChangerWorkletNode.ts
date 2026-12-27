import { VoiceChangerWorkletProcessorRequest } from "../../worklet/src/voice-changer-worklet-processor";
import {
  DefaultClientSettng,
  //DownSamplingMode,
  VOICE_CHANGER_CLIENT_EXCEPTION,
  WorkletNodeSetting,
  WorkletSetting,
} from "../const";
import { io, Socket } from "socket.io-client";
import { DefaultEventsMap } from "@socket.io/component-emitter";
import { ServerRestClient } from "./ServerRestClient";
import * as msgpackrParser from "./sio/msgpackr";

export type VoiceChangerWorkletListener = {
  notifySendBufferingTime: (time: number) => void;
  notifyPerformanceStats: (ping: number, vol: number, perf: number[]) => void;
  notifyException: (
    code: VOICE_CHANGER_CLIENT_EXCEPTION,
    message: string
  ) => void;
  notifyPop?: (type: string, timestamp: string, count: number) => void;
};

export class VoiceChangerWorkletNode extends AudioWorkletNode {
  private listener: VoiceChangerWorkletListener;

  private setting: WorkletNodeSetting = DefaultClientSettng.workletNodeSetting;
  private requestChunks: Int16Array = new Int16Array(this.setting.inputChunkNum * 128);
  private ditherState = 0x4f1bbcdc;
  private chunkCounter: number = 0;
  private socket: Socket<DefaultEventsMap, DefaultEventsMap> | null = null;
  private wsSocket: WebSocket | null = null;
  private wsReconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private socketGeneration: number = 0;
  private restClient: ServerRestClient | null = null;
  private restClientUrl: string = "";
  private restInFlight = 0;
  private readonly maxRestInFlight = 2;
  private restSeq = 0;
  private lastAppliedRestSeq = 0;
  private restControllers = new Set<AbortController>();
  private readonly restTimeoutMs = 5000;
  // performance monitor
  private bufferStart = 0;

  private isOutputRecording = false;
  private recordingOutputChunk: Float32Array[] = [];
  private outputNode: VoiceChangerWorkletNode | null = null;
  private textDecoder = new TextDecoder("utf-8");

  private isActive: boolean = false;
  private stopTimeout: ReturnType<typeof setTimeout> | null = null;

  // Promises
  private startPromiseResolve:
    | ((value: void | PromiseLike<void>) => void)
    | null = null;
  private stopPromiseResolve:
    | ((value: void | PromiseLike<void>) => void)
    | null = null;

  constructor(context: AudioContext, listener: VoiceChangerWorkletListener) {
    super(context, "voice-changer-worklet-processor");
    this.port.onmessage = this.handleMessage.bind(this);
    this.listener = listener;
    const initConfigReq: VoiceChangerWorkletProcessorRequest = {
      requestType: "config",
      voice: new Float32Array(0),
      cushion: this.setting.playBufferCushion,
      inputChunkNum: this.setting.inputChunkNum,
    };
    this.port.postMessage(initConfigReq);
    console.log(`[worklet_node][voice-changer-worklet-processor] created.`);
  }

  setOutputNode = (outputNode: VoiceChangerWorkletNode | null) => {
    this.outputNode = outputNode;
  };

  // 設定
  updateSetting = (setting: WorkletNodeSetting) => {
    console.log(
      `[WorkletNode] Updating WorkletNode Setting,`,
      this.setting,
      setting
    );

    // Realloc buffer for both input and output nodes if chunk size has changed.
    if (setting.inputChunkNum !== this.setting.inputChunkNum) {
      this.requestChunks = new Int16Array(setting.inputChunkNum * 128);
      this.chunkCounter = 0;
    }

    // Do not connect output worklet to server on protocol change.
    // TODO: Refactor
    if (this.outputNode) {
      let recreateSocketIoRequired = (
        this.setting.serverUrl !== setting.serverUrl ||
        this.setting.protocol !== setting.protocol
      );

      this.setting = setting;
      if (recreateSocketIoRequired) {
        this.createSocketIO();
      }
    } else {
      this.setting = setting;
    }

    // Send updated cushion and chunk configuration to worklet processor
    const req: VoiceChangerWorkletProcessorRequest = {
      requestType: "config",
      voice: new Float32Array(0),
      cushion: setting.playBufferCushion,
      inputChunkNum: setting.inputChunkNum,
    };
    this.port.postMessage(req);
  };

  getSettings = (): WorkletNodeSetting => {
    return this.setting;
  };

  getSocketId = () => {
    return this.socket?.id;
  };

  // 処理
  createSocketIO = () => {
    const gen = ++this.socketGeneration;
    if (this.wsReconnectTimer) {
      clearTimeout(this.wsReconnectTimer);
      this.wsReconnectTimer = null;
    }
    if (this.socket) {
      this.socket.close();
      this.socket = null;
    }
    if (this.wsSocket) {
      this.wsSocket.onclose = null;
      this.wsSocket.onerror = null;
      this.wsSocket.onmessage = null;
      this.wsSocket.close();
      this.wsSocket = null;
    }

    const baseUrl =
      this.setting.serverUrl ||
      (typeof window !== "undefined" ? window.location.origin : "");
    if (!baseUrl) {
      return;
    }

    if (this.setting.protocol === "sio") {
      this.socket = io(baseUrl + "/test", { parser: msgpackrParser });
      this.socket.on("connect_error", (err) => {
        this.listener.notifyException(
          VOICE_CHANGER_CLIENT_EXCEPTION.ERR_SIO_CONNECT_FAILED,
          `[SIO] rconnection failed ${err}`
        );
      });
      this.socket.on("connect", () => {
        // console.log(`[SIO] connect to ${baseUrl}`);
        // console.log(`[SIO] ${this.socket?.id}`);
      });
      this.socket.on("close", function () {
        // console.log(`[SIO] close socket`);
      });

      this.socket.on("message", () => {
        // console.log("message");
      });

      this.socket.on("error", (response: any) => {
        const [error_code, error_message] = response;
        if (error_code == 'ERR_SAMPLE_RATE_NOT_SUPPORTED') {
          this.listener.notifyException(error_code, error_message)
        } else {
          this.listener.notifyException(
            "ERR_GENERIC_VOICE_CHANGER_EXCEPTION",
            "An error occurred during voice conversion. Check command line window for more details."
          )
        }
      });

      // Dedicated message for server mode
      this.socket.on("server_stats", (response: any[]) => {
        const [vol, perf] = response;
        // There is no response delay in server mode.
        this.listener.notifyPerformanceStats(0, vol, perf);
      });

      this.socket.on("response", (response: any[]) => {
        if (!this.isActive) {
          return;
        }
        const [sendTimestamp, audio, ping, vol, perf] = response
        // NOTE: Large integers are packed as BigInt
        const totalPing = Date.now() - Number(sendTimestamp) + ping;

        if (audio.byteLength < 128 * 2) {
          this.listener.notifyException(
            VOICE_CHANGER_CLIENT_EXCEPTION.ERR_SIO_INVALID_RESPONSE,
            `[SIO] Received data is too short ${audio.byteLength}`
          );
        } else {
          if (this.outputNode != null) {
            this.outputNode.postReceivedVoice(audio);
          } else {
            this.postReceivedVoice(audio);
          }
          this.listener.notifyPerformanceStats(totalPing, vol, perf);
        }
      });
    } else if (this.setting.protocol === "ws" || this.setting.protocol === "rest") {
      const wsUrl = baseUrl.replace(/^http/, "ws") + "/ws/voice";
      // console.log(`[WS] Connecting to ${wsUrl}`);
      const ws = new WebSocket(wsUrl);
      ws.binaryType = "arraybuffer";
      this.wsSocket = ws;

      ws.onerror = (err) => {
        if (this.socketGeneration !== gen) return;
        console.warn("[WS] connection error:", err);
        if (this.setting.protocol === "ws") {
          this.listener.notifyException(
            VOICE_CHANGER_CLIENT_EXCEPTION.ERR_SIO_CONNECT_FAILED,
            `[WS] connection failed ${err}`
          );
        }
      };

      ws.onopen = () => {
        // console.log(`[WS] connected to ${wsUrl}`);
      };

      ws.onclose = () => {
        if (
          this.socketGeneration === gen &&
          (this.setting.protocol === "ws" || this.setting.protocol === "rest")
        ) {
          this.wsReconnectTimer = setTimeout(() => {
            if (this.socketGeneration === gen) {
              this.createSocketIO();
            }
          }, 1500);
        }
      };

      ws.onmessage = async (event: MessageEvent) => {
        const arrayBuffer = event.data as ArrayBuffer;
        if (arrayBuffer.byteLength < 30) {
          this.listener.notifyException(
            VOICE_CHANGER_CLIENT_EXCEPTION.ERR_SIO_INVALID_RESPONSE,
            `[WS] Received data is too short ${arrayBuffer.byteLength}`
          );
          return;
        }

        const view = new DataView(arrayBuffer);
        const sendTimestamp = Number(view.getBigInt64(0, true));
        const ping = view.getInt32(8, true);
        const vol = view.getFloat32(12, true);
        const perf0 = view.getFloat32(16, true);
        const perf1 = view.getFloat32(20, true);
        const perf2 = view.getFloat32(24, true);
        const hasError = view.getUint8(28) === 1;
        const isServerStats = view.getUint8(29) === 1;

        const totalPing = Date.now() - sendTimestamp + ping;

        if (hasError) {
          const errorMsg = this.textDecoder.decode(new Uint8Array(arrayBuffer, 30));
          this.listener.notifyException("ERR_GENERIC_VOICE_CHANGER_EXCEPTION", errorMsg);
          return;
        }

        if (isServerStats) {
          this.listener.notifyPerformanceStats(0, vol, [perf0, perf1, perf2]);
          return;
        }

        if (!this.isActive) {
          return;
        }

        const audio = new Uint8Array(arrayBuffer, 30);

        if (audio.byteLength < 128 * 2) {
          this.listener.notifyException(
            VOICE_CHANGER_CLIENT_EXCEPTION.ERR_SIO_INVALID_RESPONSE,
            `[WS] Received data is too short ${audio.byteLength}`
          );
        } else {
          if (this.outputNode != null) {
            this.outputNode.postReceivedVoice(audio);
          } else {
            this.postReceivedVoice(audio);
          }
          this.listener.notifyPerformanceStats(totalPing, vol, [perf0, perf1, perf2]);
        }
      };
    }
  };

  postReceivedVoice = (u8data: Uint8Array) => {
    const dataLength = Math.floor(u8data.length / 2);
    let i16Data: Int16Array;
    if (u8data.byteOffset % 2 === 0) {
      i16Data = new Int16Array(u8data.buffer, u8data.byteOffset, dataLength);
    } else {
      const aligned = u8data.slice();
      i16Data = new Int16Array(aligned.buffer, aligned.byteOffset, dataLength);
    }
    const f32Data = new Float32Array(dataLength);
    
    // Fast hardware-friendly vector division instead of manual bit-shifting and sign checks
    for (let i = 0; i < dataLength; i++) {
      f32Data[i] = i16Data[i] / 32768.0;
    }

    if (this.isOutputRecording) {
      this.recordingOutputChunk.push(f32Data.slice());
    }

    const req: VoiceChangerWorkletProcessorRequest = {
      requestType: "voice",
      voice: f32Data,
    };
    this.port.postMessage(req, [f32Data.buffer]);
  };

  handleMessage(event: any) {
    // console.log(`[Node:handleMessage_] `, event.data.volume);
    if (event.data.responseType === "start_ok") {
      if (this.startPromiseResolve) {
        this.startPromiseResolve();
        this.startPromiseResolve = null;
      }
    } else if (event.data.responseType === "stop_ok") {
      if (this.stopTimeout) {
        clearTimeout(this.stopTimeout);
        this.stopTimeout = null;
      }
      if (this.stopPromiseResolve) {
        this.stopPromiseResolve();
        this.stopPromiseResolve = null;
      }
    } else if (event.data.responseType === "inputChunk") {
      if (!this.isActive) {
        return;
      }
      const inputChunk = event.data.inputChunk as Int16Array | undefined;
      if (inputChunk && inputChunk.byteLength > 0) {
        const buffer =
          inputChunk.byteOffset === 0 && inputChunk.byteLength === inputChunk.buffer.byteLength
            ? inputChunk.buffer
            : inputChunk.slice().buffer;
        this.sendBuffer(buffer);
        this.listener.notifySendBufferingTime(Date.now() - this.bufferStart);
        this.bufferStart = Date.now();
      }
    } else if (event.data.responseType === "inputData") {
      if (!this.isActive) {
        return;
      }
      const inputData = event.data.inputData as Float32Array;
      // console.log("receive input data", inputData);

      // Float to Int16 (internalの場合はfloatのまま行く。)
      const offset = inputData.length * this.chunkCounter;
      for (let i = 0; i < inputData.length; i++) {
        let s = Math.max(-1, Math.min(1, inputData[i]));
        const x = this.randomUnit() - this.randomUnit();
        const scaled = (s < 0 ? s * 0x8000 : s * 0x7fff) + x;
        this.requestChunks[offset + i] = Math.max(-32768, Math.min(32767, Math.round(scaled)));
      }

      //// リクエストバッファの中身が、リクエスト送信数と違う場合は処理終了。
      if (this.chunkCounter < this.setting.inputChunkNum - 1) {
        this.chunkCounter++;
        return;
      }

      this.sendBuffer(this.requestChunks.buffer);
      this.chunkCounter = 0;

      this.listener.notifySendBufferingTime(Date.now() - this.bufferStart);
      this.bufferStart = Date.now();
    } else if (event.data.responseType === "pop_detected") {
      const { type, count } = event.data;
      const timestamp = new Date().toLocaleTimeString();
      // console.warn(`[Audio Diagnostic] Pop/Click detected! Type: ${type}, Count: ${count || 1} at ${timestamp}`);
      if (this.listener.notifyPop) {
        this.listener.notifyPop(type, timestamp, count || 1);
      }
    } else {
      // console.warn(
      //   `[worklet_node][voice-changer-worklet-processor] unknown response ${event.data.responseType}`,
      //   event.data
      // );
    }
  }

  private randomUnit = (): number => {
    let x = this.ditherState | 0;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.ditherState = x | 0;
    return (x >>> 0) / 4294967296;
  };

  private sendBuffer = async (newBuffer: ArrayBuffer) => {
    const timestamp = Date.now();
    if (this.setting.protocol === "ws") {
      if (!this.wsSocket || this.wsSocket.readyState !== WebSocket.OPEN) {
        // console.warn(`ws is not initialized or not open`);
        return;
      }
      const combined = new ArrayBuffer(8 + newBuffer.byteLength);
      const view = new DataView(combined);
      view.setBigInt64(0, BigInt(timestamp), true);
      const dest = new Uint8Array(combined, 8);
      const src = new Uint8Array(newBuffer);
      dest.set(src);
      this.wsSocket.send(combined);
    } else if (this.setting.protocol === "sio") {
      if (!this.socket) {
        // console.warn(`sio is not initialized`);
        return;
      }
      // console.log("emit!")
      this.socket.emit("request_message", [timestamp, newBuffer]);
    } else if (this.setting.protocol === "rest") {
      if (this.restInFlight >= this.maxRestInFlight) return;
      if (!this.restClient || this.restClientUrl !== this.setting.serverUrl) {
        this.restClientUrl = this.setting.serverUrl;
        this.restClient = new ServerRestClient(this.restClientUrl);
      }
      const client = this.restClient;
      const seq = ++this.restSeq;
      const controller = typeof AbortController !== "undefined" ? new AbortController() : undefined;
      if (controller) this.restControllers.add(controller);
      const timeoutId = setTimeout(() => controller?.abort(), this.restTimeoutMs);
      this.restInFlight++;
      try {
        const data = await client.postVoice(timestamp, newBuffer, controller?.signal);
        if (!this.isActive || seq < this.lastAppliedRestSeq) return;
        this.lastAppliedRestSeq = seq;
        const totalPing = Date.now() - Number(data.sendTimestamp) + data.ping;
        if (data.error) {
          const { code, message } = data.details;
          if (code == 'ERR_SAMPLE_RATE_NOT_SUPPORTED') {
            this.listener.notifyException(code, message);
          } else {
            this.listener.notifyException(
              "ERR_GENERIC_VOICE_CHANGER_EXCEPTION",
              "An error occurred during voice conversion. Check command line window for more details."
            );
          }
          return;
        }
        const audio = data.audio;
        if (audio.byteLength < 128 * 2) {
          this.listener.notifyException(
            VOICE_CHANGER_CLIENT_EXCEPTION.ERR_SIO_INVALID_RESPONSE,
            `[REST] Received data is too short ${audio.byteLength}`
          );
        } else {
          if (this.outputNode != null) {
            this.outputNode.postReceivedVoice(audio);
          } else {
            this.postReceivedVoice(audio);
          }
        }
        this.listener.notifyPerformanceStats(totalPing, data.vol, data.perf);
      } catch (err: any) {
        if (err?.name !== "AbortError") {
          try {
            this.listener.notifyException(
              "ERR_GENERIC_VOICE_CHANGER_EXCEPTION",
              err?.message || "REST voice request failed"
            );
          } catch {
            console.warn("[WorkletNode] REST request failed", err);
          }
        }
      } finally {
        clearTimeout(timeoutId);
        if (controller) this.restControllers.delete(controller);
        this.restInFlight = Math.max(0, this.restInFlight - 1);
      }
    } else {
      throw "unknown protocol";
    }
  };

  // Worklet操作
  configure = (_: WorkletSetting) => {
    const req: VoiceChangerWorkletProcessorRequest = {
      requestType: "config",
      voice: new Float32Array(1),
    };
    this.port.postMessage(req);
  };

  start = async () => {
    this.isActive = true;
    this.requestChunks = new Int16Array(this.setting.inputChunkNum * 128);
    this.chunkCounter = 0;
    this.bufferStart = Date.now();

    if (this.stopTimeout) {
      clearTimeout(this.stopTimeout);
      this.stopTimeout = null;
    }
    if (this.stopPromiseResolve) {
      this.stopPromiseResolve();
      this.stopPromiseResolve = null;
    }
    if (this.startPromiseResolve) {
      this.startPromiseResolve();
      this.startPromiseResolve = null;
    }

    const p = new Promise<void>((resolve) => {
      this.startPromiseResolve = resolve;
    });
    const req: VoiceChangerWorkletProcessorRequest = {
      requestType: "start",
      voice: new Float32Array(1),
      inputChunkNum: this.setting.inputChunkNum,
    };
    this.port.postMessage(req);
    await p;
  };
  stop = async () => {
    this.isActive = false;
    this.abortRestRequests();
    this.lastAppliedRestSeq = this.restSeq;
    if (this.startPromiseResolve) {
      this.startPromiseResolve();
      this.startPromiseResolve = null;
    }
    if (this.stopTimeout) {
      clearTimeout(this.stopTimeout);
      this.stopTimeout = null;
    }
    if (this.stopPromiseResolve) {
      this.stopPromiseResolve();
      this.stopPromiseResolve = null;
    }

    const p = new Promise<void>((resolve) => {
      this.stopPromiseResolve = resolve;
      this.stopTimeout = setTimeout(() => {
        this.stopTimeout = null;
        if (this.stopPromiseResolve) {
          this.stopPromiseResolve();
          this.stopPromiseResolve = null;
        }
      }, 500);
    });
    const req: VoiceChangerWorkletProcessorRequest = {
      requestType: "stop",
      voice: new Float32Array(1),
    };
    this.port.postMessage(req);
    await p;
  };

  private abortRestRequests = () => {
    for (const controller of this.restControllers) controller.abort();
    this.restControllers.clear();
  };

  dispose = async () => {
    await this.stop();
    if (this.wsReconnectTimer) {
      clearTimeout(this.wsReconnectTimer);
      this.wsReconnectTimer = null;
    }
    if (this.wsSocket) {
      this.wsSocket.onclose = null;
      this.wsSocket.onerror = null;
      this.wsSocket.onmessage = null;
      this.wsSocket.close();
      this.wsSocket = null;
    }
    this.socket?.close();
    this.socket = null;
    this.port.onmessage = null;
    this.outputNode = null;
  };
  trancateBuffer = () => {
    const req: VoiceChangerWorkletProcessorRequest = {
      requestType: "trancateBuffer",
      voice: new Float32Array(1),
    };
    this.port.postMessage(req);
  };

  startOutputRecording = () => {
    this.recordingOutputChunk = [];
    this.isOutputRecording = true;
  };
  stopOutputRecording = () => {
    this.isOutputRecording = false;

    const dataSize = this.recordingOutputChunk.reduce((prev, cur) => {
      return prev + cur.length;
    }, 0);
    const samples = new Float32Array(dataSize);
    let sampleIndex = 0;
    for (let i = 0; i < this.recordingOutputChunk.length; i++) {
      for (let j = 0; j < this.recordingOutputChunk[i].length; j++) {
        samples[sampleIndex] = this.recordingOutputChunk[i][j];
        sampleIndex++;
      }
    }
    return samples;
  };
}
