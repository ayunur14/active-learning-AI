import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { AnalysisPanel } from "./components/AnalysisPanel";
import { InferenceCanvas } from "./components/InferenceCanvas";
import { ModelAdapterView } from "./components/ModelAdapterView";
import { PaperReferenceView } from "./components/PaperReferenceView";
import { PromptInspectorView } from "./components/PromptInspectorView";
import { TopBar, type AppTab } from "./components/TopBar";
import { SAMPLE_SCENES } from "./data/sampleScenes";
import type {
  Detection,
  DetectorConfig,
  InferenceRunLog,
  InputSourceMode,
  VlmAnalysis,
  VlmConfig,
} from "./types/inference";
import {
  buildDetectionGuidedPrompt,
  DEFAULT_VLM_INSTRUCTION,
} from "./utils/promptBuilder";
import {
  PRETRAINED_DETECTOR_PRESETS,
  runTransformersInference,
} from "./utils/transformersDetector";
import { runLocalSmolVlmAnalysis } from "./utils/localVlm";
import {
  loadCustomOnnxModel,
  runOnnxYoloInference,
  type OnnxSessionHandle,
} from "./utils/yoloOnnx";

function cloneCanvas(source: HTMLCanvasElement): HTMLCanvasElement {
  const copy = document.createElement("canvas");
  copy.width = source.width;
  copy.height = source.height;
  const ctx = copy.getContext("2d");
  if (ctx) {
    ctx.drawImage(source, 0, 0);
  }
  return copy;
}

function canvasToBase64(canvas: HTMLCanvasElement, maxWidth = 1024): string {
  let targetCanvas = canvas;
  if (canvas.width > maxWidth) {
    const scale = maxWidth / canvas.width;
    const resized = document.createElement("canvas");
    resized.width = maxWidth;
    resized.height = Math.round(canvas.height * scale);
    const ctx = resized.getContext("2d");
    if (ctx) {
      ctx.drawImage(canvas, 0, 0, resized.width, resized.height);
      targetCanvas = resized;
    }
  }
  const dataUrl = targetCanvas.toDataURL("image/jpeg", 0.85);
  return dataUrl.split(",")[1] || "";
}

function buildDetectionSignature(detections: Detection[], sourceLabel: string): string {
  const summary = detections
    .map((d) => `${d.label}@${d.zone}`)
    .sort()
    .join("|");
  return `${sourceLabel}::${detections.length}::${summary}`;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<AppTab>("inference");
  const [sourceMode, setSourceMode] = useState<InputSourceMode>("sample");
  const [selectedSampleId, setSelectedSampleId] = useState<string>(SAMPLE_SCENES[0].id);

  const [detectorConfig, setDetectorConfig] = useState<DetectorConfig>({
    mode: "transformers-yolo",
    transformersModelId: "Xenova/yolos-tiny",
    confThreshold: 0.4,
    iouThreshold: 0.45,
    mapCocoToClassroom: true,
    customOnnxFileName: null,
    customOnnxClassNames: "hand-raising, reading, writing",
    customOnnxInputSize: 640,
    backendYoloMode: "server-gemini-vision",
    customBackendYoloUrl: "http://127.0.0.1:8000/predict",
  });

  const [vlmConfig, setVlmConfig] = useState<VlmConfig>({
    provider: "gemini",
    geminiModel: "gemini-3.1-flash-lite",
    customEndpointUrl: "http://127.0.0.1:8001/v1/chat/completions",
    customModelName: "Qwen/Qwen2.5-VL-7B-Instruct",
    customBearerToken: "",
    customInstruction: DEFAULT_VLM_INSTRUCTION,
    autoSyncMode: "on-change",
  });

  const [detections, setDetections] = useState<Detection[]>([]);
  const [yoloLatencyMs, setYoloLatencyMs] = useState<number | null>(null);
  const [streamFps, setStreamFps] = useState<number | null>(null);
  const [vlmLatencyMs, setVlmLatencyMs] = useState<number | null>(null);
  const [vlmAnalysis, setVlmAnalysis] = useState<VlmAnalysis | null>(null);
  const [yoloError, setYoloError] = useState<string | null>(null);
  const [vlmError, setVlmError] = useState<string | null>(null);

  const [isDetecting, setIsDetecting] = useState(false);
  const [isVlmRunning, setIsVlmRunning] = useState(false);
  const [isContinuous, setIsContinuous] = useState(false);
  const [showZoneGrid, setShowZoneGrid] = useState(true);
  const [showObjectIds, setShowObjectIds] = useState(true);
  const [modelLoadProgress, setModelLoadProgress] = useState<string | null>(null);
  const [onnxStatus, setOnnxStatus] = useState<string | null>(null);
  const [runLogs, setRunLogs] = useState<InferenceRunLog[]>([]);

  const onnxSessionRef = useRef<OnnxSessionHandle | null>(null);
  const detectInFlightRef = useRef(false);
  const vlmInFlightRef = useRef(false);
  const lastFrameTimeRef = useRef<number | null>(null);
  const lastVlmTimeRef = useRef<number>(0);
  const lastVlmSignatureRef = useRef<string | null>(null);
  const pendingTimerRef = useRef<number | null>(null);
  const pendingVlmRef = useRef<{
    detections: Detection[];
    canvas: HTMLCanvasElement;
    label: string;
    signature: string;
    yoloMs: number;
  } | null>(null);
  const captureFnRef = useRef<(() => { canvas: HTMLCanvasElement; label: string } | null) | null>(
    null
  );
  const detectionsRef = useRef<Detection[]>([]);
  detectionsRef.current = detections;

  const activeDetectorName = useMemo(() => {
    if (detectorConfig.mode === "transformers-yolo") {
      const preset = PRETRAINED_DETECTOR_PRESETS.find(
        (p) => p.id === detectorConfig.transformersModelId
      );
      return preset ? preset.label : detectorConfig.transformersModelId;
    }
    if (detectorConfig.mode === "custom-onnx") {
      return detectorConfig.customOnnxFileName
        ? `ONNX (${detectorConfig.customOnnxFileName})`
        : "Custom .ONNX (No file loaded)";
    }
    return detectorConfig.backendYoloMode === "custom-http"
      ? `Backend Proxy (${detectorConfig.customBackendYoloUrl})`
      : "Backend Server Vision (gemini-4-hydrogen)";
  }, [detectorConfig]);

  const activeVlmName = useMemo(() => {
    if (vlmConfig.provider === "browser-smolvlm") {
      return "SmolVLM-256M (Local Browser VLM)";
    }
    return vlmConfig.provider === "gemini"
      ? `${vlmConfig.geminiModel} (Cloud VLM)`
      : vlmConfig.customModelName || "Custom OpenAI-Compatible VLM";
  }, [vlmConfig]);

  const handleCaptureRefReady = useCallback(
    (fn: () => { canvas: HTMLCanvasElement; label: string } | null) => {
      captureFnRef.current = fn;
    },
    []
  );

  const handleUploadOnnxFile = useCallback(async (file: File) => {
    setOnnxStatus(`Loading ${file.name}...`);
    setYoloError(null);
    try {
      const buffer = await file.arrayBuffer();
      const handle = await loadCustomOnnxModel(buffer, file.name);
      onnxSessionRef.current = handle;
      setDetectorConfig((prev) => ({
        ...prev,
        mode: "custom-onnx",
        customOnnxFileName: file.name,
      }));
      setOnnxStatus(`Ready: ${file.name} (input=${handle.inputName}, output=${handle.outputName})`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to parse ONNX model.";
      setOnnxStatus(`Error: ${msg}`);
      setYoloError(msg);
    }
  }, []);

  const executeVlmWithPayload = useCallback(
    async (
      payload: {
        detections: Detection[];
        canvas: HTMLCanvasElement;
        label: string;
        signature: string;
        yoloMs: number;
      },
      providerOverride?: VlmConfig["provider"]
    ) => {
      if (vlmInFlightRef.current) {
        pendingVlmRef.current = payload;
        return;
      }

      const activeProvider = providerOverride ?? vlmConfig.provider;
      const cooldownMs = activeProvider === "gemini" ? 3000 : 1000;

      vlmInFlightRef.current = true;
      setIsVlmRunning(true);
      setVlmError(null);
      lastVlmTimeRef.current = performance.now();
      let hitQuotaOrAuthError = false;

      try {
        let analysis: VlmAnalysis;
        let promptText: string;
        let modelUsed: string;
        let latencyMs: number;

        if (activeProvider === "browser-smolvlm") {
          const localRes = await runLocalSmolVlmAnalysis(
            payload.canvas,
            payload.detections,
            vlmConfig.customInstruction,
            (msg) => setModelLoadProgress(msg || null)
          );
          setModelLoadProgress(null);
          analysis = localRes.analysis;
          promptText = localRes.promptText;
          modelUsed = localRes.modelUsed;
          latencyMs = localRes.latencyMs;
        } else {
          const imageBase64 = canvasToBase64(payload.canvas, 1024);
          const res = await fetch("/api/vlm/analyze", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              imageBase64,
              mimeType: "image/jpeg",
              detections: payload.detections,
              customInstruction: vlmConfig.customInstruction,
              vlmConfig: {
                provider: activeProvider,
                geminiModel: vlmConfig.geminiModel,
                endpointUrl: vlmConfig.customEndpointUrl,
                modelName: vlmConfig.customModelName,
                bearerToken: vlmConfig.customBearerToken,
              },
            }),
          });

          const data = (await res.json()) as {
            analysis?: VlmAnalysis;
            promptText?: string;
            modelUsed?: string;
            latencyMs?: number;
            error?: string;
          };

          if (!res.ok || !data.analysis) {
            if (res.status === 429 || res.status === 403) {
              hitQuotaOrAuthError = true;
            }
            throw new Error(data.error || `VLM server error (HTTP ${res.status})`);
          }

          analysis = data.analysis;
          promptText =
            data.promptText ||
            buildDetectionGuidedPrompt(payload.detections, vlmConfig.customInstruction);
          modelUsed = data.modelUsed || activeVlmName;
          latencyMs = data.latencyMs ?? 0;
        }

        lastVlmSignatureRef.current = payload.signature;
        setVlmAnalysis(analysis);
        setVlmLatencyMs(latencyMs);

        setRunLogs((prev) => [
          {
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
            timestamp: new Date().toLocaleTimeString(),
            sourceLabel: payload.label,
            detectorName: activeDetectorName,
            vlmName: modelUsed,
            detectionCount: payload.detections.length,
            yoloLatencyMs: payload.yoloMs,
            vlmLatencyMs: latencyMs,
            engagementScore: analysis.engagementScore,
            promptText,
            analysis,
          },
          ...prev.slice(0, 49),
        ]);
      } catch (err) {
        setModelLoadProgress(null);
        setVlmError(err instanceof Error ? err.message : "VLM analysis failed.");
        if (hitQuotaOrAuthError) {
          pendingVlmRef.current = null;
          if (pendingTimerRef.current !== null) {
            window.clearTimeout(pendingTimerRef.current);
            pendingTimerRef.current = null;
          }
        }
      } finally {
        vlmInFlightRef.current = false;
        setIsVlmRunning(false);

        const queued = pendingVlmRef.current;
        if (!hitQuotaOrAuthError && queued && queued.signature !== lastVlmSignatureRef.current) {
          pendingVlmRef.current = null;
          const elapsed = performance.now() - lastVlmTimeRef.current;
          const waitMs = Math.max(0, cooldownMs - elapsed);
          if (pendingTimerRef.current !== null) {
            window.clearTimeout(pendingTimerRef.current);
          }
          pendingTimerRef.current = window.setTimeout(() => {
            pendingTimerRef.current = null;
            void executeVlmWithPayload(queued);
          }, waitMs);
        } else {
          pendingVlmRef.current = null;
        }
      }
    },
    [activeDetectorName, activeVlmName, vlmConfig]
  );

  const handleRunVlm = useCallback(
    async (providerOverride?: VlmConfig["provider"]) => {
      const capture = captureFnRef.current?.();
      if (!capture) {
        setVlmError("No active image or video frame ready to analyze.");
        return;
      }
      const currentDetections = detectionsRef.current;
      const signature = buildDetectionSignature(currentDetections, capture.label);
      await executeVlmWithPayload(
        {
          detections: currentDetections,
          canvas: cloneCanvas(capture.canvas),
          label: capture.label,
          signature,
          yoloMs: yoloLatencyMs ?? 0,
        },
        providerOverride
      );
    },
    [executeVlmWithPayload, yoloLatencyMs]
  );

  const handleDetectFrame = useCallback(
    async (canvas: HTMLCanvasElement, sourceLabel: string) => {
      if (detectInFlightRef.current) return;
      detectInFlightRef.current = true;
      setIsDetecting(true);
      setYoloError(null);

      try {
        let nextDetections: Detection[] = [];
        let latency = 0;

        if (detectorConfig.mode === "transformers-yolo") {
          const result = await runTransformersInference(
            detectorConfig.transformersModelId,
            canvas,
            {
              confThreshold: detectorConfig.confThreshold,
              mapCocoToClassroom: detectorConfig.mapCocoToClassroom,
              onProgress: (info) => {
                if (info.status === "progress" && typeof info.progress === "number") {
                  setModelLoadProgress(
                    `Loading ${detectorConfig.transformersModelId} (${info.file ?? "weights"}): ${Math.round(
                      info.progress
                    )}%`
                  );
                } else if (info.status === "ready") {
                  setModelLoadProgress(null);
                }
              },
            }
          );
          setModelLoadProgress(null);
          nextDetections = result.detections;
          latency = result.inferenceMs;
        } else if (detectorConfig.mode === "custom-onnx") {
          if (!onnxSessionRef.current) {
            throw new Error(
              "No .onnx model loaded yet. Upload your YOLO11 .onnx file in Model Adapter."
            );
          }
          const classNames = detectorConfig.customOnnxClassNames
            .split(",")
            .map((s) => s.trim())
            .filter(Boolean);
          const result = await runOnnxYoloInference(onnxSessionRef.current, canvas, {
            inputSize: detectorConfig.customOnnxInputSize,
            confThreshold: detectorConfig.confThreshold,
            iouThreshold: detectorConfig.iouThreshold,
            classNames,
          });
          nextDetections = result.detections;
          latency = result.inferenceMs;
        } else {
          // Backend API proxy (/api/yolo/infer)
          const imageBase64 = canvasToBase64(canvas, 960);
          const res = await fetch("/api/yolo/infer", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              imageBase64,
              mimeType: "image/jpeg",
              confThreshold: detectorConfig.confThreshold,
              iouThreshold: detectorConfig.iouThreshold,
              targetMode: detectorConfig.backendYoloMode,
              customEndpointUrl: detectorConfig.customBackendYoloUrl,
              targetClasses: detectorConfig.customOnnxClassNames
                .split(",")
                .map((s) => s.trim())
                .filter(Boolean),
            }),
          });
          const data = (await res.json()) as {
            detections?: Detection[];
            inferenceMs?: number;
            error?: string;
          };
          if (!res.ok) {
            throw new Error(data.error || `Backend detector HTTP ${res.status}`);
          }
          nextDetections = data.detections || [];
          latency = data.inferenceMs ?? 0;
        }

        const now = performance.now();
        if (lastFrameTimeRef.current !== null && isContinuous) {
          const dt = now - lastFrameTimeRef.current;
          if (dt > 0) {
            setStreamFps(Math.min(60, 1000 / dt));
          }
        } else if (!isContinuous) {
          setStreamFps(latency > 0 ? Math.min(60, 1000 / latency) : null);
        }
        lastFrameTimeRef.current = now;

        setDetections(nextDetections);
        setYoloLatencyMs(latency);

        if (!isContinuous) {
          const promptText = buildDetectionGuidedPrompt(
            nextDetections,
            vlmConfig.customInstruction
          );
          setRunLogs((prev) => [
            {
              id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
              timestamp: new Date().toLocaleTimeString(),
              sourceLabel,
              detectorName: activeDetectorName,
              vlmName: "—",
              detectionCount: nextDetections.length,
              yoloLatencyMs: latency,
              vlmLatencyMs: null,
              engagementScore: null,
              promptText,
              analysis: null,
            },
            ...prev.slice(0, 49),
          ]);
        }

        // Reactive real-time VLM sync whenever YOLO detections change
        if (vlmConfig.autoSyncMode === "on-change") {
          const nextSig = buildDetectionSignature(nextDetections, sourceLabel);
          if (nextSig !== lastVlmSignatureRef.current) {
            const cooldownMs = vlmConfig.provider === "gemini" ? 3000 : 1000;
            const elapsedSinceVlm = now - lastVlmTimeRef.current;
            const payload = {
              detections: nextDetections,
              canvas: cloneCanvas(canvas),
              label: sourceLabel,
              signature: nextSig,
              yoloMs: latency,
            };

            if (!isContinuous || (!vlmInFlightRef.current && elapsedSinceVlm >= cooldownMs)) {
              if (pendingTimerRef.current !== null) {
                window.clearTimeout(pendingTimerRef.current);
                pendingTimerRef.current = null;
              }
              void executeVlmWithPayload(payload);
            } else {
              pendingVlmRef.current = payload;
              if (!vlmInFlightRef.current && pendingTimerRef.current === null) {
                const waitMs = Math.max(50, cooldownMs - elapsedSinceVlm);
                pendingTimerRef.current = window.setTimeout(() => {
                  pendingTimerRef.current = null;
                  const latest = pendingVlmRef.current;
                  pendingVlmRef.current = null;
                  if (latest && latest.signature !== lastVlmSignatureRef.current) {
                    void executeVlmWithPayload(latest);
                  }
                }, waitMs);
              }
            }
          }
        }
      } catch (err) {
        setModelLoadProgress(null);
        setYoloError(err instanceof Error ? err.message : "YOLO detection failed.");
        if (isContinuous) {
          setIsContinuous(false);
        }
      } finally {
        detectInFlightRef.current = false;
        setIsDetecting(false);
      }
    },
    [
      detectorConfig,
      isContinuous,
      activeDetectorName,
      vlmConfig.customInstruction,
      vlmConfig.autoSyncMode,
      vlmConfig.provider,
      executeVlmWithPayload,
    ]
  );

  // Periodic VLM analysis during continuous webcam/video loop when fixed interval is chosen
  useEffect(() => {
    if (!isContinuous) return;
    if (vlmConfig.autoSyncMode !== "interval-5" && vlmConfig.autoSyncMode !== "interval-10") {
      return;
    }
    const intervalSec = vlmConfig.autoSyncMode === "interval-5" ? 5 : 10;
    const intervalId = window.setInterval(() => {
      void handleRunVlm();
    }, intervalSec * 1000);
    return () => window.clearInterval(intervalId);
  }, [isContinuous, vlmConfig.autoSyncMode, handleRunVlm]);

  const handleChangeSourceMode = (mode: InputSourceMode) => {
    setIsContinuous(false);
    setDetections([]);
    setVlmAnalysis(null);
    lastVlmSignatureRef.current = null;
    pendingVlmRef.current = null;
    if (pendingTimerRef.current !== null) {
      window.clearTimeout(pendingTimerRef.current);
      pendingTimerRef.current = null;
    }
    setYoloError(null);
    setVlmError(null);
    setSourceMode(mode);
  };

  const handleSelectSample = (sampleId: string) => {
    setIsContinuous(false);
    setVlmAnalysis(null);
    lastVlmSignatureRef.current = null;
    pendingVlmRef.current = null;
    if (pendingTimerRef.current !== null) {
      window.clearTimeout(pendingTimerRef.current);
      pendingTimerRef.current = null;
    }
    setYoloError(null);
    setVlmError(null);
    setSelectedSampleId(sampleId);
  };

  const handleSwitchToLocalVlm = useCallback(() => {
    setVlmConfig((prev) => ({ ...prev, provider: "browser-smolvlm" }));
    setVlmError(null);
    void handleRunVlm("browser-smolvlm");
  }, [handleRunVlm]);

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900">
      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onRunVlm={() => void handleRunVlm()}
        isVlmRunning={isVlmRunning}
        canRunVlm={true}
      />

      {/* Contextual Workspace Sub-header */}
      <div className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-6 py-2.5 text-xs text-slate-500">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-medium text-slate-800">
              {activeTab === "inference"
                ? "Inference Lab"
                : activeTab === "pipeline"
                ? "Prompt & Pipeline Logs"
                : activeTab === "adapter"
                ? "Model Adapter"
                : "Paper & Integration"}
            </span>
            <span aria-hidden="true">·</span>
            <span>Detector: {activeDetectorName}</span>
            <span aria-hidden="true">·</span>
            <span>VLM: {activeVlmName}</span>
          </div>

          <div className="flex items-center gap-3 font-mono tabular-nums text-[11px]">
            <span>Conf &ge; {detectorConfig.confThreshold.toFixed(2)}</span>
            <span aria-hidden="true">·</span>
            <span>
              {detectorConfig.mode === "custom-onnx"
                ? "Custom Fine-Tuned Mode"
                : "Pretrained Evaluation Mode"}
            </span>
          </div>
        </div>
      </div>

      {/* Main Content Container */}
      <main className="mx-auto max-w-[1440px] px-6 py-6">
        {activeTab === "inference" && (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
            <div className="lg:col-span-7">
              <InferenceCanvas
                sourceMode={sourceMode}
                onChangeSourceMode={handleChangeSourceMode}
                selectedSampleId={selectedSampleId}
                onSelectSample={handleSelectSample}
                detections={detections}
                isContinuous={isContinuous}
                onToggleContinuous={() => setIsContinuous((c) => !c)}
                onDetectFrame={handleDetectFrame}
                isDetecting={isDetecting}
                showZoneGrid={showZoneGrid}
                onToggleZoneGrid={() => setShowZoneGrid((z) => !z)}
                showObjectIds={showObjectIds}
                onToggleObjectIds={() => setShowObjectIds((o) => !o)}
                confThreshold={detectorConfig.confThreshold}
                onChangeConfThreshold={(val) =>
                  setDetectorConfig((prev) => ({ ...prev, confThreshold: val }))
                }
                modelLoadProgress={modelLoadProgress}
                onCaptureRefReady={handleCaptureRefReady}
              />
            </div>

            <div className="lg:col-span-5">
              <AnalysisPanel
                detections={detections}
                yoloLatencyMs={yoloLatencyMs}
                streamFps={streamFps}
                vlmLatencyMs={vlmLatencyMs}
                vlmAnalysis={vlmAnalysis}
                vlmError={vlmError}
                yoloError={yoloError}
                isVlmRunning={isVlmRunning}
                onRunVlm={() => void handleRunVlm()}
                activeDetectorName={activeDetectorName}
                activeVlmName={activeVlmName}
                autoSyncMode={vlmConfig.autoSyncMode}
                onChangeAutoSyncMode={(mode) =>
                  setVlmConfig((prev) => ({ ...prev, autoSyncMode: mode }))
                }
                onSwitchToLocalVlm={handleSwitchToLocalVlm}
              />
            </div>
          </div>
        )}

        {activeTab === "pipeline" && (
          <PromptInspectorView
            detections={detections}
            customInstruction={vlmConfig.customInstruction}
            onChangeCustomInstruction={(val) =>
              setVlmConfig((prev) => ({ ...prev, customInstruction: val }))
            }
            vlmAnalysis={vlmAnalysis}
            runLogs={runLogs}
            onClearLogs={() => setRunLogs([])}
          />
        )}

        {activeTab === "adapter" && (
          <ModelAdapterView
            detectorConfig={detectorConfig}
            onUpdateDetectorConfig={(next) =>
              setDetectorConfig((prev) => ({ ...prev, ...next }))
            }
            vlmConfig={vlmConfig}
            onUpdateVlmConfig={(next) =>
              setVlmConfig((prev) => ({ ...prev, ...next }))
            }
            onUploadOnnxFile={handleUploadOnnxFile}
            onnxStatus={onnxStatus}
          />
        )}

        {activeTab === "reference" && <PaperReferenceView />}
      </main>
    </div>
  );
}
