import { Check, Copy, Download, Trash2 } from "lucide-react";
import { useState } from "react";
import type { Detection, InferenceRunLog, VlmAnalysis } from "../types/inference";
import { buildDetectionGuidedPrompt } from "../utils/promptBuilder";

interface PromptInspectorViewProps {
  detections: Detection[];
  customInstruction: string;
  onChangeCustomInstruction: (val: string) => void;
  vlmAnalysis: VlmAnalysis | null;
  runLogs: InferenceRunLog[];
  onClearLogs: () => void;
}

export function PromptInspectorView({
  detections,
  customInstruction,
  onChangeCustomInstruction,
  vlmAnalysis,
  runLogs,
  onClearLogs,
}: PromptInspectorViewProps) {
  const [copiedPrompt, setCopiedPrompt] = useState(false);

  const livePrompt = buildDetectionGuidedPrompt(detections, customInstruction);

  const handleCopyPrompt = async () => {
    await navigator.clipboard.writeText(livePrompt);
    setCopiedPrompt(true);
    setTimeout(() => setCopiedPrompt(false), 1800);
  };

  const handleExportLogs = () => {
    const blob = new Blob([JSON.stringify(runLogs, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `classsense_inference_logs_${new Date().toISOString().slice(0, 19)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Live Detection-Guided Prompt (Text Modality T) */}
        <div className="flex flex-col rounded-xl border border-slate-200 bg-white">
          <div className="flex items-center justify-between border-b border-slate-100 px-5 py-3.5">
            <div>
              <h2 className="text-sm font-semibold text-slate-900">
                Text Modality (T) — Detection-Guided Prompt
              </h2>
              <p className="mt-0.5 text-xs text-slate-500">
                Exact structured grounding string paired with raw frame (I) for VLM cross-modal reasoning.
              </p>
            </div>
            <button
              type="button"
              onClick={handleCopyPrompt}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0"
            >
              {copiedPrompt ? (
                <Check className="h-3.5 w-3.5 text-emerald-600" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
              <span>{copiedPrompt ? "Copied" : "Copy Prompt"}</span>
            </button>
          </div>

          <div className="p-5 space-y-4">
            <pre className="max-h-72 overflow-auto rounded-lg border border-slate-200 bg-slate-950 p-4 font-mono text-xs leading-relaxed text-slate-100">
              {livePrompt}
            </pre>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1.5">
                Custom VLM Instruction Prompt
              </label>
              <textarea
                rows={3}
                value={customInstruction}
                onChange={(e) => onChangeCustomInstruction(e.target.value)}
                className="w-full rounded-lg border border-slate-200 bg-white p-3 text-xs text-slate-800 focus:border-blue-600 focus:outline-none"
                placeholder="Customize the instruction appended after DETECTIONS..."
              />
            </div>
          </div>
        </div>

        {/* Structured VLM JSON Output */}
        <div className="flex flex-col rounded-xl border border-slate-200 bg-white">
          <div className="border-b border-slate-100 px-5 py-3.5">
            <h2 className="text-sm font-semibold text-slate-900">
              Structured VLM JSON Output
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Latest semantic response returned by POST /api/vlm/analyze.
            </p>
          </div>
          <div className="p-5 flex-1">
            <pre className="h-full min-h-[300px] max-h-[390px] overflow-auto rounded-lg border border-slate-200 bg-slate-50 p-4 font-mono text-xs leading-relaxed text-slate-800">
              {vlmAnalysis
                ? JSON.stringify(vlmAnalysis, null, 2)
                : "// Run VLM analysis on a frame to inspect the structured output payload."}
            </pre>
          </div>
        </div>
      </div>

      {/* Benchmark & Run History Table */}
      <div className="rounded-xl border border-slate-200 bg-white">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-100 px-5 py-3.5">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">
              Inference Benchmark Log
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Compare latency and engagement scores across pretrained and fine-tuned model runs.
            </p>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleExportLogs}
              disabled={runLogs.length === 0}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40 whitespace-nowrap shrink-0"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Export JSON</span>
            </button>
            <button
              type="button"
              onClick={onClearLogs}
              disabled={runLogs.length === 0}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 disabled:opacity-40 whitespace-nowrap shrink-0"
            >
              <Trash2 className="h-3.5 w-3.5" />
              <span>Clear</span>
            </button>
          </div>
        </div>

        {runLogs.length === 0 ? (
          <div className="px-5 py-10 text-center text-xs text-slate-500">
            No inference sessions recorded yet. Run detection or VLM analysis in the Inference Lab.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-[11px] font-medium text-slate-500 border-b border-slate-100">
                <tr>
                  <th className="px-5 py-2.5">Timestamp</th>
                  <th className="px-3 py-2.5">Source</th>
                  <th className="px-3 py-2.5">Detector</th>
                  <th className="px-3 py-2.5 text-right">Detections</th>
                  <th className="px-3 py-2.5 text-right">YOLO ms</th>
                  <th className="px-3 py-2.5 text-right">VLM ms</th>
                  <th className="px-5 py-2.5 text-right">Score</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {runLogs.map((log) => (
                  <tr key={log.id} className="h-10 hover:bg-slate-50/70">
                    <td className="px-5 py-2 font-mono tabular-nums text-slate-500 whitespace-nowrap">
                      {log.timestamp}
                    </td>
                    <td className="px-3 py-2 font-medium text-slate-800 max-w-[180px] truncate">
                      {log.sourceLabel}
                    </td>
                    <td className="px-3 py-2 text-slate-600 max-w-[200px] truncate">
                      {log.detectorName}
                    </td>
                    <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-900">
                      {log.detectionCount}
                    </td>
                    <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700">
                      {log.yoloLatencyMs} ms
                    </td>
                    <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700">
                      {log.vlmLatencyMs !== null ? `${log.vlmLatencyMs} ms` : "—"}
                    </td>
                    <td className="px-5 py-2 text-right font-mono font-semibold tabular-nums text-slate-900">
                      {log.engagementScore !== null
                        ? log.engagementScore.toFixed(2)
                        : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
