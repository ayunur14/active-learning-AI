import * as ort from "onnxruntime-web";
import type { Detection } from "../types/inference";
import { classifyZone } from "./promptBuilder";

// Point ONNX Runtime Web WASM assets to jsDelivr matching installed version fallback
ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

export interface OnnxSessionHandle {
  session: ort.InferenceSession;
  inputName: string;
  outputName: string;
  modelName: string;
}

const COCO_80_CLASSES = [
  "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
  "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
  "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
  "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
  "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
  "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
  "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
  "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
  "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
  "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
];

let offscreenCanvas: HTMLCanvasElement | null = null;
function getOffscreenCanvas(size: number): HTMLCanvasElement {
  if (!offscreenCanvas) {
    offscreenCanvas = document.createElement("canvas");
  }
  offscreenCanvas.width = size;
  offscreenCanvas.height = size;
  return offscreenCanvas;
}

export async function loadCustomOnnxModel(
  buffer: ArrayBuffer,
  fileName: string
): Promise<OnnxSessionHandle> {
  const session = await ort.InferenceSession.create(buffer, {
    executionProviders: ["webgpu", "wasm"],
    graphOptimizationLevel: "all",
  });
  const inputName = session.inputNames[0];
  const outputName = session.outputNames[0];
  return {
    session,
    inputName,
    outputName,
    modelName: fileName,
  };
}

function computeIoU(
  a: { x: number; y: number; w: number; h: number },
  b: { x: number; y: number; w: number; h: number }
): number {
  const ax2 = a.x + a.w;
  const ay2 = a.y + a.h;
  const bx2 = b.x + b.w;
  const by2 = b.y + b.h;
  const ix1 = Math.max(a.x, b.x);
  const iy1 = Math.max(a.y, b.y);
  const ix2 = Math.min(ax2, bx2);
  const iy2 = Math.min(ay2, by2);
  const iw = Math.max(0, ix2 - ix1);
  const ih = Math.max(0, iy2 - iy1);
  const inter = iw * ih;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}

function applyNms(
  candidates: Array<{
    x: number;
    y: number;
    w: number;
    h: number;
    confidence: number;
    classId: number;
  }>,
  iouThreshold: number
) {
  const sorted = [...candidates].sort((a, b) => b.confidence - a.confidence);
  const kept: typeof sorted = [];
  while (sorted.length > 0) {
    const current = sorted.shift()!;
    kept.push(current);
    for (let i = sorted.length - 1; i >= 0; i--) {
      if (
        sorted[i].classId === current.classId &&
        computeIoU(current, sorted[i]) > iouThreshold
      ) {
        sorted.splice(i, 1);
      }
    }
  }
  return kept;
}

export async function runOnnxYoloInference(
  handle: OnnxSessionHandle,
  sourceCanvas: HTMLCanvasElement,
  options: {
    inputSize: number;
    confThreshold: number;
    iouThreshold: number;
    classNames: string[];
  }
): Promise<{ detections: Detection[]; inferenceMs: number }> {
  const started = performance.now();
  const { inputSize, confThreshold, iouThreshold, classNames } = options;

  const srcW = sourceCanvas.width;
  const srcH = sourceCanvas.height;
  const scale = Math.min(inputSize / srcW, inputSize / srcH);
  const newW = Math.round(srcW * scale);
  const newH = Math.round(srcH * scale);
  const padX = (inputSize - newW) / 2;
  const padY = (inputSize - newH) / 2;

  const canvas = getOffscreenCanvas(inputSize);
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("Unable to acquire 2D context for ONNX preprocessing.");

  ctx.fillStyle = "rgb(114, 114, 114)";
  ctx.fillRect(0, 0, inputSize, inputSize);
  ctx.drawImage(sourceCanvas, padX, padY, newW, newH);

  const imageData = ctx.getImageData(0, 0, inputSize, inputSize).data;
  const area = inputSize * inputSize;
  const floatData = new Float32Array(3 * area);

  for (let i = 0; i < area; i++) {
    const p = i * 4;
    floatData[i] = imageData[p] / 255.0;
    floatData[area + i] = imageData[p + 1] / 255.0;
    floatData[area * 2 + i] = imageData[p + 2] / 255.0;
  }

  const inputTensor = new ort.Tensor("float32", floatData, [1, 3, inputSize, inputSize]);
  const outputs = await handle.session.run({ [handle.inputName]: inputTensor });
  const outputTensor = outputs[handle.outputName];
  const data = outputTensor.data as Float32Array;
  const dims = outputTensor.dims;

  const resolvedLabels = classNames.length > 0 ? classNames : COCO_80_CLASSES;
  const candidates: Array<{
    x: number;
    y: number;
    w: number;
    h: number;
    confidence: number;
    classId: number;
  }> = [];

  // Format A: YOLOv10 end-to-end [1, N, 6] -> [x1, y1, x2, y2, score, class_id]
  if (dims.length === 3 && dims[2] === 6) {
    const numRows = dims[1];
    for (let i = 0; i < numRows; i++) {
      const offset = i * 6;
      const score = data[offset + 4];
      if (score < confThreshold) continue;
      const x1 = (data[offset] - padX) / (scale * srcW);
      const y1 = (data[offset + 1] - padY) / (scale * srcH);
      const x2 = (data[offset + 2] - padX) / (scale * srcW);
      const y2 = (data[offset + 3] - padY) / (scale * srcH);
      const classId = Math.round(data[offset + 5]);
      candidates.push({
        x: Math.max(0, x1),
        y: Math.max(0, y1),
        w: Math.max(0.01, Math.min(1, x2 - x1)),
        h: Math.max(0.01, Math.min(1, y2 - y1)),
        confidence: score,
        classId,
      });
    }
  } else if (dims.length === 3) {
    // Format B: Ultralytics YOLO11 / YOLOv8 [1, 4 + nc, 8400] (channels-first)
    // or transposed [1, 8400, 4 + nc]
    const channelsFirst = dims[1] < dims[2];
    const numBoxes = channelsFirst ? dims[2] : dims[1];
    const numChannels = channelsFirst ? dims[1] : dims[2];
    const numClasses = numChannels - 4;

    for (let i = 0; i < numBoxes; i++) {
      let bestScore = 0;
      let bestClass = 0;
      for (let c = 0; c < numClasses; c++) {
        const score = channelsFirst
          ? data[(4 + c) * numBoxes + i]
          : data[i * numChannels + 4 + c];
        if (score > bestScore) {
          bestScore = score;
          bestClass = c;
        }
      }
      if (bestScore < confThreshold) continue;

      const cx = channelsFirst ? data[0 * numBoxes + i] : data[i * numChannels + 0];
      const cy = channelsFirst ? data[1 * numBoxes + i] : data[i * numChannels + 1];
      const bw = channelsFirst ? data[2 * numBoxes + i] : data[i * numChannels + 2];
      const bh = channelsFirst ? data[3 * numBoxes + i] : data[i * numChannels + 3];

      // Handle normalized [0..1] vs pixel [0..inputSize] coordinates
      const factor = cx <= 1.5 && cy <= 1.5 && bw <= 1.5 && bh <= 1.5 ? inputSize : 1;
      const x1 = ((cx * factor - (bw * factor) / 2) - padX) / (scale * srcW);
      const y1 = ((cy * factor - (bh * factor) / 2) - padY) / (scale * srcH);
      const wNorm = (bw * factor) / (scale * srcW);
      const hNorm = (bh * factor) / (scale * srcH);

      candidates.push({
        x: Math.max(0, Math.min(1, x1)),
        y: Math.max(0, Math.min(1, y1)),
        w: Math.max(0.01, Math.min(1, wNorm)),
        h: Math.max(0.01, Math.min(1, hNorm)),
        confidence: bestScore,
        classId: bestClass,
      });
    }
  }

  const finalBoxes =
    dims.length === 3 && dims[2] === 6 ? candidates : applyNms(candidates, iouThreshold);

  const detections: Detection[] = finalBoxes.map((b, idx) => {
    const label = resolvedLabels[b.classId] ?? `class_${b.classId}`;
    return {
      id: idx + 1,
      label,
      confidence: b.confidence,
      bbox: { x: b.x, y: b.y, w: b.w, h: b.h },
      zone: classifyZone(b.x, b.w),
    };
  });

  return {
    detections,
    inferenceMs: Math.round(performance.now() - started),
  };
}
