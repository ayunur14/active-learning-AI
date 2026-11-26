import {
  env,
  pipeline,
  RawImage,
  type ObjectDetectionPipeline,
} from "@huggingface/transformers";
import type { Detection } from "../types/inference";
import { classifyZone, mapCocoLabelToClassroom } from "./promptBuilder";

interface TransformersBoxResult {
  label: string;
  score: number;
  box: { xmin: number; ymin: number; xmax: number; ymax: number };
}

// Configure Transformers.js to fetch pretrained weights from Hugging Face Hub in browser
env.allowLocalModels = false;
env.useBrowserCache = true;

export interface PretrainedModelPreset {
  id: string;
  label: string;
  architecture: string;
  description: string;
}

export const PRETRAINED_DETECTOR_PRESETS: PretrainedModelPreset[] = [
  {
    id: "Xenova/yolos-tiny",
    label: "YOLOS Tiny (Pretrained)",
    architecture: "Vision Transformer + YOLO",
    description: "Fast lightweight Transformer-YOLO object detector (~26MB) ideal for real-time browser inference.",
  },
  {
    id: "onnx-community/yolov10n",
    label: "YOLOv10n (Pretrained)",
    architecture: "NMS-Free YOLO",
    description: "Ultralight pretrained YOLOv10 Nano COCO detector (~11MB) with direct end-to-end predictions.",
  },
  {
    id: "Xenova/detr-resnet-50",
    label: "DETR ResNet-50 (Pretrained)",
    architecture: "CNN + Transformer Encoder-Decoder",
    description: "Higher-accuracy Transformer object detector for dense still classroom scenes.",
  },
];

let cachedModelId: string | null = null;
let cachedPipeline: ObjectDetectionPipeline | null = null;
let loadingPromise: Promise<ObjectDetectionPipeline> | null = null;

export async function getTransformersDetector(
  modelId: string,
  onProgress?: (status: { status: string; progress?: number; file?: string }) => void
): Promise<ObjectDetectionPipeline> {
  if (cachedPipeline && cachedModelId === modelId) {
    return cachedPipeline;
  }
  if (loadingPromise && cachedModelId === modelId) {
    return loadingPromise;
  }

  cachedModelId = modelId;
  loadingPromise = (async () => {
    const progress_callback = (info: {
      status: string;
      progress?: number;
      file?: string;
    }) => {
      onProgress?.(info);
    };

    try {
      const detector = await pipeline("object-detection", modelId, {
        device: "webgpu",
        progress_callback,
      });
      cachedPipeline = detector;
      return detector;
    } catch {
      // Fallback gracefully to WASM if WebGPU is unavailable in the user's browser
      const detector = await pipeline("object-detection", modelId, {
        device: "wasm",
        progress_callback,
      });
      cachedPipeline = detector;
      return detector;
    }
  })();

  try {
    return await loadingPromise;
  } finally {
    loadingPromise = null;
  }
}

export async function runTransformersInference(
  modelId: string,
  sourceCanvas: HTMLCanvasElement,
  options: {
    confThreshold: number;
    mapCocoToClassroom: boolean;
    onProgress?: (status: { status: string; progress?: number; file?: string }) => void;
  }
): Promise<{ detections: Detection[]; inferenceMs: number }> {
  const detector = await getTransformersDetector(modelId, options.onProgress);
  const started = performance.now();

  const rawImage = RawImage.fromCanvas(sourceCanvas);
  const outputs = (await detector(rawImage, {
    threshold: options.confThreshold,
    percentage: true,
  })) as unknown as TransformersBoxResult[];

  const detections: Detection[] = (outputs || []).map((item, idx) => {
    const x = Math.max(0, Math.min(1, item.box.xmin));
    const y = Math.max(0, Math.min(1, item.box.ymin));
    const xmax = Math.max(0, Math.min(1, item.box.xmax));
    const ymax = Math.max(0, Math.min(1, item.box.ymax));
    const w = Math.max(0.01, xmax - x);
    const h = Math.max(0.01, ymax - y);
    const label = options.mapCocoToClassroom
      ? mapCocoLabelToClassroom(item.label)
      : item.label;

    return {
      id: idx + 1,
      label,
      rawLabel: item.label,
      confidence: item.score,
      bbox: { x, y, w, h },
      zone: classifyZone(x, w),
    };
  });

  return {
    detections,
    inferenceMs: Math.round(performance.now() - started),
  };
}
