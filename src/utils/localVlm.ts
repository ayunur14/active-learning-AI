import {
  AutoModelForImageTextToText,
  AutoProcessor,
  env,
  RawImage,
} from "@huggingface/transformers";
import type { Detection, SpatialPattern, VlmAnalysis } from "../types/inference";
import { buildDetectionGuidedPrompt } from "./promptBuilder";

env.allowLocalModels = false;
env.useBrowserCache = true;

const SMOLVLM_MODEL_ID = "HuggingFaceTB/SmolVLM-256M-Instruct";

let cachedProcessor: Awaited<ReturnType<typeof AutoProcessor.from_pretrained>> | null =
  null;
let cachedModel: Awaited<
  ReturnType<typeof AutoModelForImageTextToText.from_pretrained>
> | null = null;
let loadPromise: Promise<{
  processor: Awaited<ReturnType<typeof AutoProcessor.from_pretrained>>;
  model: Awaited<ReturnType<typeof AutoModelForImageTextToText.from_pretrained>>;
}> | null = null;

async function getLocalSmolVlm(
  onProgress?: (statusText: string) => void
) {
  if (cachedProcessor && cachedModel) {
    return { processor: cachedProcessor, model: cachedModel };
  }
  if (loadPromise) {
    return loadPromise;
  }

  loadPromise = (async () => {
    const progress_callback = (info: {
      status: string;
      progress?: number;
      file?: string;
    }) => {
      if (info.status === "progress" && typeof info.progress === "number") {
        onProgress?.(
          `Loading local SmolVLM-256M (${info.file ?? "weights"}): ${Math.round(
            info.progress
          )}%`
        );
      }
    };

    onProgress?.("Loading local SmolVLM-256M processor...");
    const processor = await AutoProcessor.from_pretrained(SMOLVLM_MODEL_ID, {
      progress_callback,
    });

    let model;
    try {
      model = await AutoModelForImageTextToText.from_pretrained(SMOLVLM_MODEL_ID, {
        dtype: "q4",
        device: "webgpu",
        progress_callback,
      });
    } catch {
      model = await AutoModelForImageTextToText.from_pretrained(SMOLVLM_MODEL_ID, {
        dtype: "q4",
        device: "wasm",
        progress_callback,
      });
    }

    cachedProcessor = processor;
    cachedModel = model;
    onProgress?.("");
    return { processor, model };
  })();

  try {
    return await loadPromise;
  } finally {
    loadPromise = null;
  }
}

function summarizeZonesFromDetections(detections: Detection[]): SpatialPattern[] {
  const zones: Array<"Left Lateral" | "Central" | "Right Lateral"> = [
    "Left Lateral",
    "Central",
    "Right Lateral",
  ];
  const patterns: SpatialPattern[] = [];
  for (const zone of zones) {
    const items = detections.filter((d) => d.zone === zone);
    if (items.length === 0) continue;
    const counts = items.reduce<Record<string, number>>((acc, item) => {
      acc[item.label] = (acc[item.label] || 0) + 1;
      return acc;
    }, {});
    const desc = Object.entries(counts)
      .map(([k, v]) => `${v} ${k}`)
      .join(", ");
    patterns.push({
      zone,
      observation: `YOLO detected ${desc} in ${zone.toLowerCase()}.`,
      activityLevel: items.length >= 3 ? "High" : "Moderate",
    });
  }
  return patterns;
}

function computeScoreFromDetections(detections: Detection[]): number {
  if (detections.length === 0) return 0;
  let activeWeight = 0;
  for (const d of detections) {
    const lbl = d.label.toLowerCase();
    if (lbl.includes("hand") || lbl.includes("raising")) {
      activeWeight += 1.0;
    } else if (lbl.includes("read") || lbl.includes("writ") || lbl.includes("book")) {
      activeWeight += 0.8;
    } else if (lbl.includes("phone") || lbl.includes("distract")) {
      activeWeight += 0.15;
    } else {
      activeWeight += 0.65;
    }
  }
  const avg = activeWeight / detections.length;
  const densityFactor = Math.min(1, detections.length / 5);
  return Math.round(Math.min(1, avg * (0.65 + 0.35 * densityFactor)) * 100) / 100;
}

export async function runLocalSmolVlmAnalysis(
  sourceCanvas: HTMLCanvasElement,
  detections: Detection[],
  customInstruction?: string,
  onProgress?: (statusText: string) => void
): Promise<{
  analysis: VlmAnalysis;
  promptText: string;
  modelUsed: string;
  latencyMs: number;
}> {
  const started = performance.now();
  const promptText = buildDetectionGuidedPrompt(detections, customInstruction);

  if (detections.length === 0) {
    return {
      analysis: {
        engagementScore: 0,
        engagementLevel: "Low",
        narrativeSummary:
          "YOLO detected 0 objects above the confidence threshold in this frame, so there are no detected behaviors to explain.",
        behaviorDistributionSummary: "0 detections returned by YOLO.",
        spatialPatterns: [],
        actionableInsights: [
          "No detections were read by YOLO. Lower the confidence threshold or verify the camera/image frame.",
        ],
      },
      promptText,
      modelUsed: "SmolVLM-256M-Instruct (Local Browser)",
      latencyMs: Math.round(performance.now() - started),
    };
  }

  const { processor, model } = await getLocalSmolVlm(onProgress);
  const rawImage = RawImage.fromCanvas(sourceCanvas);
  const resizedImage = await rawImage.resize(512, 512);

  const countMap = detections.reduce<Record<string, number>>((acc, d) => {
    acc[d.label] = (acc[d.label] || 0) + 1;
    return acc;
  }, {});
  const countSummary = Object.entries(countMap)
    .map(([k, v]) => `${v} ${k}`)
    .join(", ");

  const strictPrompt = `Only explain what YOLO detected below. Do not mention anything not in DETECTIONS.\n${promptText}\nWrite 2 concise sentences explaining ONLY these ${detections.length} YOLO detections (${countSummary}) and their classroom zones.`;

  const messages = [
    {
      role: "user",
      content: [{ type: "image" }, { type: "text", text: strictPrompt }],
    },
  ];

  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const textInput = (processor as any).apply_chat_template(messages, {
    add_generation_prompt: true,
  });
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const inputs = await (processor as any)(textInput, [resizedImage]);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const outputs = await (model as any).generate({
    ...inputs,
    max_new_tokens: 140,
    do_sample: false,
  });

  const promptLen = inputs.input_ids.dims[1];
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const decoded = (processor as any).batch_decode(outputs.slice(null, [promptLen, null]), {
    skip_special_tokens: true,
  }) as string[];

  const narrative =
    decoded?.[0]?.trim() ||
    `YOLO detected ${detections.length} items (${countSummary}) across the monitored frame.`;

  const score = computeScoreFromDetections(detections);
  const level = score >= 0.7 ? "High" : score >= 0.45 ? "Moderate" : "Low";
  const spatialPatterns = summarizeZonesFromDetections(detections);

  return {
    analysis: {
      engagementScore: score,
      engagementLevel: level,
      narrativeSummary: narrative,
      behaviorDistributionSummary: `YOLO read ${detections.length} detections: ${countSummary}.`,
      spatialPatterns,
      actionableInsights: [
        `Grounded on ${detections.length} YOLO bounding boxes (${countSummary}).`,
        spatialPatterns.length < 3
          ? "Activity from YOLO detections is concentrated in specific zones; check inactive zones."
          : "YOLO detections are distributed across all three horizontal zones.",
      ],
    },
    promptText,
    modelUsed: "SmolVLM-256M-Instruct (Local Browser VLM)",
    latencyMs: Math.round(performance.now() - started),
  };
}
