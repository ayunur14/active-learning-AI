import { Check, Copy } from "lucide-react";
import { useState } from "react";

const PYTHON_SERVER_CODE = `"""
yolo_server.py — Drop-in FastAPI endpoint for your fine-tuned
Transformer-Enhanced YOLO11 (SCB2: hand-raising, reading, writing).
Run with: uvicorn yolo_server:app --host 0.0.0.0 --port 8000
"""
import base64
import io
import time
from fastapi import FastAPI
from pydantic import BaseModel
from PIL import Image
from ultralytics import YOLO

app = FastAPI()
model = YOLO("runs/detect/train/weights/best.pt")  # Your fine-tuned weights

class InferRequest(BaseModel):
    image_base64: str
    conf_threshold: float = 0.35
    iou_threshold: float = 0.45

@app.get("/health")
def health():
    return {"status": "ok", "classes": model.names}

@app.post("/predict")
def predict(req: InferRequest):
    t0 = time.perf_counter()
    img_bytes = base64.b64decode(req.image_base64)
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    w_img, h_img = image.size

    results = model.predict(
        image, conf=req.conf_threshold, iou=req.iou_threshold, imgsz=640, verbose=False
    )[0]

    detections = []
    for idx, box in enumerate(results.boxes):
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        detections.append({
            "id": idx + 1,
            "label": model.names[cls_id],
            "confidence": round(conf, 4),
            "bbox": [
                round(x1 / w_img, 4),
                round(y1 / h_img, 4),
                round((x2 - x1) / w_img, 4),
                round((y2 - y1) / h_img, 4),
            ],
        })

    return {
        "detections": detections,
        "inference_ms": round((time.perf_counter() - t0) * 1000, 1),
        "model_name": "Transformer-Enhanced YOLO11 (best.pt)",
    }`;

const ONNX_EXPORT_SNIPPET = `from ultralytics import YOLO

# Export your fine-tuned YOLO11 model to ONNX for direct browser inference
model = YOLO("runs/detect/train/weights/best.pt")
model.export(format="onnx", imgsz=640, simplify=True)
# Then upload the generated best.onnx in Model Adapter -> Custom .ONNX`;

export function PaperReferenceView() {
  const [copiedPython, setCopiedPython] = useState(false);
  const [copiedOnnx, setCopiedOnnx] = useState(false);

  const copyText = async (text: string, setter: (v: boolean) => void) => {
    await navigator.clipboard.writeText(text);
    setter(true);
    setTimeout(() => setter(false), 1800);
  };

  return (
    <div className="space-y-6">
      {/* Paper Overview + Benchmark Table */}
      <div className="grid grid-cols-1 lg:grid-cols-5 gap-6">
        <div className="lg:col-span-2 rounded-xl border border-slate-200 bg-white p-6 space-y-4">
          <div>
            <p className="text-xs font-medium text-blue-600">
              Reference Architecture · IEEE Access 2026
            </p>
            <h2 className="mt-1 text-lg font-semibold text-slate-900">
              Transformer-Enhanced YOLO11 + VLM
            </h2>
            <p className="mt-1 text-xs leading-relaxed text-slate-600">
              Zhu et al. (2026) embed three lightweight TransBlocks at 80x80, 40x40, and 20x20 backbone stages of YOLO11 to capture global classroom context before multi-scale feature fusion, then pass detection outputs + raw frames to a zero-shot VLM.
            </p>
          </div>

          <div className="divide-y divide-slate-100 border-t border-slate-100 text-xs">
            <div className="flex justify-between py-2.5">
              <span className="text-slate-500">Benchmark Dataset</span>
              <span className="font-medium text-slate-900">SCB2 (4,266 images)</span>
            </div>
            <div className="flex justify-between py-2.5">
              <span className="text-slate-500">Target Classes</span>
              <span className="font-mono text-slate-900">
                hand-raising, reading, writing
              </span>
            </div>
            <div className="flex justify-between py-2.5">
              <span className="text-slate-500">Input Resolution</span>
              <span className="font-mono tabular-nums text-slate-900">640 x 640</span>
            </div>
            <div className="flex justify-between py-2.5">
              <span className="text-slate-500">Parameters / Compute</span>
              <span className="font-mono tabular-nums text-slate-900">
                24.4M · 82.7 GFLOPs
              </span>
            </div>
            <div className="flex justify-between py-2.5">
              <span className="text-slate-500">Paper Inference Speed</span>
              <span className="font-mono tabular-nums text-slate-900">3.7 ms / image</span>
            </div>
          </div>
        </div>

        {/* SCB2 Table 1 Comparison */}
        <div className="lg:col-span-3 rounded-xl border border-slate-200 bg-white overflow-hidden">
          <div className="border-b border-slate-100 px-6 py-4">
            <h3 className="text-sm font-semibold text-slate-900">
              SCB2 Target Benchmark Metrics (Paper Table 1)
            </h3>
            <p className="mt-0.5 text-xs text-slate-500">
              Validation targets for your upcoming YOLO11 fine-tuning stage (848 validation images, 3,992 instances).
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-slate-50 text-[11px] font-medium text-slate-500 border-b border-slate-100">
                <tr>
                  <th className="px-6 py-2.5">Behavior Class</th>
                  <th className="px-3 py-2.5 text-right">Instances</th>
                  <th className="px-3 py-2.5 text-right">YOLO11 mAP@50</th>
                  <th className="px-3 py-2.5 text-right">Enhanced P / R</th>
                  <th className="px-6 py-2.5 text-right">Enhanced mAP@50–95</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                <tr className="h-10">
                  <td className="px-6 py-2 font-semibold text-slate-900">All Classes</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700">3,992</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700">0.769</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700">0.718 / 0.748</td>
                  <td className="px-6 py-2 text-right font-mono font-semibold tabular-nums text-blue-700">0.619</td>
                </tr>
                <tr className="h-10">
                  <td className="px-6 py-2 font-medium text-slate-800">hand-raising</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700">2,080</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700">0.860</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700">0.819 / 0.826</td>
                  <td className="px-6 py-2 text-right font-mono tabular-nums text-slate-900">0.672</td>
                </tr>
                <tr className="h-10">
                  <td className="px-6 py-2 font-medium text-slate-800">reading</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700">1,327</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700">0.704</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700">0.655 / 0.705</td>
                  <td className="px-6 py-2 text-right font-mono tabular-nums text-slate-900">0.562</td>
                </tr>
                <tr className="h-10">
                  <td className="px-6 py-2 font-medium text-slate-800">writing</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700">585</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700">0.744</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums text-slate-700">0.674 / 0.716</td>
                  <td className="px-6 py-2 text-right font-mono tabular-nums text-slate-900">0.621</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Drop-In Integration Snippets */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-200 bg-white overflow-hidden">
          <div className="flex items-center justify-between border-b border-slate-100 px-5 py-3.5">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Option A: Export Fine-Tuned Weights to .ONNX
              </h3>
              <p className="mt-0.5 text-xs text-slate-500">
                Zero-backend deployment: load best.onnx directly inside Model Adapter.
              </p>
            </div>
            <button
              type="button"
              onClick={() => copyText(ONNX_EXPORT_SNIPPET, setCopiedOnnx)}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0"
            >
              {copiedOnnx ? (
                <Check className="h-3.5 w-3.5 text-emerald-600" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
              <span>{copiedOnnx ? "Copied" : "Copy"}</span>
            </button>
          </div>
          <pre className="overflow-x-auto bg-slate-950 p-5 font-mono text-xs leading-relaxed text-slate-100">
            {ONNX_EXPORT_SNIPPET}
          </pre>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white overflow-hidden">
          <div className="flex items-center justify-between border-b border-slate-100 px-5 py-3.5">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Option B: Python FastAPI Adapter (best.pt)
              </h3>
              <p className="mt-0.5 text-xs text-slate-500">
                Attach via Model Adapter &rarr; Backend API &rarr; Custom Python Service.
              </p>
            </div>
            <button
              type="button"
              onClick={() => copyText(PYTHON_SERVER_CODE, setCopiedPython)}
              className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 px-3 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap shrink-0"
            >
              {copiedPython ? (
                <Check className="h-3.5 w-3.5 text-emerald-600" />
              ) : (
                <Copy className="h-3.5 w-3.5" />
              )}
              <span>{copiedPython ? "Copied" : "Copy"}</span>
            </button>
          </div>
          <pre className="max-h-72 overflow-auto bg-slate-950 p-5 font-mono text-xs leading-relaxed text-slate-100">
            {PYTHON_SERVER_CODE}
          </pre>
        </div>
      </div>
    </div>
  );
}
