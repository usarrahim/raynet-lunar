// Runs the ONNX models off the main thread, so the page never freezes.
import * as ort from "onnxruntime-web/wasm";

export interface Job { id: number; model: string; height: Float32Array; tx: [number, number, number] }
export interface Answer { id: number; pl?: Float32Array; los?: Float32Array; ms?: number; error?: string }

let base = "";
const sessions = new Map<string, Promise<ort.InferenceSession>>();

function open(model: string): Promise<ort.InferenceSession> {
  let session = sessions.get(model);
  if (!session) {
    session = ort.InferenceSession.create(`${base}models/${model}.onnx`, {
      executionProviders: ["wasm"], logSeverityLevel: 3,
    });
    session.catch(() => sessions.delete(model)); // a failed download can be tried again
    sessions.set(model, session);
  }
  return session;
}

let queue: Promise<void> = Promise.resolve();

async function run(job: Job): Promise<void> {
  try {
    const session = await open(job.model);
    const start = performance.now();
    const out = await session.run({
      height: new ort.Tensor("float32", job.height, [1, 1, 256, 256]),
      tx: new ort.Tensor("float32", Float32Array.from(job.tx), [1, 3]),
    });
    const ms = performance.now() - start;
    const answer: Answer = {
      id: job.id, ms,
      pl: Float32Array.from(out.pathloss_db.data as Float32Array),
      los: Float32Array.from(out.los.data as Float32Array),
    };
    postMessage(answer);
  } catch (error) {
    postMessage({ id: job.id, error: String(error) } satisfies Answer);
  }
}

onmessage = (event: MessageEvent<Job | { base: string }>) => {
  const data = event.data;
  if ("base" in data) {
    base = data.base;
    ort.env.logLevel = "error";
    ort.env.wasm.wasmPaths = `${base}ort/`;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency) : 1;
    return;
  }
  queue = queue.then(() => run(data));
};
