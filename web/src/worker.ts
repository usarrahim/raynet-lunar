// Runs the ONNX models off the main thread, so the page never freezes.
import * as ort from "onnxruntime-web/wasm";

export interface Job { id: number; model: string; height: Float32Array; tx: [number, number, number] }
export interface Answer { id: number; pl?: Float32Array; los?: Float32Array; ms?: number; error?: string }
export interface Progress { model: string; done: number; total: number }

let base = "";
const sessions = new Map<string, Promise<ort.InferenceSession>>();

/** Download a model and report how far it is. */
async function download(model: string): Promise<Uint8Array> {
  const answer = await fetch(`${base}models/${model}.onnx`);
  if (!answer.ok || !answer.body) throw new Error(`${model}: ${answer.status}`);
  const packed = answer.headers.get("content-encoding"); // then the length is not the real size
  const total = packed ? 0 : Number(answer.headers.get("content-length"));
  const parts: Uint8Array[] = [];
  let done = 0;
  const reader = answer.body.getReader();
  for (;;) {
    const { value, done: end } = await reader.read();
    if (end) break;
    parts.push(value);
    done += value.length;
    postMessage({ model, done, total } satisfies Progress);
  }
  const all = new Uint8Array(done);
  let at = 0;
  for (const part of parts) { all.set(part, at); at += part.length; }
  return all;
}

function open(model: string): Promise<ort.InferenceSession> {
  let session = sessions.get(model);
  if (!session) {
    session = download(model).then((bytes) =>
      ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], logSeverityLevel: 3 }));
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

onmessage = (event: MessageEvent<Job | { base: string } | { warm: string }>) => {
  const data = event.data;
  if ("base" in data) {
    base = data.base;
    ort.env.logLevel = "error";
    ort.env.wasm.wasmPaths = `${base}ort/`;
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency) : 1;
    return;
  }
  if ("warm" in data) { void open(data.warm).catch(() => undefined); return; }
  queue = queue.then(() => run(data));
};
