// Promise API of the worker.
import type { Answer, Job } from "./worker";

export interface Result { pl: Float32Array; los: Float32Array; ms: number }

const worker = new Worker(new URL("./worker.ts", import.meta.url), { type: "module" });
const waiting = new Map<number, { ok: (r: Result) => void; fail: (e: Error) => void }>();
let next = 0;

worker.postMessage({ base: new URL("./", document.baseURI).href });
worker.onmessage = (event: MessageEvent<Answer>) => {
  const { id, pl, los, ms, error } = event.data;
  const item = waiting.get(id);
  waiting.delete(id);
  if (pl && los && ms !== undefined) item?.ok({ pl, los, ms });
  else item?.fail(new Error(error ?? "no answer"));
};

export function predict(model: string, height: Float32Array, tx: [number, number, number]): Promise<Result> {
  return new Promise((ok, fail) => {
    const id = next++;
    waiting.set(id, { ok, fail });
    worker.postMessage({ id, model, height, tx } satisfies Job);
  });
}
