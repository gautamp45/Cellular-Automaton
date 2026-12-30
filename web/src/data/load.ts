// The frontend discovers every dataset through index.json (docs/DATA_CONTRACT.md).
import { useEffect, useState } from "react";
import type { Index } from "../types/generated/index.ts";

const ROOT = "data/";
let indexPromise: Promise<Index> | null = null;
const cache = new Map<string, Promise<unknown>>();

async function get(path: string): Promise<Response> {
  const response = await fetch(ROOT + path);
  if (!response.ok) throw new Error(`Could not load ${path} (${response.status})`);
  return response;
}

const loadIndex = (): Promise<Index> => (indexPromise ??= get("index.json").then((r) => r.json() as Promise<Index>));

/** URL of a data file, with its hash as a cache buster. */
export async function assetUrl(path: string): Promise<string> {
  const ref = (await loadIndex()).datasets.find((d) => d.path === path);
  return `${ROOT}${path}${ref ? `?v=${ref.sha256.slice(0, 8)}` : ""}`;
}

/** Resolves to null when the dataset is not exported (its analysis has not been run). */
export function loadDataset<T>(id: string, as: "json" | "text" | "binary" = "json"): Promise<T | null> {
  let entry = cache.get(id);
  if (!entry) {
    entry = loadIndex().then(async (index) => {
      const ref = index.datasets.find((d) => d.id === id);
      if (!ref) return null;
      const response = await get(`${ref.path}?v=${ref.sha256.slice(0, 8)}`);
      return as === "json" ? response.json() : as === "text" ? response.text() : response.arrayBuffer();
    });
    entry.catch(() => cache.delete(id));
    cache.set(id, entry);
  }
  return entry as Promise<T | null>;
}

export type Loaded<T> = { state: "loading" } | { state: "error"; message: string } | { state: "ready"; data: T };

export function useLoad<T>(load: () => Promise<T>, key: string): Loaded<T> {
  const [result, setResult] = useState<{ key: string; value: Loaded<T> }>({ key, value: { state: "loading" } });
  useEffect(() => {
    let live = true;
    load().then(
      (data) => live && setResult({ key, value: { state: "ready", data } }),
      (e: Error) => live && setResult({ key, value: { state: "error", message: e.message } }),
    );
    return () => {
      live = false;
    };
    // `load` is identified by `key`.
  }, [key]);
  return result.key === key ? result.value : { state: "loading" };
}

/** Load several required datasets at once. */
export function useDatasets<T extends unknown[]>(...ids: string[]): Loaded<T> {
  return useLoad<T>(
    () =>
      Promise.all(
        ids.map(async (id) => {
          const data = await loadDataset(id);
          if (data === null) throw new Error(`Dataset '${id}' is missing from index.json`);
          return data;
        }),
      ) as Promise<T>,
    ids.join(","),
  );
}
