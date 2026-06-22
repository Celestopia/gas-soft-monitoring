export type SplitName = "train" | "test";

export interface LoadRunBundleRequest {
  boilerId: string;
  runPath: string;
  fold: number | string;
  split: SplitName;
}

export interface AgentQueryRequest extends LoadRunBundleRequest {
  currentVariable: string;
  visibleRange: { start: number | null; end: number | null };
  question: string;
  messages: Array<{ role: "user" | "assistant"; content: string }>;
  scopePreference: "split_all" | "visible_range";
}

export interface RendererLogPayload {
  level: "info" | "warn" | "error";
  message: string;
  context?: unknown;
}

export interface ExportChartImagePayload {
  dataUrl: string;
  defaultFileName: string;
}

export interface GasVizApi {
  initializeApp: () => Promise<unknown>;
  getConfig: () => Promise<unknown>;
  saveConfig: (nextConfig: unknown) => Promise<unknown>;
  getBoilers: () => Promise<unknown>;
  saveBoilers: (nextBoilers: unknown) => Promise<unknown>;
  getUserSettings: () => Promise<unknown>;
  saveUserSettings: (nextSettings: unknown) => Promise<unknown>;
  scanRuns: () => Promise<unknown>;
  loadRunBundle: (request: LoadRunBundleRequest) => Promise<unknown>;
  agentQuery: (request: AgentQueryRequest) => Promise<unknown>;
  exportChartImage: (payload: ExportChartImagePayload) => Promise<unknown>;
  writeRendererLog: (payload: RendererLogPayload) => Promise<unknown>;
}
