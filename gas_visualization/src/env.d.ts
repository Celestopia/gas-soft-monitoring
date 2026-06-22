import type { GasVizApi } from "../shared/ipcTypes";

declare global {
  interface Window {
    gasViz: GasVizApi;
  }
}
