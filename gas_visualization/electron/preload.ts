import { contextBridge, ipcRenderer } from "electron";

contextBridge.exposeInMainWorld("gasViz", {
  initializeApp: () => ipcRenderer.invoke("gasViz:initializeApp"),
  getConfig: () => ipcRenderer.invoke("gasViz:getConfig"),
  saveConfig: (nextConfig: unknown) => ipcRenderer.invoke("gasViz:saveConfig", nextConfig),
  getBoilers: () => ipcRenderer.invoke("gasViz:getBoilers"),
  saveBoilers: (nextBoilers: unknown) => ipcRenderer.invoke("gasViz:saveBoilers", nextBoilers),
  getUserSettings: () => ipcRenderer.invoke("gasViz:getUserSettings"),
  saveUserSettings: (nextSettings: unknown) => ipcRenderer.invoke("gasViz:saveUserSettings", nextSettings),
  scanRuns: () => ipcRenderer.invoke("gasViz:scanRuns"),
  loadRunBundle: (request: unknown) => ipcRenderer.invoke("gasViz:loadRunBundle", request),
  agentQuery: (request: unknown) => ipcRenderer.invoke("gasViz:agentQuery", request),
  exportChartImage: (payload: unknown) => ipcRenderer.invoke("gasViz:exportChartImage", payload),
  writeRendererLog: (payload: unknown) => ipcRenderer.invoke("gasViz:writeRendererLog", payload),
});
