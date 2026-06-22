import { dialog, ipcMain } from "electron";
import { writeFile } from "node:fs/promises";

let servicesPromise: Promise<any> | null = null;

function parseDataUrl(dataUrl: string) {
  const match = /^data:(.+);base64,(.+)$/.exec(dataUrl);
  if (!match) {
    throw new Error("Invalid chart image payload.");
  }
  return Buffer.from(match[2], "base64");
}

async function getServices() {
  if (!servicesPromise) {
    servicesPromise = Promise.all([
      import("./services/agentService.js"),
      import("./services/dataService.js"),
      import("./services/runtime.js"),
    ]).then(([agentModule, dataModule, runtimeModule]) => ({
      ...agentModule,
      ...dataModule,
      ...runtimeModule,
    }));
  }
  return servicesPromise;
}

export function registerIpcHandlers({ workspaceDir, mainLogger, rendererLogger }) {
  ipcMain.handle("gasViz:initializeApp", async () => {
    const services = await getServices();
    await services.ensureWorkspaceReady(workspaceDir);
    const [config, boilers, userSettings, runs] = await Promise.all([
      services.readConfig(workspaceDir),
      services.readBoilers(workspaceDir),
      services.readUserSettings(workspaceDir),
      services.scanRuns(workspaceDir, mainLogger),
    ]);
    return { config, boilers, userSettings, runs };
  });

  ipcMain.handle("gasViz:getConfig", async () => {
    const services = await getServices();
    return services.readConfig(workspaceDir);
  });

  ipcMain.handle("gasViz:saveConfig", async (_event, nextConfig) => {
    const services = await getServices();
    return services.saveConfig(workspaceDir, nextConfig);
  });

  ipcMain.handle("gasViz:getBoilers", async () => {
    const services = await getServices();
    return services.readBoilers(workspaceDir);
  });

  ipcMain.handle("gasViz:saveBoilers", async (_event, nextBoilers) => {
    const services = await getServices();
    return services.saveBoilers(workspaceDir, nextBoilers);
  });

  ipcMain.handle("gasViz:getUserSettings", async () => {
    const services = await getServices();
    return services.readUserSettings(workspaceDir);
  });

  ipcMain.handle("gasViz:saveUserSettings", async (_event, nextSettings) => {
    const services = await getServices();
    return services.saveUserSettings(workspaceDir, nextSettings);
  });

  ipcMain.handle("gasViz:scanRuns", async () => {
    const services = await getServices();
    return services.scanRuns(workspaceDir, mainLogger);
  });

  ipcMain.handle("gasViz:loadRunBundle", async (_event, request) => {
    const services = await getServices();
    return services.loadRunBundle(workspaceDir, request, mainLogger);
  });

  ipcMain.handle("gasViz:agentQuery", async (_event, request) => {
    const services = await getServices();
    return services.runAnalysisAgent(workspaceDir, request, mainLogger);
  });

  ipcMain.handle("gasViz:writeRendererLog", (_event, payload) => {
    const level = payload?.level === "error" ? "error" : payload?.level === "warn" ? "warn" : "info";
    return rendererLogger[level](String(payload?.message || ""), payload?.context);
  });

  ipcMain.handle("gasViz:exportChartImage", async (_event, payload) => {
    const result = await dialog.showSaveDialog({
      title: "导出图表",
      defaultPath: payload?.defaultFileName || "chart.png",
      filters: [{ name: "PNG 图片", extensions: ["png"] }],
    });
    if (result.canceled || !result.filePath) {
      return { canceled: true };
    }

    const buffer = parseDataUrl(String(payload?.dataUrl || ""));
    await writeFile(result.filePath, buffer);
    return { canceled: false, filePath: result.filePath };
  });
}
