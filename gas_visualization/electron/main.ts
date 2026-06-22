import { app, BrowserWindow } from "electron";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { registerIpcHandlers } from "./ipc.js";
import { createLogger } from "./services/logger.js";
import { ensureWorkspaceReady, getWorkspacePaths } from "./services/runtime.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const workspaceDir = path.resolve(__dirname, "..", "..");
const devServerUrl = process.env.VITE_DEV_SERVER_URL;

let mainWindow: BrowserWindow | null = null;

async function createMainWindow() {
  const paths = getWorkspacePaths(workspaceDir);
  mainWindow = new BrowserWindow({
    width: 1600,
    height: 1000,
    minWidth: 1280,
    minHeight: 820,
    backgroundColor: "#f3f7f1",
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: false,
    },
  });

  if (devServerUrl) {
    await mainWindow.loadURL(devServerUrl);
    mainWindow.webContents.openDevTools({ mode: "detach" });
  } else {
    await mainWindow.loadFile(path.join(workspaceDir, "dist", "index.html"));
  }

  mainWindow.on("closed", () => {
    mainWindow = null;
  });

  await createLogger(paths.logsDir, "main").info("Main window created.");
}

app.whenReady().then(async () => {
  const paths = await ensureWorkspaceReady(workspaceDir);
  const mainLogger = createLogger(paths.logsDir, "main");
  const rendererLogger = createLogger(paths.logsDir, "renderer");
  registerIpcHandlers({ workspaceDir, mainLogger, rendererLogger });
  await mainLogger.info("Application initialized.", { workspaceDir });
  await createMainWindow();

  app.on("activate", async () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      await createMainWindow();
    }
  });
}).catch((error) => {
  console.error(error);
  app.quit();
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});
