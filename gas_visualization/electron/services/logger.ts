import { mkdir, appendFile } from "node:fs/promises";
import path from "node:path";

/** Format a single log line for file output and mirrored console output. */
function formatLine(level: string, scope: string, message: string, context?: unknown) {
  const timestamp = new Date().toISOString();
  const suffix = context ? ` | ${JSON.stringify(context)}` : "";
  return `${timestamp} | ${level.toUpperCase()} | ${scope} | ${message}${suffix}\n`;
}

/**
 * Create a lightweight async logger backed by flat files.
 * The platform only needs append-only logs, so a custom helper is simpler than
 * introducing a heavier logging dependency.
 */
export function createLogger(logsDir: string, scope: string) {
  async function write(level: "info" | "warn" | "error", message: string, context?: unknown) {
    await mkdir(logsDir, { recursive: true });
    const line = formatLine(level, scope, message, context);
    await appendFile(path.join(logsDir, `${scope}.log`), line, "utf-8");
    if (level === "error") {
      await appendFile(path.join(logsDir, "error.log"), line, "utf-8");
    }
    console[level === "error" ? "error" : "log"](line.trim());
  }

  return {
    info(message: string, context?: unknown) {
      return write("info", message, context);
    },
    warn(message: string, context?: unknown) {
      return write("warn", message, context);
    },
    error(message: string, context?: unknown) {
      return write("error", message, context);
    },
  };
}
