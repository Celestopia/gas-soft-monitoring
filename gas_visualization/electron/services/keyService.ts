import { readFile } from "node:fs/promises";
import path from "node:path";

/**
 * Parse the simple local key file used during desktop development.
 * The current project stores keys as `NAME: "value"` pairs rather than
 * environment variables, so this helper extracts one named secret.
 */
function parseKeyValueFile(content) {
  const result = {};
  const lines = String(content).split(/\r?\n/);
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) {
      continue;
    }
    const separatorIndex = trimmed.indexOf(":");
    if (separatorIndex <= 0) {
      continue;
    }
    const key = trimmed.slice(0, separatorIndex).trim();
    let value = trimmed.slice(separatorIndex + 1).trim();
    if (
      (value.startsWith("\"") && value.endsWith("\"")) ||
      (value.startsWith("'") && value.endsWith("'"))
    ) {
      value = value.slice(1, -1);
    }
    result[key] = value;
  }
  return result;
}

/**
 * Read one API key from the repository-level `keys.cfg` file.
 * The Electron workspace lives inside `gas_visualization/`, so the repo root
 * is one level above the workspace directory.
 */
export async function readProjectKey(workspaceDir, keyName) {
  const repoRoot = path.resolve(workspaceDir, "..");
  const keyPath = path.join(repoRoot, "keys.cfg");
  const content = await readFile(keyPath, "utf-8");
  const parsed = parseKeyValueFile(content);
  const value = parsed[keyName];
  if (!value) {
    throw new Error(`Missing key '${keyName}' in ${keyPath}.`);
  }
  return value;
}

