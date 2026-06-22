import { access, mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";

import YAML from "yaml";

import {
  DEFAULT_APP_CONFIG,
  DEFAULT_BOILERS_CONFIG,
  DEFAULT_USER_SETTINGS,
  validateAppConfig,
  validateBoilersConfig,
  validateUserSettings,
} from "../../shared/contracts.js";

/** Check whether a runtime file already exists on disk. */
function exists(targetPath) {
  return access(targetPath).then(() => true).catch(() => false);
}

/**
 * Centralize all runtime file paths that belong to the visualization workspace.
 * This prevents path drift between the main process, services, and tests.
 */
export function getWorkspacePaths(workspaceDir) {
  return {
    workspaceDir,
    configPath: path.join(workspaceDir, "config.yml"),
    boilersPath: path.join(workspaceDir, "boilers.yml"),
    userSettingsPath: path.join(workspaceDir, "user-settings.json"),
    progressPath: path.join(workspaceDir, "PROGRESS.md"),
    projectPath: path.join(workspaceDir, "PROJECT.md"),
    logsDir: path.join(workspaceDir, "logs"),
  };
}

/** Create a file with default content only if the file is currently missing. */
async function ensureFile(filePath, content) {
  if (!(await exists(filePath))) {
    await writeFile(filePath, content, "utf-8");
  }
}

/**
 * Ensure the visualization workspace can boot from a clean checkout.
 * The function creates settings files, engineering notes, and the logs folder.
 */
export async function ensureWorkspaceReady(workspaceDir) {
  const paths = getWorkspacePaths(workspaceDir);
  await mkdir(paths.logsDir, { recursive: true });

  await ensureFile(paths.configPath, YAML.stringify(DEFAULT_APP_CONFIG));
  await ensureFile(paths.boilersPath, YAML.stringify(DEFAULT_BOILERS_CONFIG));
  await ensureFile(paths.userSettingsPath, JSON.stringify(DEFAULT_USER_SETTINGS, null, 2));
  await ensureFile(paths.progressPath, "# Gas Visualization Progress\n");
  await ensureFile(paths.projectPath, "# Gas Visualization Project\n");

  return paths;
}

/** Resolve relative paths from the workspace root used by the Electron app. */
export function resolveWorkspacePath(workspaceDir, targetPath) {
  return path.isAbsolute(targetPath) ? targetPath : path.resolve(workspaceDir, targetPath);
}

/** Read and validate the persisted visualization config. */
export async function readConfig(workspaceDir) {
  const { configPath } = getWorkspacePaths(workspaceDir);
  const content = await readFile(configPath, "utf-8");
  return validateAppConfig(YAML.parse(content) || {});
}

/** Persist the visualization config after applying schema defaults. */
export async function saveConfig(workspaceDir, nextConfig) {
  const { configPath } = getWorkspacePaths(workspaceDir);
  const validated = validateAppConfig(nextConfig);
  await writeFile(configPath, YAML.stringify(validated), "utf-8");
  return validated;
}

/** Read and validate the boiler registry. */
export async function readBoilers(workspaceDir) {
  const { boilersPath } = getWorkspacePaths(workspaceDir);
  const content = await readFile(boilersPath, "utf-8");
  return validateBoilersConfig(YAML.parse(content) || {});
}

/** Persist the boiler registry after validation. */
export async function saveBoilers(workspaceDir, nextBoilers) {
  const { boilersPath } = getWorkspacePaths(workspaceDir);
  const validated = validateBoilersConfig(nextBoilers);
  await writeFile(boilersPath, YAML.stringify(validated), "utf-8");
  return validated;
}

/** Read and validate renderer user preferences. */
export async function readUserSettings(workspaceDir) {
  const { userSettingsPath } = getWorkspacePaths(workspaceDir);
  const content = await readFile(userSettingsPath, "utf-8");
  return validateUserSettings(JSON.parse(content));
}

/** Persist renderer user preferences after validation. */
export async function saveUserSettings(workspaceDir, nextSettings) {
  const { userSettingsPath } = getWorkspacePaths(workspaceDir);
  const validated = validateUserSettings(nextSettings);
  await writeFile(userSettingsPath, JSON.stringify(validated, null, 2), "utf-8");
  return validated;
}
