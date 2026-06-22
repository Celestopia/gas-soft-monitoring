import { mkdtemp, readFile, rm } from "node:fs/promises";
import os from "node:os";
import path from "node:path";

import { afterEach, describe, expect, it } from "vitest";

import { ensureWorkspaceReady, readBoilers, readConfig, readUserSettings } from "../electron/services/runtime";

const tempRoots: string[] = [];

afterEach(async () => {
  await Promise.all(tempRoots.splice(0).map((target) => rm(target, { recursive: true, force: true })));
});

describe("runtime workspace helpers", () => {
  it("creates default runtime files when the workspace is empty", async () => {
    const tempRoot = await mkdtemp(path.join(os.tmpdir(), "gas-vis-"));
    tempRoots.push(tempRoot);

    const paths = await ensureWorkspaceReady(tempRoot);

    const [config, boilers, userSettings, progressText] = await Promise.all([
      readConfig(tempRoot),
      readBoilers(tempRoot),
      readUserSettings(tempRoot),
      readFile(paths.progressPath, "utf-8"),
    ]);

    expect(config.data.root_dir).toBe("../outputs");
    expect(config.realtime.playback_interval_ms).toBe(1000);
    expect("voice" in config).toBe(false);
    expect(boilers.boilers[0].boiler_id).toBe("boiler_01");
    expect(userSettings.selection.split).toBe("test");
    expect(progressText).toContain("Gas Visualization Progress");
  });
});
