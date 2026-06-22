import { defineStore } from "pinia";

import { DEFAULT_USER_SETTINGS, validateUserSettings } from "@shared/contracts";
import { computeRealtimeMetrics, computeVisibleMetrics } from "@shared/metrics";
import {
  clampTimeRange,
  findNearestTimeIndex,
  resolveInitialVisibleRange,
  resolveRealtimeVisibleRange,
} from "@shared/timeSeries";

let persistHandle = null;
let realtimePlaybackHandle = null;

/** Convert reactive values into plain JSON-safe objects before persistence or IPC. */
function clonePlain(value: any) {
  if (value === null || value === undefined) {
    return value;
  }
  return JSON.parse(JSON.stringify(value));
}

/** Clamp user-entered integers into one safe inclusive range. */
function clampInteger(value: any, min: number, max: number, fallback: number) {
  const numeric = Math.round(Number(value));
  const normalized = Number.isFinite(numeric) ? numeric : fallback;
  return Math.min(max, Math.max(min, normalized));
}

/** Resolve the currently loaded dataset time bounds. */
function getTimeBounds(rows: any[]) {
  return {
    start: rows[0]?.timeMs ?? null,
    end: rows[rows.length - 1]?.timeMs ?? null,
  };
}

/** Build one snapshot payload for all variables at a concrete row index. */
function buildSnapshot(bundle: any, index: number, { includeActual = true } = {}) {
  if (!bundle || index < 0 || !bundle.rows[index]) {
    return null;
  }

  const row = bundle.rows[index];
  const variableValues = bundle.variables.ordered.map((descriptor) => {
    const series = bundle.variables.seriesByField[descriptor.fieldEn];
    const quantiles = Object.entries(series.quantiles || {}).map(([label, values]) => ({
      label,
      value: values[index],
    }));
    return {
      ...descriptor,
      actual: includeActual ? series.actual[index] : null,
      predicted: series.predicted[index],
      lower: series.lower[index],
      upper: series.upper[index],
      std: series.std[index],
      quantiles,
    };
  });

  return {
    timestamp: row.timestamp,
    timeMs: row.timeMs,
    values: variableValues,
  };
}

/** Slice one variable series so realtime mode only reveals samples up to the active index. */
function sliceSeriesUntilIndex(series: any, currentIndex: number) {
  if (!series || currentIndex < 0) {
    return null;
  }

  const end = currentIndex + 1;
  return {
    actual: [],
    predicted: series.predicted?.slice(0, end) || [],
    lower: series.lower?.slice(0, end) || [],
    upper: series.upper?.slice(0, end) || [],
    std: series.std?.slice(0, end) || [],
    quantiles: Object.fromEntries(
      Object.entries(series.quantiles || {}).map(([label, values]) => [label, (values as any[]).slice(0, end)]),
    ),
    quantileLabels: [...(series.quantileLabels || [])],
  };
}

/** Build a fresh default store state. */
function createDefaultState() {
  return {
    initialized: false,
    isLoading: false,
    config: null,
    boilers: null,
    userSettings: clonePlain(DEFAULT_USER_SETTINGS),
    runSummaries: [],
    selection: clonePlain(DEFAULT_USER_SETTINGS.selection),
    visibleRange: clonePlain(DEFAULT_USER_SETTINGS.visibleRange),
    chart: clonePlain(DEFAULT_USER_SETTINGS.chart),
    currentBundle: null,
    settingsOpen: false,
    selectedTimeMs: null,
    realtime: {
      active: false,
      isPlaying: false,
      currentIndex: -1,
      statsWindowSeconds: null,
      visibleRange: {
        start: null,
        end: null,
      },
      autoFollow: true,
    },
    agentMessages: [],
    agentIsLoading: false,
    agentErrorMessage: "",
    agentScopePreference: "split_all",
    agentContextKey: "",
    errorMessage: "",
  };
}

/** Write renderer-side diagnostics to the Electron logger. */
async function writeRendererLog(level: "info" | "warn" | "error", message: string, context: any) {
  if (window.gasViz?.writeRendererLog) {
    await window.gasViz.writeRendererLog({
      level,
      message,
      context: clonePlain(context),
    });
  }
}

/**
 * Main renderer store.
 * It coordinates persisted selection, loaded run data, current chart state,
 * and all derived metrics shown across the dashboard and detail page.
 */
export const useAppStore = defineStore("app", {
  state: createDefaultState,
  getters: {
    runsForCurrentBoiler(state) {
      return state.runSummaries.filter((item) => item.boilerId === state.selection.boilerId);
    },
    currentRunSummary() {
      return this.runSummaries.find(
        (item) => item.boilerId === this.selection.boilerId && item.runPath === this.selection.runPath,
      ) || null;
    },
    availableFoldOptions() {
      return this.currentRunSummary?.availableFolds || [];
    },
    availableSplitOptions() {
      return this.currentRunSummary?.availableSplits || [];
    },
    currentVariableDescriptor() {
      return this.currentBundle?.variables?.ordered?.find(
        (item) => item.fieldEn === this.selection.variable,
      ) || null;
    },
    currentVariableSeries() {
      return this.currentBundle?.variables?.seriesByField?.[this.selection.variable] || null;
    },
    timeRows() {
      return this.currentBundle?.rows || [];
    },
    timeMs() {
      return this.timeRows.map((item) => item.timeMs);
    },
    chartCapabilities() {
      const descriptor = this.currentVariableDescriptor;
      const hasStdInterval = Boolean(descriptor?.hasPredicted) && Boolean(descriptor?.hasStd);
      return {
        hasActual: Boolean(descriptor?.hasActual),
        hasPredicted: Boolean(descriptor?.hasPredicted),
        hasInterval: Boolean(descriptor?.hasInterval) || hasStdInterval,
        hasStd: Boolean(descriptor?.hasStd),
        hasQuantiles: Array.isArray(descriptor?.quantiles) && descriptor.quantiles.length > 0,
        hasThreshold: descriptor?.threshold !== null && descriptor?.threshold !== undefined,
      };
    },
    visibleMetrics() {
      if (!this.currentVariableSeries || this.timeRows.length === 0) {
        return null;
      }
      return computeVisibleMetrics(this.timeMs, this.currentVariableSeries, this.visibleRange);
    },
    selectedIndex() {
      if (this.timeRows.length === 0) {
        return -1;
      }
      const preferredTime = this.selectedTimeMs ?? this.timeRows[this.timeRows.length - 1].timeMs;
      return findNearestTimeIndex(this.timeRows, preferredTime);
    },
    selectedSnapshot() {
      return buildSnapshot(this.currentBundle, this.selectedIndex, { includeActual: true });
    },
    realtimeWindowBounds() {
      const min = Math.max(1, Math.round(Number(this.config?.realtime?.stats_window_seconds_min || 5)));
      const max = Math.max(min, Math.round(Number(this.config?.realtime?.stats_window_seconds_max || 600)));
      return { min, max };
    },
    realtimeCurrentRow() {
      if (this.realtime.currentIndex < 0) {
        return null;
      }
      return this.timeRows[this.realtime.currentIndex] || null;
    },
    realtimeCurrentTimeMs() {
      return this.realtimeCurrentRow?.timeMs ?? null;
    },
    realtimeSnapshot() {
      return buildSnapshot(this.currentBundle, this.realtime.currentIndex, { includeActual: false });
    },
    realtimeChartSeries() {
      return sliceSeriesUntilIndex(this.currentVariableSeries, this.realtime.currentIndex);
    },
    realtimeChartCapabilities() {
      const base = this.chartCapabilities;
      return {
        ...base,
        hasActual: false,
      };
    },
    realtimeVisibleRange() {
      return this.realtime.visibleRange;
    },
    realtimeMetrics() {
      if (!this.currentVariableSeries || this.realtimeCurrentTimeMs === null) {
        return null;
      }
      return computeRealtimeMetrics(
        this.timeMs,
        this.currentVariableSeries,
        this.realtimeCurrentTimeMs,
        this.realtime.statsWindowSeconds,
      );
    },
    agentConversationHistory() {
      return this.agentMessages
        .filter((item) => item.role === "user" || item.role === "assistant")
        .map((item) => ({
          role: item.role,
          content: item.content,
        }));
    },
  },
  actions: {
    /**
     * Persist user settings with a small debounce.
     * Selection changes can occur in quick succession, so immediate writes would
     * create unnecessary file churn.
     */
    scheduleSettingsPersist() {
      const nextSettings = validateUserSettings({
        selection: this.selection,
        visibleRange: this.visibleRange,
        chart: this.chart,
      });
      this.userSettings = nextSettings;
      if (persistHandle) {
        clearTimeout(persistHandle);
      }
      persistHandle = setTimeout(async () => {
        try {
          await window.gasViz.saveUserSettings(clonePlain(nextSettings));
        } catch (error) {
          await writeRendererLog("error", "Failed to persist user settings.", { error: String(error) });
        }
      }, 250);
    },
    /** Ensure boiler/run/fold/split always point to a valid available option. */
    normalizeSelection() {
      if (this.runSummaries.length === 0) {
        this.currentBundle = null;
        this.selection.runPath = "";
        return;
      }

      const boilerIds = new Set(this.runSummaries.map((item) => item.boilerId));
      if (!boilerIds.has(this.selection.boilerId)) {
        this.selection.boilerId = this.runSummaries[0].boilerId;
      }

      const runs = this.runSummaries.filter((item) => item.boilerId === this.selection.boilerId);
      if (!runs.some((item) => item.runPath === this.selection.runPath)) {
        this.selection.runPath = runs[0]?.runPath || "";
      }

      const summary = runs.find((item) => item.runPath === this.selection.runPath) || null;
      if (!summary) {
        return;
      }

      if (!summary.availableFolds.includes(String(this.selection.fold))) {
        this.selection.fold = Number(summary.availableFolds[0] || 1);
      }

      if (!summary.availableSplits.includes(this.selection.split)) {
        this.selection.split = summary.availableSplits.includes(this.config?.data?.default_split)
          ? this.config.data.default_split
          : summary.availableSplits[0] || "test";
      }
    },
    /** Reset the realtime player using the currently loaded run and config defaults. */
    resetRealtimePlaybackState() {
      this.stopRealtimePlayback();

      if (this.timeRows.length === 0) {
        this.realtime.currentIndex = -1;
        this.realtime.statsWindowSeconds = null;
        this.realtime.visibleRange = { start: null, end: null };
        this.realtime.autoFollow = true;
        return;
      }

      this.realtime.currentIndex = 0;
      this.realtime.autoFollow = true;
      this.realtime.statsWindowSeconds = clampInteger(
        this.config?.realtime?.stats_window_seconds_default,
        this.realtimeWindowBounds.min,
        this.realtimeWindowBounds.max,
        this.realtimeWindowBounds.min,
      );
      this.syncRealtimeVisibleRange();
      this.selectedTimeMs = this.timeRows[0].timeMs;
    },
    /** Recompute the realtime page visible range based on follow mode and loaded rows. */
    syncRealtimeVisibleRange() {
      if (this.timeRows.length === 0 || this.realtime.currentIndex < 0) {
        this.realtime.visibleRange = { start: null, end: null };
        return;
      }

      if (this.realtime.autoFollow) {
        this.realtime.visibleRange = resolveRealtimeVisibleRange(
          this.timeRows,
          this.realtime.currentIndex,
          Number(this.config?.realtime?.chart_window_seconds_default || 300),
        );
        return;
      }

      this.realtime.visibleRange = clampTimeRange(this.realtime.visibleRange, getTimeBounds(this.timeRows));
    },
    /** Start advancing the realtime monitoring index once per configured interval. */
    startRealtimePlayback() {
      if (!this.realtime.active || this.timeRows.length === 0 || this.realtime.currentIndex < 0) {
        return;
      }

      this.stopRealtimePlayback();
      if (this.realtime.currentIndex >= this.timeRows.length - 1) {
        return;
      }

      this.realtime.isPlaying = true;
      const intervalMs = Math.max(1, Math.round(Number(this.config?.realtime?.playback_interval_ms || 1000)));
      realtimePlaybackHandle = setInterval(() => {
        this.advanceRealtimePlayback();
      }, intervalMs);
    },
    /** Stop the realtime timer but keep the current frame and visible range untouched. */
    stopRealtimePlayback() {
      if (realtimePlaybackHandle) {
        clearInterval(realtimePlaybackHandle);
        realtimePlaybackHandle = null;
      }
      this.realtime.isPlaying = false;
    },
    /** Advance the realtime monitor by one sample and stop automatically at the end. */
    advanceRealtimePlayback() {
      if (this.timeRows.length === 0 || this.realtime.currentIndex < 0) {
        this.stopRealtimePlayback();
        return;
      }

      if (this.realtime.currentIndex >= this.timeRows.length - 1) {
        this.stopRealtimePlayback();
        return;
      }

      this.realtime.currentIndex += 1;
      this.selectedTimeMs = this.timeRows[this.realtime.currentIndex].timeMs;
      if (this.realtime.autoFollow) {
        this.syncRealtimeVisibleRange();
      }

      if (this.realtime.currentIndex >= this.timeRows.length - 1) {
        this.stopRealtimePlayback();
      }
    },
    /** Enable realtime mode on route entry and start replaying the loaded run from the beginning. */
    activateRealtimeMode() {
      this.realtime.active = true;
      this.resetRealtimePlaybackState();
      this.startRealtimePlayback();
    },
    /** Leave realtime mode and dispose the timer so detail navigation stays deterministic. */
    deactivateRealtimeMode() {
      this.realtime.active = false;
      this.stopRealtimePlayback();
      this.selectedTimeMs = this.timeRows.at(-1)?.timeMs ?? null;
    },
    /** Change the trailing statistics window shown on the realtime page. */
    setRealtimeStatsWindowSeconds(value) {
      this.realtime.statsWindowSeconds = clampInteger(
        value,
        this.realtimeWindowBounds.min,
        this.realtimeWindowBounds.max,
        this.realtime.statsWindowSeconds ?? this.realtimeWindowBounds.min,
      );
    },
    /** Fix the realtime chart on a manually chosen history window and stop auto-follow. */
    setRealtimeVisibleRange(range) {
      this.realtime.autoFollow = false;
      this.realtime.visibleRange = clampTimeRange(range, getTimeBounds(this.timeRows));
    },
    /** Return the realtime chart to the rolling latest-window view. */
    resumeRealtimeAutoFollow() {
      this.realtime.autoFollow = true;
      this.syncRealtimeVisibleRange();
    },
    /** Load runtime files and the initial run bundle when the renderer starts. */
    async initialize() {
      this.isLoading = true;
      try {
        const payload = await window.gasViz.initializeApp() as any;
        this.config = payload.config;
        this.boilers = payload.boilers;
        this.userSettings = validateUserSettings(payload.userSettings);
        this.runSummaries = payload.runs;
        this.selection = clonePlain(this.userSettings.selection);
        this.chart = clonePlain(this.userSettings.chart);
        this.visibleRange = clonePlain(this.userSettings.visibleRange);
        this.normalizeSelection();
        await this.loadSelectedRun();
        this.initialized = true;
      } catch (error) {
        this.errorMessage = String(error);
        await writeRendererLog("error", "Failed to initialize the application.", { error: String(error) });
      } finally {
        this.isLoading = false;
      }
    },
    /** Re-scan output directories and reload the currently selected run. */
    async refreshRuns() {
      this.isLoading = true;
      try {
        this.runSummaries = await window.gasViz.scanRuns();
        this.normalizeSelection();
        await this.loadSelectedRun();
      } catch (error) {
        this.errorMessage = String(error);
        await writeRendererLog("error", "Failed to refresh run summaries.", { error: String(error) });
      } finally {
        this.isLoading = false;
      }
    },
    /**
     * Load the currently selected run/fold/split bundle from the main process.
     * The method also validates the active variable and restores the visible range.
     */
    async loadSelectedRun() {
      if (!this.selection.runPath) {
        this.currentBundle = null;
        return;
      }

      this.isLoading = true;
      try {
        const bundle = await window.gasViz.loadRunBundle({
          boilerId: this.selection.boilerId,
          runPath: this.selection.runPath,
          fold: this.selection.fold,
          split: this.selection.split,
        }) as any;
        this.currentBundle = bundle;

        const variableOptions = bundle.variables.ordered.map((item) => item.fieldEn);
        if (!variableOptions.includes(this.selection.variable)) {
          this.selection.variable = variableOptions.includes(this.config.defaults.variable)
            ? this.config.defaults.variable
            : variableOptions[0];
        }

        const initialRange = resolveInitialVisibleRange(
          bundle.rows,
          Number(this.config?.data?.days_per_chunk || 5),
        );
        const hasPersistedRange = this.visibleRange.start !== null && this.visibleRange.end !== null;
        if (
          hasPersistedRange &&
          bundle.rows.some((item) => item.timeMs >= this.visibleRange.start && item.timeMs <= this.visibleRange.end)
        ) {
          this.visibleRange = {
            start: this.visibleRange.start,
            end: this.visibleRange.end,
          };
        } else {
          this.visibleRange = initialRange;
        }

        this.selectedTimeMs = bundle.rows.at(-1)?.timeMs ?? null;
        const nextAgentContextKey = [
          this.selection.boilerId,
          this.selection.runPath,
          this.selection.fold,
          this.selection.split,
        ].join("|");
        if (this.agentContextKey !== nextAgentContextKey) {
          this.resetAgentConversation(nextAgentContextKey);
        }
        this.scheduleSettingsPersist();

        if (this.realtime.active) {
          this.resetRealtimePlaybackState();
          this.startRealtimePlayback();
        }
      } catch (error) {
        this.errorMessage = String(error);
        this.currentBundle = null;
        await writeRendererLog("error", "Failed to load the selected run bundle.", {
          error: String(error),
          selection: clonePlain(this.selection),
        });
      } finally {
        this.isLoading = false;
      }
    },
    /** Apply a selection patch that changes the loaded run bundle. */
    async applyRunSelection(patch) {
      Object.assign(this.selection, patch);
      this.normalizeSelection();
      this.scheduleSettingsPersist();
      await this.loadSelectedRun();
    },
    /** Change only the active variable without reloading the bundle. */
    setVariable(fieldName) {
      this.selection.variable = fieldName;
      this.scheduleSettingsPersist();
      if (this.realtime.active) {
        this.resetRealtimePlaybackState();
        this.startRealtimePlayback();
      }
    },
    /** Update the visible time window shared by charts and metrics. */
    setVisibleRange(range) {
      this.visibleRange = range;
      this.scheduleSettingsPersist();
    },
    /** Track the timestamp selected via hover or click in the chart. */
    setSelectedTime(timeMs) {
      if (this.realtime.active) {
        return;
      }
      this.selectedTimeMs = timeMs;
    },
    /** Switch the preferred agent scope for upcoming analysis questions. */
    setAgentScopePreference(scope) {
      this.agentScopePreference = scope === "visible_range" ? "visible_range" : "split_all";
    },
    /** Reset the in-memory agent session when the loaded run context changes. */
    resetAgentConversation(contextKey = "") {
      this.agentMessages = [];
      this.agentErrorMessage = "";
      this.agentIsLoading = false;
      this.agentContextKey = contextKey;
    },
    /** Send one natural-language analysis question to the main-process agent. */
    async askAgent(question) {
      const trimmedQuestion = String(question || "").trim();
      if (!trimmedQuestion || !this.currentBundle) {
        return;
      }

      this.agentErrorMessage = "";
      this.agentIsLoading = true;
      this.agentMessages.push({
        id: `${Date.now()}_user`,
        role: "user",
        content: trimmedQuestion,
      });

      try {
        const response = await window.gasViz.agentQuery({
          boilerId: this.selection.boilerId,
          runPath: this.selection.runPath,
          fold: this.selection.fold,
          split: this.selection.split,
          currentVariable: this.selection.variable,
          visibleRange: clonePlain(this.visibleRange),
          question: trimmedQuestion,
          messages: clonePlain(this.agentConversationHistory),
          scopePreference: this.agentScopePreference,
        }) as any;
        this.agentMessages.push({
          id: `${Date.now()}_assistant`,
          role: "assistant",
          content: String(response?.answer || ""),
          analysisSteps: Array.isArray(response?.analysisSteps) ? response.analysisSteps : [],
          toolTrace: Array.isArray(response?.toolTrace) ? response.toolTrace : [],
          scopeUsed: String(response?.scopeUsed || "split_all"),
        });
      } catch (error) {
        const message = `分析失败：${String(error)}`;
        this.agentErrorMessage = message;
        this.agentMessages.push({
          id: `${Date.now()}_assistant_error`,
          role: "assistant",
          content: message,
          analysisSteps: [],
          toolTrace: [],
          scopeUsed: this.agentScopePreference,
          isError: true,
        });
        await writeRendererLog("error", "Agent analysis request failed.", {
          error: String(error),
          selection: clonePlain(this.selection),
        });
      } finally {
        this.agentIsLoading = false;
      }
    },
    /** Toggle one chart layer such as actual, interval, or standard deviation. */
    setChartPreference(key, value) {
      this.chart[key] = value;
      this.scheduleSettingsPersist();
    },
    /** Open the global settings drawer. */
    openSettings() {
      this.settingsOpen = true;
    },
    /** Close the global settings drawer. */
    closeSettings() {
      this.settingsOpen = false;
    },
    /** Persist config updates and refresh run discovery because paths may change. */
    async saveConfigDraft(nextConfig) {
      this.config = await window.gasViz.saveConfig(clonePlain(nextConfig));
      await this.refreshRuns();
    },
    /** Request the Electron main process to export a chart snapshot to disk. */
    async exportChart(dataUrl, defaultFileName) {
      return window.gasViz.exportChartImage({ dataUrl, defaultFileName });
    },
  },
});
