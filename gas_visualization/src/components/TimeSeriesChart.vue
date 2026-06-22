<template>
  <section class="card chart-card">
    <header class="chart-header">
      <div class="chart-title">
        <h2>{{ variableMeta?.fieldCn || "变量曲线" }}</h2>
        <p>{{ variableMeta?.fieldEn || "" }}</p>
        <p v-if="mode === 'realtime'" class="chart-mode-text">
          {{ isAutoFollow ? "自动跟随最新时刻" : "历史回看窗口已锁定" }}
        </p>
      </div>
      <div class="chart-actions chart-controls">
        <label v-if="mode !== 'realtime'"><input :checked="chart.showActual" :disabled="!capabilities.hasActual" type="checkbox" @change="emitToggle('showActual', $event)" /> 真实值</label>
        <label><input :checked="chart.showPredicted" :disabled="!capabilities.hasPredicted" type="checkbox" @change="emitToggle('showPredicted', $event)" /> 预测值</label>
        <label><input :checked="chart.showThreshold" :disabled="!capabilities.hasThreshold" type="checkbox" @change="emitToggle('showThreshold', $event)" /> 阈值线</label>
        <label><input :checked="chart.showInterval" :disabled="!capabilities.hasInterval" type="checkbox" @change="emitToggle('showInterval', $event)" /> 区间带</label>
        <label><input :checked="chart.showQuantiles" :disabled="!capabilities.hasQuantiles" type="checkbox" @change="emitToggle('showQuantiles', $event)" /> 分位数</label>
        <label><input :checked="chart.showStd" :disabled="!capabilities.hasStd" type="checkbox" @change="emitToggle('showStd', $event)" /> 标准差</label>
      </div>
      <div class="chart-actions chart-buttons">
        <button class="ghost-button" type="button" @click="$emit('export-chart')">导出图像</button>
        <button v-if="mode === 'detail'" class="ghost-button" type="button" @click="resetRange">重置视图</button>
        <button
          v-else-if="!isAutoFollow"
          class="ghost-button"
          type="button"
          @click="$emit('resume-auto-follow')"
        >
          恢复自动跟随
        </button>
      </div>
    </header>
    <div ref="chartRef" class="chart-main"></div>
    <div v-if="chart.showStd && capabilities.hasStd" ref="stdChartRef" class="chart-std"></div>
  </section>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";
import * as echarts from "echarts";

import { buildBrokenLineData, findNearestTimeIndex, resolveInitialVisibleRange } from "@shared/timeSeries";

interface TimeRow {
  timestamp: string;
  timeMs: number;
}

interface ChartSeries {
  actual?: Array<number | null>;
  predicted?: Array<number | null>;
  lower?: Array<number | null>;
  upper?: Array<number | null>;
  std?: Array<number | null>;
  quantiles?: Record<string, Array<number | null>>;
}

const props = withDefaults(defineProps<{
  timeRows?: TimeRow[];
  variableMeta?: any;
  series?: ChartSeries | null;
  chart: any;
  capabilities: any;
  visibleRange: { start: number | null; end: number | null };
  gapBreakSeconds?: number;
  daysPerChunk?: number;
  mode?: "detail" | "realtime";
  isAutoFollow?: boolean;
}>(), {
  timeRows: () => [],
  variableMeta: null,
  series: null,
  gapBreakSeconds: 30,
  daysPerChunk: 5,
  mode: "detail",
  isAutoFollow: false,
});

const emit = defineEmits(["update-visible-range", "select-time", "toggle", "export-chart", "resume-auto-follow"]);

const chartRef = ref<HTMLElement | null>(null);
const stdChartRef = ref<HTMLElement | null>(null);
let chartInstance: any = null;
let stdChartInstance: any = null;
const LINKED_CHART_GROUP = "gas-visualization-linked-charts";
const MAX_RENDER_POINTS = 6000;
const MAIN_LEGEND_TOP = 8;
const MAIN_GRID_TOP = 68;
const QUANTILE_INTERVAL_BANDS = [
  { lower: "0_005", upper: "0_995", name: "99%分位数区间", color: "rgba(37, 99, 235, 0.10)" },
  { lower: "0_05", upper: "0_95", name: "90%分位数区间", color: "rgba(14, 165, 233, 0.14)" },
  { lower: "0_25", upper: "0_75", name: "50%分位数区间", color: "rgba(245, 158, 11, 0.20)" },
];
const SIGMA_INTERVAL_BANDS = [
  { sigma: 3, name: "3σ区间", color: "rgba(37, 99, 235, 0.10)" },
  { sigma: 2, name: "2σ区间", color: "rgba(14, 165, 233, 0.14)" },
  { sigma: 1, name: "1σ区间", color: "rgba(245, 158, 11, 0.20)" },
];

/** Keep all time ticks and crosshair labels in one compact format. */
function formatAxisTime(value) {
  if (!Number.isFinite(Number(value))) {
    return "";
  }
  const date = new Date(Number(value));
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  const hour = String(date.getHours()).padStart(2, "0");
  const minute = String(date.getMinutes()).padStart(2, "0");
  return `${month}-${day} ${hour}:${minute}`;
}

// Full extent is used to clamp zooming and panning even when only a sampled subset is rendered.
const fullTimeExtent = computed(() => ({
  start: props.timeRows[0]?.timeMs,
  end: props.timeRows[props.timeRows.length - 1]?.timeMs,
}));

/** Binary-search the first row whose timestamp is at or after the target. */
function findFirstIndexAtOrAfter(targetTimeMs) {
  let left = 0;
  let right = props.timeRows.length - 1;
  let result = props.timeRows.length - 1;

  while (left <= right) {
    const middle = Math.floor((left + right) / 2);
    if (props.timeRows[middle].timeMs >= targetTimeMs) {
      result = middle;
      right = middle - 1;
    } else {
      left = middle + 1;
    }
  }

  return result;
}

/** Binary-search the last row whose timestamp is at or before the target. */
function findLastIndexAtOrBefore(targetTimeMs) {
  let left = 0;
  let right = props.timeRows.length - 1;
  let result = 0;

  while (left <= right) {
    const middle = Math.floor((left + right) / 2);
    if (props.timeRows[middle].timeMs <= targetTimeMs) {
      result = middle;
      left = middle + 1;
    } else {
      right = middle - 1;
    }
  }

  return result;
}

/**
 * Down-sample the current visible window before sending it to ECharts.
 * The store keeps the full series, but the chart only renders a capped subset
 * so large training splits do not freeze the renderer.
 */
function buildSampledIndices(startIndex, endIndex) {
  const count = endIndex - startIndex + 1;
  if (count <= MAX_RENDER_POINTS) {
    return Array.from({ length: count }, (_, index) => startIndex + index);
  }

  const step = Math.ceil(count / MAX_RENDER_POINTS);
  const indices = [];
  for (let index = startIndex; index <= endIndex; index += step) {
    indices.push(index);
  }
  if (indices[indices.length - 1] !== endIndex) {
    indices.push(endIndex);
  }
  return indices;
}

/** Pick one series by sampled indices. */
function pickSeriesValues(values, indices) {
  return indices.map((index) => values?.[index] ?? null);
}

// Assemble the sampled payload shared by the main chart and the optional std sub-chart.
const renderPayload = computed(() => {
  if (!props.series || props.timeRows.length === 0) {
    return null;
  }

  const rangeStart = props.visibleRange.start ?? fullTimeExtent.value.start;
  const rangeEnd = props.visibleRange.end ?? fullTimeExtent.value.end;
  const startIndex = Math.max(0, findFirstIndexAtOrAfter(rangeStart) - 1);
  const endIndex = Math.min(props.timeRows.length - 1, findLastIndexAtOrBefore(rangeEnd) + 1);
  const sampledIndices = buildSampledIndices(startIndex, endIndex);

  return {
    rows: sampledIndices.map((index) => props.timeRows[index]),
    actual: pickSeriesValues(props.series.actual, sampledIndices),
    predicted: pickSeriesValues(props.series.predicted, sampledIndices),
    lower: pickSeriesValues(props.series.lower, sampledIndices),
    upper: pickSeriesValues(props.series.upper, sampledIndices),
    std: pickSeriesValues(props.series.std, sampledIndices),
    quantiles: Object.fromEntries(
      Object.entries(props.series.quantiles || {}).map(([label, values]) => [
        label,
        pickSeriesValues(values, sampledIndices),
      ]),
    ),
  };
});

/** Format numeric values consistently across axes, panels, and tooltips. */
function formatValue(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "N/A";
  }
  return Number(value).toFixed(2);
}

function isFiniteChartValue(value) {
  return value !== null && value !== undefined && Number.isFinite(Number(value));
}

function buildIntervalBandSeries(name, lowerValues, upperValues, color, stackName) {
  if (!renderPayload.value) {
    return [];
  }

  const intervalValues = upperValues.map((upper, index) => {
    const lower = lowerValues[index];
    if (!isFiniteChartValue(upper) || !isFiniteChartValue(lower)) {
      return null;
    }
    return Number(upper) - Number(lower);
  });

  return [
    {
      name: "__interval_base__{}".replace("{}", stackName),
      type: "line",
      stack: stackName,
      showSymbol: false,
      connectNulls: false,
      lineStyle: { opacity: 0 },
      emphasis: { disabled: true },
      tooltip: { show: false },
      data: buildBrokenLineData(renderPayload.value.rows, lowerValues, props.gapBreakSeconds),
      z: 1,
    },
    {
      name,
      type: "line",
      stack: stackName,
      showSymbol: false,
      connectNulls: false,
      lineStyle: { opacity: 0 },
      areaStyle: { color },
      emphasis: { disabled: true },
      tooltip: { show: false },
      data: buildBrokenLineData(renderPayload.value.rows, intervalValues, props.gapBreakSeconds),
      z: 1,
    },
  ];
}

function buildQuantileIntervalBands() {
  if (!renderPayload.value) {
    return [];
  }

  return QUANTILE_INTERVAL_BANDS.flatMap((band) => {
    const lower = renderPayload.value?.quantiles?.[band.lower];
    const upper = renderPayload.value?.quantiles?.[band.upper];
    if (!lower || !upper) {
      return [];
    }
    return buildIntervalBandSeries(
      band.name,
      lower,
      upper,
      band.color,
      "quantile_{}_{}".replace("{}", band.lower).replace("{}", band.upper),
    );
  });
}

function buildSigmaIntervalBands() {
  if (!renderPayload.value) {
    return [];
  }

  const predicted = renderPayload.value.predicted || [];
  const std = renderPayload.value.std || [];
  return SIGMA_INTERVAL_BANDS.flatMap((band) => {
    const lower = predicted.map((value, index) => (
      isFiniteChartValue(value) && isFiniteChartValue(std[index])
        ? Number(value) - band.sigma * Number(std[index])
        : null
    ));
    const upper = predicted.map((value, index) => (
      isFiniteChartValue(value) && isFiniteChartValue(std[index])
        ? Number(value) + band.sigma * Number(std[index])
        : null
    ));
    return buildIntervalBandSeries(
      band.name,
      lower,
      upper,
      band.color,
      "sigma_{}".replace("{}", String(band.sigma)),
    );
  });
}

/** Emit one chart-layer toggle back to the parent page. */
function emitToggle(key, event) {
  emit("toggle", { key, value: event.target.checked });
}

/** Convert the persisted visible range into the ECharts dataZoom shape. */
function getZoomRange() {
  return {
    startValue: props.visibleRange.start ?? undefined,
    endValue: props.visibleRange.end ?? undefined,
  };
}

/** Keep panning and zooming constrained to the full loaded time extent. */
function clampRangeToExtent(start, end) {
  const fullStart = fullTimeExtent.value.start;
  const fullEnd = fullTimeExtent.value.end;
  if (!Number.isFinite(fullStart) || !Number.isFinite(fullEnd)) {
    return { start, end };
  }

  const fullSpan = fullEnd - fullStart;
  const requestedSpan = Math.max((end ?? fullEnd) - (start ?? fullStart), 1);
  if (requestedSpan >= fullSpan) {
    return { start: fullStart, end: fullEnd };
  }

  let nextStart = Number.isFinite(start) ? start : fullStart;
  let nextEnd = Number.isFinite(end) ? end : fullEnd;

  if (nextStart < fullStart) {
    nextStart = fullStart;
    nextEnd = nextStart + requestedSpan;
  }

  if (nextEnd > fullEnd) {
    nextEnd = fullEnd;
    nextStart = nextEnd - requestedSpan;
  }

  return {
    start: nextStart,
    end: nextEnd,
  };
}

/** Format crosshair labels for both the time axis and value axis. */
function buildAxisPointerLabelFormatter({ axisDimension, value }) {
  if (axisDimension === "x") {
    return formatAxisTime(value);
  }
  return formatValue(value);
}

/**
 * Resolve tooltip values from the original unsampled arrays.
 * This preserves accurate hover output even when the rendered line is sampled.
 */
function getTooltipPayload(timeMs) {
  if (!props.series || props.timeRows.length === 0) {
    return null;
  }

  const index = findNearestTimeIndex(props.timeRows, timeMs);
  if (index < 0) {
    return null;
  }

  return {
    actual: props.series.actual?.[index],
    predicted: props.series.predicted?.[index],
    lower: props.series.lower?.[index],
    upper: props.series.upper?.[index],
    std: props.series.std?.[index],
    quantiles: Object.fromEntries(
      Object.entries(props.series.quantiles || {}).map(([label, values]) => [label, values[index]]),
    ),
  };
}

/** Build the HTML tooltip displayed when hovering the chart. */
function buildTooltipFormatter(params) {
  const first = Array.isArray(params) ? params.find((item) => item.value?.[0]) : params;
  if (!first) {
    return "";
  }
  const timeMs = Array.isArray(first.value) ? Number(first.value[0]) : Number(first.axisValue);
  const payload = getTooltipPayload(timeMs);
  if (!payload) {
    return "";
  }

  const lines = [
    `<strong>${new Date(timeMs).toLocaleString("zh-CN", { hour12: false })}</strong>`,
    `${props.variableMeta?.fieldCn || props.variableMeta?.fieldEn || "变量"} (${props.variableMeta?.unit || ""})`,
  ];
  if (props.mode !== "realtime") {
    lines.push(`真实值：${formatValue(payload.actual)}`);
  }
  lines.push(`预测值：${formatValue(payload.predicted)}`);
  if (payload.lower !== null && payload.lower !== undefined) {
    lines.push(`置信区间下界：${formatValue(payload.lower)}`);
  }
  if (payload.upper !== null && payload.upper !== undefined) {
    lines.push(`置信区间上界：${formatValue(payload.upper)}`);
  }
  if (payload.std !== null && payload.std !== undefined) {
    lines.push(`标准差：${formatValue(payload.std)}`);
  }
  for (const [label, value] of Object.entries(payload.quantiles || {})) {
    if (value !== null && value !== undefined) {
      lines.push(`q${label}：${formatValue(value)}`);
    }
  }
  return lines.join("<br/>");
}

/**
 * Build the main ECharts option with lines, interval shading, legend,
 * threshold overlay, crosshair, and zoom controls.
 */
function buildMainOption() {
  if (!props.series || props.timeRows.length === 0 || !renderPayload.value) {
    return { title: { text: "暂无可视化数据" } };
  }

  const thresholdData = renderPayload.value.rows.map(() => props.variableMeta?.threshold ?? null);
  const quantileEntries = Object.entries(renderPayload.value.quantiles || {});
  const quantileSeries = props.chart.showQuantiles
    ? quantileEntries.map(([label, values], index) => ({
        name: `q${label}`,
        type: "line",
        showSymbol: false,
        connectNulls: false,
        lineStyle: {
          width: label === "0_5" ? 2 : 1,
          type: label === "0_5" ? "solid" : "dashed",
          opacity: 0.85,
        },
        data: buildBrokenLineData(renderPayload.value.rows, values, props.gapBreakSeconds),
        color: ["#7acb8c", "#65be79", "#4fae66", "#3b9654", "#297842"][index % 5],
      }))
    : [];

  const series = [];

  if (props.chart.showInterval && props.capabilities.hasInterval) {
    const quantileIntervalBands = buildQuantileIntervalBands();
    series.push(...(quantileIntervalBands.length > 0 ? quantileIntervalBands : buildSigmaIntervalBands()));
  }

  if (props.mode !== "realtime" && props.chart.showActual && props.capabilities.hasActual) {
    series.push({
      name: "真实值",
      type: "line",
      showSymbol: false,
      lineStyle: { width: 2, color: "#1f2933" },
      sampling: "lttb",
      data: buildBrokenLineData(renderPayload.value.rows, renderPayload.value.actual || [], props.gapBreakSeconds),
    });
  }

  if (props.chart.showPredicted && props.capabilities.hasPredicted) {
    series.push({
      name: "预测值",
      type: "line",
      showSymbol: false,
      lineStyle: { width: 2, color: props.variableMeta?.color || "#157f3b" },
      sampling: "lttb",
      data: buildBrokenLineData(renderPayload.value.rows, renderPayload.value.predicted || [], props.gapBreakSeconds),
    });
  }

  if (props.chart.showThreshold && props.capabilities.hasThreshold) {
    series.push({
      name: "阈值线",
      type: "line",
      showSymbol: false,
      lineStyle: {
        type: "dashed",
        color: "#f57c00",
        width: 1.5,
      },
      tooltip: { show: false },
      data: buildBrokenLineData(
        renderPayload.value.rows,
        thresholdData,
        props.gapBreakSeconds,
      ),
    });
  }

  series.push(...quantileSeries);
  const legendData = series
    .map((item) => item.name)
    .filter((name) => name && !String(name).startsWith("__interval_base__"));
  const mainGridBottom = props.mode === "realtime" ? 86 : 110;
  const dataZoom: any[] = [
    {
      type: "slider",
      xAxisIndex: 0,
      filterMode: "none",
      bottom: 28,
      ...getZoomRange(),
    },
  ];

  if (props.mode === "detail") {
    dataZoom.unshift({
      type: "inside",
      xAxisIndex: 0,
      filterMode: "none",
      zoomOnMouseWheel: true,
      moveOnMouseWheel: false,
      moveOnMouseMove: true,
      ...getZoomRange(),
    });
    dataZoom.push(
      {
        type: "inside",
        yAxisIndex: 0,
        filterMode: "none",
        zoomOnMouseWheel: "shift",
        moveOnMouseWheel: false,
        moveOnMouseMove: false,
      },
      {
        type: "slider",
        yAxisIndex: 0,
        filterMode: "none",
        orient: "vertical",
        left: 8,
        top: MAIN_GRID_TOP,
        bottom: 110,
        width: 14,
      },
    );
  }

  return {
    animation: false,
    grid: { left: 82, right: 30, top: MAIN_GRID_TOP, bottom: mainGridBottom },
    legend: {
      show: true,
      type: "scroll",
      top: MAIN_LEGEND_TOP,
      left: 16,
      right: 32,
      selectedMode: false,
      data: legendData,
      textStyle: {
        color: "#355246",
        fontSize: 12,
      },
    },
    axisPointer: {
      show: true,
      triggerTooltip: true,
      snap: false,
      label: {
        show: true,
        backgroundColor: "#5e7366",
      },
    },
    tooltip: {
      trigger: "axis",
      triggerOn: "mousemove|click",
      axisPointer: {
        type: "cross",
        animation: false,
        snap: false,
        label: {
          show: true,
          formatter: buildAxisPointerLabelFormatter,
        },
      },
      formatter: buildTooltipFormatter,
    },
    xAxis: {
      type: "time",
      axisLabel: { formatter: (value) => formatAxisTime(value) },
      min: fullTimeExtent.value.start,
      max: fullTimeExtent.value.end,
      axisPointer: {
        show: true,
        snap: false,
        label: {
          show: true,
          formatter: ({ value }) => formatAxisTime(value),
        },
      },
    },
    yAxis: {
      type: "value",
      name: props.variableMeta?.unit || "",
      scale: true,
      splitLine: { lineStyle: { color: "#dbe7d6" } },
      axisPointer: {
        show: true,
        label: {
          show: true,
          formatter: ({ value }) => formatValue(value),
        },
      },
    },
    dataZoom,
    series,
  };
}

/** Build the optional standard-deviation sub-chart linked to the main chart. */
function buildStdOption() {
  if (!renderPayload.value) {
    return { title: { text: "暂无标准差数据" } };
  }

  return {
    animation: false,
    grid: { left: 60, right: 30, top: 20, bottom: 30 },
    axisPointer: {
      show: true,
      snap: false,
      label: {
        show: true,
        backgroundColor: "#5e7366",
      },
    },
    xAxis: {
      type: "time",
      min: fullTimeExtent.value.start,
      max: fullTimeExtent.value.end,
      axisLabel: { formatter: (value) => formatAxisTime(value) },
      axisPointer: {
        show: true,
        snap: false,
        label: {
          show: true,
          formatter: ({ value }) => formatAxisTime(value),
        },
      },
    },
    yAxis: {
      type: "value",
      name: "std",
      splitLine: { lineStyle: { color: "#dbe7d6" } },
      axisPointer: {
        show: true,
        label: {
          show: true,
          formatter: ({ value }) => formatValue(value),
        },
      },
    },
    tooltip: {
      trigger: "axis",
      triggerOn: "mousemove|click",
      axisPointer: {
        type: "cross",
        animation: false,
        snap: false,
        label: {
          show: true,
          formatter: buildAxisPointerLabelFormatter,
        },
      },
    },
    series: [
      {
        name: "std",
        type: "line",
        showSymbol: false,
        lineStyle: { color: "#2d8f8c", width: 1.5 },
        sampling: "lttb",
        data: buildBrokenLineData(renderPayload.value.rows, renderPayload.value.std || [], props.gapBreakSeconds),
      },
    ],
  };
}

/**
 * Bind ECharts events back into Vue state.
 * Hover updates the selected timestamp, clicks lock the current point, and
 * dataZoom updates the persisted visible time range.
 */
function bindChartEvents(instance) {
  instance.on("updateAxisPointer", (event) => {
    if (props.mode === "realtime") {
      return;
    }
    const axisInfo = event.axesInfo?.find((item) => item.axisDim === "x");
    const timeMs = Number(axisInfo?.value);
    if (!Number.isFinite(timeMs)) {
      return;
    }
    const index = findNearestTimeIndex(props.timeRows, timeMs);
    if (index >= 0) {
      emit("select-time", props.timeRows[index].timeMs);
    }
  });

  instance.on("click", (params) => {
    if (props.mode === "realtime") {
      return;
    }
    const timeMs = Array.isArray(params.value) ? Number(params.value[0]) : Number(params.axisValue);
    if (!Number.isFinite(timeMs)) {
      return;
    }
    const index = findNearestTimeIndex(props.timeRows, timeMs);
    if (index >= 0) {
      emit("select-time", props.timeRows[index].timeMs);
    }
  });

  instance.on("datazoom", () => {
    const option = instance.getOption();
    const zoom = option.dataZoom?.find(
      (item) => item.xAxisIndex !== undefined && (item.startValue !== undefined || item.endValue !== undefined),
    );
    if (!zoom) {
      return;
    }
    const nextStart = Number.isFinite(Number(zoom.startValue)) ? Number(zoom.startValue) : props.visibleRange.start;
    const nextEnd = Number.isFinite(Number(zoom.endValue)) ? Number(zoom.endValue) : props.visibleRange.end;
    if (nextStart === props.visibleRange.start && nextEnd === props.visibleRange.end) {
      return;
    }
    emit("update-visible-range", {
      start: nextStart,
      end: nextEnd,
    });
  });
}

/** Pan the current time window left or right by a fraction of the visible span. */
function panVisibleRange(direction) {
  const currentStart = props.visibleRange.start ?? fullTimeExtent.value.start;
  const currentEnd = props.visibleRange.end ?? fullTimeExtent.value.end;
  if (!Number.isFinite(currentStart) || !Number.isFinite(currentEnd)) {
    return;
  }

  const span = Math.max(currentEnd - currentStart, 60_000);
  const step = Math.max(Math.round(span * 0.15), 60_000);
  const nextRange = clampRangeToExtent(
    currentStart + direction * step,
    currentEnd + direction * step,
  );

  if (nextRange.start === props.visibleRange.start && nextRange.end === props.visibleRange.end) {
    return;
  }

  emit("update-visible-range", nextRange);
}

/** Support keyboard panning without hijacking active form controls. */
function handleWindowKeydown(event) {
  if (props.mode === "realtime") {
    return;
  }
  if (event.defaultPrevented) {
    return;
  }
  if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") {
    return;
  }

  const activeElement = document.activeElement as HTMLElement | null;
  const tagName = activeElement?.tagName;
  if (
    tagName === "INPUT"
    || tagName === "SELECT"
    || tagName === "TEXTAREA"
    || activeElement?.isContentEditable
  ) {
    return;
  }

  event.preventDefault();
  panVisibleRange(event.key === "ArrowLeft" ? -1 : 1);
}

/** Create or update the main chart and optional std chart. */
function renderCharts() {
  if (!chartRef.value) {
    return;
  }
  if (!chartInstance) {
    chartInstance = echarts.init(chartRef.value);
    chartInstance.group = LINKED_CHART_GROUP;
    bindChartEvents(chartInstance);
  }
  chartInstance.resize();
  chartInstance.setOption(buildMainOption(), true);

  if (props.chart.showStd && props.capabilities.hasStd && stdChartRef.value) {
    if (!stdChartInstance) {
      stdChartInstance = echarts.init(stdChartRef.value);
      stdChartInstance.group = LINKED_CHART_GROUP;
    }
    stdChartInstance.resize();
    stdChartInstance.setOption(buildStdOption(), true);
    echarts.connect(LINKED_CHART_GROUP);
  } else if (stdChartInstance) {
    echarts.disconnect(LINKED_CHART_GROUP);
    stdChartInstance.dispose();
    stdChartInstance = null;
  }
}

/** Reset the visible time range to the default chunk configured by the app. */
function resetRange() {
  emit("update-visible-range", resolveInitialVisibleRange(props.timeRows, props.daysPerChunk));
}

/** Export the chart canvas as a PNG data URL for the Electron save dialog. */
function exportImage() {
  return chartInstance?.getDataURL({
    type: "png",
    pixelRatio: 2,
    backgroundColor: "#f8fbf5",
  }) || null;
}

defineExpose({ exportImage });

// Register global listeners once the component is mounted.
onMounted(() => {
  renderCharts();
  window.addEventListener("resize", renderCharts);
  window.addEventListener("keydown", handleWindowKeydown);
});

watch(
  () => [props.series, props.visibleRange.start, props.visibleRange.end, props.chart, props.variableMeta, props.mode, props.isAutoFollow],
  () => {
    renderCharts();
  },
  { deep: true },
);

// Always dispose ECharts instances explicitly to avoid detached canvas leaks.
onBeforeUnmount(() => {
  window.removeEventListener("resize", renderCharts);
  window.removeEventListener("keydown", handleWindowKeydown);
  echarts.disconnect(LINKED_CHART_GROUP);
  chartInstance?.dispose();
  stdChartInstance?.dispose();
});
</script>
