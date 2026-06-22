<template>
  <section class="metrics-column">
    <section class="card side-panel">
      <header class="panel-header metrics-panel-header">
        <div>
          <h3>{{ panelTitle }}</h3>
          <p v-if="variant === 'realtime'">{{ currentTimestamp ? `截止 ${currentTimestamp}` : "暂无数据" }}</p>
        </div>
        <label v-if="variant === 'realtime'" class="metrics-window-field">
          <span>统计窗口（秒）</span>
          <input
            :value="windowSeconds"
            type="number"
            :min="windowBounds?.min"
            :max="windowBounds?.max"
            @change="emitWindowChange($event)"
          />
        </label>
      </header>
      <div v-if="variant === 'detail'" class="metric-grid side-metric-grid">
        <div class="metric-item metric-kv-item">
          <span class="metric-key">RMSE</span>
          <strong class="metric-value">{{ formatMetric(metrics?.regression?.rmse) }}</strong>
        </div>
        <div class="metric-item metric-kv-item">
          <span class="metric-key">MAE</span>
          <strong class="metric-value">{{ formatMetric(metrics?.regression?.mae) }}</strong>
        </div>
        <div class="metric-item metric-kv-item">
          <span class="metric-key">MAPE</span>
          <strong class="metric-value">{{ formatPercent(metrics?.regression?.mape) }}</strong>
        </div>
        <div class="metric-item metric-kv-item">
          <span class="metric-key">样本数</span>
          <strong class="metric-value">{{ metrics?.regression?.count ?? 0 }}</strong>
        </div>
        <div class="metric-item metric-kv-item">
          <span class="metric-key">均值</span>
          <strong class="metric-value">{{ formatMetric(metrics?.distribution?.mean) }}</strong>
        </div>
        <div class="metric-item metric-kv-item">
          <span class="metric-key">标准差</span>
          <strong class="metric-value">{{ formatMetric(metrics?.distribution?.std) }}</strong>
        </div>
        <div
          class="metric-item metric-kv-item"
          title="实际值落在预测置信区间[下限，上限]内所占的比例。"
        >
          <span class="metric-key">覆盖率</span>
          <strong class="metric-value">{{ formatPercent(metrics?.uncertainty?.coverage, true) }}</strong>
        </div>
        <div
          class="metric-item metric-kv-item"
          title="预测置信区间的平均宽度。"
        >
          <span class="metric-key">平均区间宽度</span>
          <strong class="metric-value">{{ formatMetric(metrics?.uncertainty?.intervalWidth) }}</strong>
        </div>
      </div>
      <div v-else-if="realtimeItems.length > 0" class="metric-grid side-metric-grid">
        <div
          v-for="item in realtimeItems"
          :key="item.key"
          class="metric-item metric-kv-item"
        >
          <span class="metric-key">{{ item.label }}</span>
          <strong class="metric-value">{{ item.value }}</strong>
        </div>
      </div>
      <div v-else class="empty-state">
        当前窗口内暂无可显示的统计信息。
      </div>
    </section>
  </section>
</template>

<script setup lang="ts">
import { computed } from "vue";

const props = defineProps({
  metrics: {
    type: Object,
    default: null,
  },
  variant: {
    type: String,
    default: "detail",
  },
  windowSeconds: {
    type: Number,
    default: 60,
  },
  windowBounds: {
    type: Object,
    default: null,
  },
  currentTimestamp: {
    type: String,
    default: "",
  },
});

const emit = defineEmits(["update-window-seconds"]);

const panelTitle = computed(() => (
  props.variant === "realtime"
    ? `过去 ${props.windowSeconds} 秒统计信息`
    : "当前选中时段统计信息"
));

const realtimeItems = computed(() => {
  if (props.variant !== "realtime" || !props.metrics) {
    return [];
  }

  return [
    { key: "current", label: "当前值", value: formatMetric(props.metrics.current) },
    { key: "count", label: "样本数", value: String(props.metrics.distribution?.count ?? 0) },
    { key: "mean", label: "均值", value: formatMetric(props.metrics.distribution?.mean) },
    { key: "std", label: "标准差", value: formatMetric(props.metrics.distribution?.std) },
    { key: "min", label: "最小值", value: formatMetric(props.metrics.distribution?.min) },
    { key: "max", label: "最大值", value: formatMetric(props.metrics.distribution?.max) },
    { key: "intervalWidth", label: "平均区间宽度", value: formatMetric(props.metrics.uncertainty?.intervalWidth) },
    { key: "meanStd", label: "平均标准差", value: formatMetric(props.metrics.uncertainty?.meanStd) },
  ].filter((item) => item.key === "count" || item.value !== "N/A");
});

/** Emit the trailing-window length requested by the realtime page. */
function emitWindowChange(event) {
  emit("update-window-seconds", Number(event.target.value));
}

/** Format a numeric metric for side-panel display. */
function formatMetric(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "N/A";
  }
  return Number(value).toFixed(2);
}

/** Format percentage-like metrics, optionally converting from a unit interval. */
function formatPercent(value, unitInterval = false) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "N/A";
  }
  const normalized = unitInterval ? Number(value) * 100 : Number(value);
  return `${normalized.toFixed(2)}%`;
}
</script>
