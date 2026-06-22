<template>
  <main class="page detail-page realtime-page">
    <header class="page-header detail-header">
      <div class="detail-header-spacer" aria-hidden="true"></div>
      <h1 class="detail-page-title">锅炉实况</h1>
      <div class="header-actions">
        <button class="ghost-button" type="button" @click="goDashboard">返回工作台</button>
        <button class="ghost-button" type="button" @click="goDetail">进入详情页</button>
        <button class="ghost-button" type="button" @click="store.openSettings()">设置</button>
      </div>
    </header>

    <RunSelectionPanel compact show-variable show-refresh-button />

    <section v-if="store.currentBundle" class="detail-content realtime-content">
      <div class="detail-layout">
        <StatusPanel
          :snapshot="store.realtimeSnapshot"
          title="当前时刻状态"
          :show-actual="false"
        />
        <TimeSeriesChart
          ref="chartRef"
          :time-rows="store.timeRows"
          :variable-meta="store.currentVariableDescriptor"
          :series="store.realtimeChartSeries"
          :chart="store.chart"
          :capabilities="store.realtimeChartCapabilities"
          :visible-range="store.realtimeVisibleRange"
          :gap-break-seconds="Number(store.config?.data?.gap_break_seconds || 30)"
          :days-per-chunk="Number(store.config?.data?.days_per_chunk || 5)"
          mode="realtime"
          :is-auto-follow="store.realtime.autoFollow"
          @update-visible-range="store.setRealtimeVisibleRange"
          @toggle="handleToggle"
          @resume-auto-follow="store.resumeRealtimeAutoFollow"
          @export-chart="exportChart"
        />
        <aside class="detail-side-column">
          <MetricsPanel
            variant="realtime"
            :metrics="store.realtimeMetrics"
            :window-seconds="store.realtime.statsWindowSeconds || store.realtimeWindowBounds.min"
            :window-bounds="store.realtimeWindowBounds"
            :current-timestamp="store.realtimeSnapshot?.timestamp || ''"
            @update-window-seconds="store.setRealtimeStatsWindowSeconds"
          />
          <ModelInfoPanel
            :metadata="store.currentBundle.metadata"
            :fit-summary="store.currentBundle.fitSummary"
          />
        </aside>
      </div>
    </section>
  </main>
</template>

<script setup lang="ts">
import { onBeforeUnmount, onMounted, ref } from "vue";
import { useRouter } from "vue-router";

import MetricsPanel from "@/components/MetricsPanel.vue";
import ModelInfoPanel from "@/components/ModelInfoPanel.vue";
import RunSelectionPanel from "@/components/RunSelectionPanel.vue";
import StatusPanel from "@/components/StatusPanel.vue";
import TimeSeriesChart from "@/components/TimeSeriesChart.vue";
import { useAppStore } from "@/stores/appStore";

const router = useRouter();
const store = useAppStore();
const chartRef = ref(null);

/** Return to the dashboard page. */
function goDashboard() {
  router.push("/");
}

/** Switch back to the analytical detail page. */
function goDetail() {
  router.push("/detail");
}

/** Forward checkbox changes from the chart header into persisted store state. */
function handleToggle(payload) {
  store.setChartPreference(payload.key, payload.value);
}

/** Ask the chart component for a PNG snapshot and export it through Electron. */
async function exportChart() {
  const dataUrl = chartRef.value?.exportImage?.();
  if (dataUrl) {
    await store.exportChart(dataUrl, `${store.selection.variable}_${store.selection.split}_realtime.png`);
  }
}

onMounted(() => {
  store.activateRealtimeMode();
});

onBeforeUnmount(() => {
  store.deactivateRealtimeMode();
});
</script>
