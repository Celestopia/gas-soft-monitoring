<template>
  <main class="page detail-page">
    <header class="page-header detail-header">
      <div class="detail-header-spacer" aria-hidden="true"></div>
      <h1 class="detail-page-title">锅炉详情</h1>
      <div class="header-actions">
        <button class="ghost-button" type="button" @click="goDashboard">返回工作台</button>
        <button class="ghost-button" type="button" @click="goRealtime">进入实况页</button>
        <button class="ghost-button" type="button" @click="store.openSettings()">设置</button>
      </div>
    </header>

    <RunSelectionPanel compact show-variable show-refresh-button />

    <section v-if="store.currentBundle" class="detail-content">
      <div class="detail-layout">
        <StatusPanel :snapshot="store.selectedSnapshot" />
        <TimeSeriesChart
          ref="chartRef"
          :time-rows="store.timeRows"
          :variable-meta="store.currentVariableDescriptor"
          :series="store.currentVariableSeries"
          :chart="store.chart"
          :capabilities="store.chartCapabilities"
          :visible-range="store.visibleRange"
          :gap-break-seconds="Number(store.config?.data?.gap_break_seconds || 30)"
          :days-per-chunk="Number(store.config?.data?.days_per_chunk || 5)"
          @update-visible-range="store.setVisibleRange"
          @select-time="store.setSelectedTime"
          @toggle="handleToggle"
          @export-chart="exportChart"
        />
        <aside class="detail-side-column">
          <MetricsPanel :metrics="store.visibleMetrics" />
          <ModelInfoPanel
            :metadata="store.currentBundle.metadata"
            :fit-summary="store.currentBundle.fitSummary"
          />
        </aside>
      </div>
      <AgentChatPanel class="detail-chat-panel" />
    </section>
  </main>
</template>

<script setup lang="ts">
import { ref } from "vue";
import { useRouter } from "vue-router";

import AgentChatPanel from "@/components/AgentChatPanel.vue";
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

/** Switch from the analysis page into the realtime monitoring page. */
function goRealtime() {
  router.push("/realtime");
}

/** Forward checkbox changes from the chart header into persisted store state. */
function handleToggle(payload) {
  store.setChartPreference(payload.key, payload.value);
}

/** Ask the chart component for a PNG snapshot and export it through Electron. */
async function exportChart() {
  const dataUrl = chartRef.value?.exportImage?.();
  if (dataUrl) {
    await store.exportChart(dataUrl, `${store.selection.variable}_${store.selection.split}.png`);
  }
}
</script>
