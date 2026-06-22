<template>
  <main class="page dashboard-page">
    <header class="page-header">
      <div>
        <p class="eyebrow">Gas Data Visualization Platform</p>
        <h1>烟气数据可视化工作台</h1>
        <p class="page-intro">从本地输出目录中选择实验运行、Fold 和数据集，然后进入单变量详情分析。</p>
      </div>
      <div class="header-actions">
        <button class="primary-button" type="button" @click="goToDetail">进入详情页</button>
        <button class="ghost-button" type="button" @click="goToRealtime">进入实况页</button>
        <button class="ghost-button" type="button" @click="store.openSettings()">设置</button>
      </div>
    </header>

    <RunSelectionPanel :show-refresh-button="true" show-variable />

    <section class="dashboard-grid" v-if="store.currentBundle">
      <SummaryCard
        title="当前运行概览"
        :subtitle="store.currentBundle.metadata.activeExtension"
        :items="runItems"
      />
      <SummaryCard
        title="当前变量数据摘要"
        :subtitle="store.currentBundle.metadata.split"
        :items="metricItems"
      />
      <SummaryCard
        title="变量清单"
        subtitle="输出变量"
        :items="variableItems"
      />
    </section>
  </main>
</template>

<script setup lang="ts">
import { computed } from "vue";
import { useRouter } from "vue-router";

import RunSelectionPanel from "@/components/RunSelectionPanel.vue";
import SummaryCard from "@/components/SummaryCard.vue";
import { useAppStore } from "@/stores/appStore";

const router = useRouter();
const store = useAppStore();

// Show a compact overview of the currently selected run.
const runItems = computed(() => {
  if (!store.currentBundle) {
    return [];
  }
  return [
    { label: "锅炉", value: store.currentBundle.metadata.boilerName },
    { label: "模型", value: store.currentBundle.metadata.modelName },
    { label: "Fold", value: String(store.currentBundle.metadata.fold) },
    { label: "样本量", value: String(store.currentBundle.metadata.rowCount) },
    { label: "片段数", value: String(store.currentBundle.metadata.segmentCount || 0) },
  ];
});

// Pull aggregate metrics for the active split from the run summary payload.
const metricItems = computed(() => {
  const split = store.currentBundle?.summaryMetrics?.split?.name || "test";
  const aggregate = store.currentBundle?.summaryMetrics?.aggregate || {};
  return [
    { label: "Mean RMSE", value: formatMetric(aggregate[`${split}_mean_rmse`]) },
    { label: "Mean MAE", value: formatMetric(aggregate[`${split}_mean_mae`]) },
    { label: "Mean MAPE", value: formatMetric(aggregate[`${split}_mean_mape`]) },
    { label: "Mean Coverage", value: formatMetric(aggregate[`${split}_mean_coverage`], true) },
  ];
});

// The dashboard lists variables as a lightweight catalog rather than a data table.
const variableItems = computed(() => (
  store.currentBundle?.variables?.ordered?.map((item) => ({
    label: item.fieldCn,
    unit: item.unit || "",
    inline: true,
  })) || []
));

/** Format dashboard metrics consistently across cards. */
function formatMetric(value, asPercent = false) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "N/A";
  }
  return asPercent ? `${(Number(value) * 100).toFixed(2)}%` : Number(value).toFixed(2);
}

/** Navigate from the dashboard into the detailed single-variable analysis page. */
function goToDetail() {
  router.push("/detail");
}

/** Navigate from the dashboard into the realtime monitoring page. */
function goToRealtime() {
  router.push("/realtime");
}
</script>
