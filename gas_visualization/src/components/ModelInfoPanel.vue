<template>
  <section class="card side-panel">
    <header class="panel-header">
      <h3>模型与实验信息</h3>
    </header>
    <div class="metric-grid compact-grid model-info-grid">
      <div class="metric-item model-info-item">
        <span class="metric-key">锅炉</span>
        <strong class="metric-value wide-value">{{ metadata?.boilerName || "N/A" }}</strong>
      </div>
      <div class="metric-item model-info-item">
        <span class="metric-key">实验名</span>
        <strong class="metric-value wide-value">{{ metadata?.runName || "N/A" }}</strong>
      </div>
      <div class="metric-item model-info-item">
        <span class="metric-key">模型</span>
        <strong class="metric-value wide-value">{{ metadata?.modelName || "N/A" }}</strong>
      </div>
      <div class="metric-item model-info-item">
        <span class="metric-key">数据集</span>
        <strong class="metric-value">{{ metadata?.split || "N/A" }}</strong>
      </div>
    </div>
  </section>
</template>

<script setup lang="ts">
// This component is read-only and simply reflects metadata from the loaded run bundle.
defineProps({
  metadata: {
    type: Object,
    default: null,
  },
});
</script>
