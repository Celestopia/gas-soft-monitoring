<template>
  <section class="card side-panel">
    <header class="panel-header">
      <h3>{{ title }}</h3>
      <p>{{ snapshot?.timestamp || "暂无数据" }}</p>
    </header>
    <div v-if="snapshot" class="status-table-list">
      <article v-for="item in snapshot.values" :key="item.fieldEn" class="status-table">
        <h4>{{ item.fieldCn }}</h4>
        <table>
          <tbody>
            <tr>
              <th>预测值</th>
              <td>{{ formatValue(item.predicted, item.unit) }}</td>
            </tr>
            <tr v-if="showActual">
              <th>真实值</th>
              <td>{{ formatValue(item.actual, item.unit) }}</td>
            </tr>
          </tbody>
        </table>
      </article>
    </div>
    <div v-else class="empty-state">
      当前没有可显示的数据点。
    </div>
  </section>
</template>

<script setup lang="ts">
defineProps({
  snapshot: {
    type: Object,
    default: null,
  },
  title: {
    type: String,
    default: "当前选中时刻状态",
  },
  showActual: {
    type: Boolean,
    default: true,
  },
});

/** Format one value in the selected-time status list. */
function formatValue(value, unit) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "N/A";
  }
  return `${Number(value).toFixed(2)} ${unit || ""}`.trim();
}
</script>
