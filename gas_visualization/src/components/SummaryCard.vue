<template>
  <section class="card summary-card">
    <header class="card-header">
      <h3>{{ title }}</h3>
      <span v-if="subtitle" class="card-subtitle">{{ subtitle }}</span>
    </header>
    <div class="summary-grid">
      <div v-for="item in items" :key="item.label" class="summary-item">
        <template v-if="item.inline">
          <div class="summary-inline">
            <strong class="summary-inline-label">{{ item.label }}</strong>
            <span v-if="item.unit" class="summary-inline-unit"> ({{ item.unit }})</span>
          </div>
        </template>
        <template v-else>
          <span class="summary-label">{{ item.label }}</span>
          <strong class="summary-value">{{ item.value }}</strong>
        </template>
      </div>
    </div>
  </section>
</template>

<script setup lang="ts">
interface SummaryItem {
  label: string;
  value?: string;
  unit?: string;
  inline?: boolean;
}

// Generic summary-card props let the dashboard reuse one visual shell for
// overview metadata, aggregate metrics, and the variable catalog.
withDefaults(defineProps<{
  title: string;
  subtitle?: string;
  items?: SummaryItem[];
}>(), {
  subtitle: "",
  items: () => [],
});
</script>
