<template>
  <teleport to="body">
    <div v-if="store.settingsOpen" class="drawer-overlay" @click.self="store.closeSettings()">
      <aside class="drawer-panel">
        <header class="drawer-header">
          <div>
            <h2>平台设置</h2>
            <p>修改本地可视化平台的默认行为。</p>
          </div>
          <button class="ghost-button" type="button" @click="store.closeSettings()">关闭</button>
        </header>
        <form class="drawer-form" @submit.prevent="handleSave">
          <label>
            <span>数据根目录</span>
            <input v-model="draft.data.root_dir" type="text" />
          </label>
          <label>
            <span>时间断点阈值（秒）</span>
            <input v-model.number="draft.data.gap_break_seconds" type="number" min="1" />
          </label>
          <label>
            <span>默认时间块（天）</span>
            <input v-model.number="draft.data.days_per_chunk" type="number" min="1" />
          </label>
          <label>
            <span>默认数据集</span>
            <select v-model="draft.data.default_split">
              <option value="train">train</option>
              <option value="test">test</option>
            </select>
          </label>
          <label>
            <span>默认变量</span>
            <input v-model="draft.defaults.variable" type="text" />
          </label>
          <label>
            <span>主题</span>
            <select v-model="draft.ui.theme">
              <option value="green-light">green-light</option>
              <option value="forest-light">forest-light</option>
            </select>
          </label>
          <label>
            <span>实况播放间隔（毫秒）</span>
            <input v-model.number="draft.realtime.playback_interval_ms" type="number" min="1" />
          </label>
          <label>
            <span>实况统计窗口默认值（秒）</span>
            <input v-model.number="draft.realtime.stats_window_seconds_default" type="number" min="1" />
          </label>
          <label>
            <span>实况统计窗口最小值（秒）</span>
            <input v-model.number="draft.realtime.stats_window_seconds_min" type="number" min="1" />
          </label>
          <label>
            <span>实况统计窗口最大值（秒）</span>
            <input v-model.number="draft.realtime.stats_window_seconds_max" type="number" min="1" />
          </label>
          <label>
            <span>实况图表默认窗口（秒）</span>
            <input v-model.number="draft.realtime.chart_window_seconds_default" type="number" min="1" />
          </label>
          <div class="drawer-switches">
            <label><input v-model="draft.ui.default_show_actual" type="checkbox" /> 默认显示真实值</label>
            <label><input v-model="draft.ui.default_show_predicted" type="checkbox" /> 默认显示预测值</label>
            <label><input v-model="draft.ui.default_show_threshold" type="checkbox" /> 默认显示阈值</label>
            <label><input v-model="draft.ui.default_show_interval" type="checkbox" /> 默认显示区间带</label>
            <label><input v-model="draft.ui.default_show_quantiles" type="checkbox" /> 默认显示分位数</label>
            <label><input v-model="draft.ui.default_show_std" type="checkbox" /> 默认显示标准差</label>
          </div>
          <div class="drawer-actions">
            <button class="primary-button" type="submit">保存并重载</button>
          </div>
        </form>
      </aside>
    </div>
  </teleport>
</template>

<script setup lang="ts">
import { reactive, watch } from "vue";

import { DEFAULT_APP_CONFIG } from "@shared/contracts";
import { useAppStore } from "@/stores/appStore";

/** Clone helper used to keep the form draft detached from Pinia proxies. */
function clonePlain(value) {
  if (value === null || value === undefined) {
    return value;
  }
  return JSON.parse(JSON.stringify(value));
}

const store = useAppStore();
const draft = reactive(clonePlain(DEFAULT_APP_CONFIG));

// Refresh the form draft every time the drawer opens so edits start from persisted state.
watch(
  () => store.settingsOpen,
  (isOpen) => {
    if (isOpen && store.config) {
      Object.assign(draft, clonePlain(store.config));
    }
  },
  { immediate: true },
);

/** Persist the settings form and then close the drawer. */
async function handleSave() {
  await store.saveConfigDraft(clonePlain(draft));
  store.closeSettings();
}
</script>
