<template>
  <div class="app-shell" :data-theme="store.config?.ui?.theme || 'green-light'">
    <div v-if="store.errorMessage" class="app-error">
      <h2>应用初始化失败</h2>
      <p>{{ store.errorMessage }}</p>
    </div>
    <div v-else-if="!store.initialized" class="app-loading">
      <div class="loading-card">
        <div class="loading-mark"></div>
        <h2>正在加载烟气数据平台</h2>
        <p>正在扫描本地实验结果并准备可视化上下文。</p>
      </div>
    </div>
    <template v-else>
      <router-view />
      <SettingsDrawer />
    </template>
  </div>
</template>

<script setup lang="ts">
import SettingsDrawer from "@/components/SettingsDrawer.vue";
import { useAppStore } from "@/stores/appStore";

// The root shell only switches between loading, error, and routed content.
const store = useAppStore();
</script>
