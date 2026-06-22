<template>
  <section class="card selector-card" :class="{ compact }">
    <div
      class="selector-grid"
      :class="{ 'has-inline-action': showRefreshButton }"
      :style="{ '--selector-columns': selectorColumnCount }"
    >
      <label>
        <span>锅炉</span>
        <select :value="store.selection.boilerId" @change="handleBoilerChange($event)">
          <option
            v-for="boiler in boilerOptions"
            :key="boiler.boiler_id"
            :value="boiler.boiler_id"
          >
            {{ boiler.boiler_name }}
          </option>
        </select>
      </label>
      <label>
        <span>实验名称</span>
        <select :value="store.selection.runPath" @change="handleRunChange($event)">
          <option
            v-for="run in runOptions"
            :key="run.runPath"
            :value="run.runPath"
          >
            {{ run.runName }}
          </option>
        </select>
      </label>
      <label>
        <span>Fold</span>
        <select :value="String(store.selection.fold)" @change="handleFoldChange($event)">
          <option
            v-for="fold in store.availableFoldOptions"
            :key="fold"
            :value="fold"
          >
            {{ fold }}
          </option>
        </select>
      </label>
      <label>
        <span>数据集</span>
        <select :value="store.selection.split" @change="handleSplitChange($event)">
          <option
            v-for="split in store.availableSplitOptions"
            :key="split"
            :value="split"
          >
            {{ split }}
          </option>
        </select>
      </label>
      <label v-if="showVariable">
        <span>变量</span>
        <select :value="store.selection.variable" @change="handleVariableChange($event)">
          <option
            v-for="item in store.currentBundle?.variables?.ordered || []"
            :key="item.fieldEn"
            :value="item.fieldEn"
          >
            {{ item.fieldCn }}
          </option>
        </select>
      </label>
      <div v-if="showRefreshButton" class="selector-action-cell">
        <button class="ghost-button selector-inline-button" type="button" @click="store.refreshRuns()">
          重新扫描
        </button>
      </div>
    </div>
    <div v-if="showActions" class="selector-actions selector-footer-actions">
      <button class="primary-button" type="button" @click="$emit('enter-detail')">
        进入详情页
      </button>
    </div>
  </section>
</template>

<script setup lang="ts">
import { computed } from "vue";

import { useAppStore } from "@/stores/appStore";

const props = defineProps({
  compact: {
    type: Boolean,
    default: false,
  },
  showActions: {
    type: Boolean,
    default: false,
  },
  showVariable: {
    type: Boolean,
    default: false,
  },
  showRefreshButton: {
    type: Boolean,
    default: false,
  },
});

defineEmits(["enter-detail"]);

const store = useAppStore();

const boilerOptions = computed(() => store.boilers?.boilers || []);
const runOptions = computed(() => store.runsForCurrentBoiler);
// Reserve one extra grid slot when the inline refresh action is visible.
const selectorColumnCount = computed(() => 4 + (props.showVariable ? 1 : 0));

/** Changing the boiler invalidates the current run selection, so runPath resets. */
async function handleBoilerChange(event) {
  await store.applyRunSelection({
    boilerId: event.target.value,
    runPath: "",
  });
}

/** Load a different experiment run under the current boiler. */
async function handleRunChange(event) {
  await store.applyRunSelection({
    runPath: event.target.value,
  });
}

/** Load a different fold from the currently selected run. */
async function handleFoldChange(event) {
  await store.applyRunSelection({
    fold: Number(event.target.value),
  });
}

/** Switch between train/test prediction artifacts. */
async function handleSplitChange(event) {
  await store.applyRunSelection({
    split: event.target.value,
  });
}

/** Variable changes only affect the renderer view, not the loaded bundle. */
function handleVariableChange(event) {
  store.setVariable(event.target.value);
}
</script>
