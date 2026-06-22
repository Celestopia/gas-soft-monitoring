<template>
  <section class="card chat-panel">
    <header class="chat-panel-header">
      <div>
        <h3>AI 数据分析</h3>
        <p>
          默认分析当前 split 的全部数据。如果问题中明确提到“当前可见时间段”，
          agent 会只统计当前可见窗口。
        </p>
      </div>
      <div class="chat-panel-actions">
        <label class="chat-scope-label">
          <span>统计范围</span>
          <select :value="store.agentScopePreference" @change="handleScopeChange($event)">
            <option value="split_all">当前 split 全部数据</option>
            <option value="visible_range">当前可见时间段</option>
          </select>
        </label>
        <button class="ghost-button" type="button" @click="store.resetAgentConversation(store.agentContextKey)">
          清空会话
        </button>
      </div>
    </header>

    <div class="chat-message-list">
      <div v-if="store.agentMessages.length === 0" class="chat-empty-state">
        <p>可以直接提问，例如：</p>
        <ul>
          <li>当前锅炉 NOx 浓度最大值是多少？</li>
          <li>NOx 超过环保阈值的采样点有多少？</li>
          <li>请给出当前锅炉运行数据的概括性分析。</li>
        </ul>
      </div>

      <article
        v-for="message in store.agentMessages"
        :key="message.id"
        class="chat-message"
        :class="[`chat-message-${message.role}`, { 'chat-message-error': message.isError }]"
      >
        <div class="chat-message-meta">
          <strong>{{ message.role === "user" ? "你" : "分析助手" }}</strong>
          <span v-if="message.scopeUsed && message.role === 'assistant'">
            范围：{{ message.scopeUsed === "visible_range" ? "当前可见时间段" : "当前 split 全部数据" }}
          </span>
        </div>
        <div class="chat-message-body">
          <p>{{ message.content }}</p>
        </div>

        <details
          v-if="message.role === 'assistant' && ((message.analysisSteps && message.analysisSteps.length > 0) || (message.toolTrace && message.toolTrace.length > 0))"
          class="chat-explain"
        >
          <summary>查看分析步骤</summary>
          <div v-if="message.analysisSteps && message.analysisSteps.length > 0" class="chat-explain-block">
            <h4>推理步骤</h4>
            <ol>
              <li v-for="step in message.analysisSteps" :key="step">{{ step }}</li>
            </ol>
          </div>
          <div v-if="message.toolTrace && message.toolTrace.length > 0" class="chat-explain-block">
            <h4>工具执行记录</h4>
            <ol>
              <li v-for="trace in message.toolTrace" :key="`${message.id}_${trace.step}`">
                <strong>{{ trace.tool }}</strong>
                <span v-if="trace.reason">：{{ trace.reason }}</span>
                <div class="chat-tool-summary">{{ trace.summary }}</div>
              </li>
            </ol>
          </div>
        </details>
      </article>

      <article v-if="store.agentIsLoading" class="chat-message chat-message-assistant chat-message-loading">
        <div class="chat-message-meta">
          <strong>分析助手</strong>
          <span>正在调用工具并生成回答</span>
        </div>
        <div class="chat-message-body">
          <p>正在分析，请稍候。</p>
        </div>
      </article>
    </div>

    <form class="chat-composer" @submit.prevent="submitQuestion">
      <textarea
        v-model="draft"
        class="chat-composer-input"
        rows="3"
        placeholder="输入想分析的问题，例如：当前可见时间段内 NOx 浓度最大值是多少？"
        :disabled="store.agentIsLoading"
        @keydown="handleTextareaKeydown"
      />
      <div class="chat-composer-actions">
        <span v-if="store.agentErrorMessage" class="chat-error-text">{{ store.agentErrorMessage }}</span>
        <button class="primary-button" type="submit" :disabled="store.agentIsLoading || !draft.trim()">
          发送问题
        </button>
      </div>
    </form>
  </section>
</template>

<script setup lang="ts">
import { ref } from "vue";

import { useAppStore } from "@/stores/appStore";

const store = useAppStore();
const draft = ref("");

/** Keep Enter for quick sending while preserving Shift+Enter for multiline text. */
function handleTextareaKeydown(event: KeyboardEvent) {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    void submitQuestion();
  }
}

/** Forward the user's preferred scope hint into the store. */
function handleScopeChange(event: Event) {
  store.setAgentScopePreference((event.target as HTMLSelectElement).value);
}

/** Submit one question to the agent and clear the input on success. */
async function submitQuestion() {
  const question = draft.value.trim();
  if (!question) {
    return;
  }
  draft.value = "";
  await store.askAgent(question);
}
</script>
