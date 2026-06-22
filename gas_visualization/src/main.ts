import { createApp } from "vue";
import { createPinia } from "pinia";

import App from "./App.vue";
import { router } from "./router";
import { useAppStore } from "./stores/appStore";
import "./styles.css";

// Mount first so initialization failures are rendered instead of leaving a blank window.
const app = createApp(App);
const pinia = createPinia();

app.use(pinia);
app.use(router);

/**
 * Bootstrap the renderer store after the Vue tree is mounted.
 * This keeps loading and error states visible even when initialization is slow.
 */
async function bootstrap() {
  const store = useAppStore(pinia);
  app.mount("#app");
  try {
    await store.initialize();
  } catch (error) {
    store.errorMessage = String(error);
    // Keep the app mounted so the user can see the failure state instead of a blank page.
    console.error("Application bootstrap failed.", error);
  }
}

bootstrap();
