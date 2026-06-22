import { createRouter, createWebHashHistory } from "vue-router";

import DashboardPage from "@/pages/DashboardPage.vue";
import DetailPage from "@/pages/DetailPage.vue";
import RealtimePage from "@/pages/RealtimePage.vue";

// Hash history avoids server rewrite requirements inside Electron.
export const router = createRouter({
  history: createWebHashHistory(),
  routes: [
    {
      path: "/",
      name: "dashboard",
      component: DashboardPage,
    },
    {
      path: "/detail",
      name: "detail",
      component: DetailPage,
    },
    {
      path: "/realtime",
      name: "realtime",
      component: RealtimePage,
    },
  ],
});
