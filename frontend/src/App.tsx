import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { ProtectedRoute, PublicOnlyRoute } from "./components/auth/RouteGuards";
import { DashboardShell } from "./components/layout/DashboardShell";
import { ApiKeys } from "./pages/ApiKeys";
import { Login } from "./pages/Login";
import { Overview } from "./pages/Overview";
import { Register } from "./pages/Register";

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<PublicOnlyRoute />}>
          <Route path="/login" element={<Login />} />
          <Route path="/register" element={<Register />} />
        </Route>

        <Route element={<ProtectedRoute />}>
          <Route
            path="/"
            element={
              <DashboardShell
                activeSection="overview"
                title="Overview"
                subtitle="Live request routing, cache efficiency & cost savings"
              >
                <Overview />
              </DashboardShell>
            }
          />
          <Route
            path="/keys"
            element={
              <DashboardShell
                activeSection="keys"
                title="API Keys"
                subtitle="Manage programmatic access keys"
              >
                <ApiKeys />
              </DashboardShell>
            }
          />
        </Route>

        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
