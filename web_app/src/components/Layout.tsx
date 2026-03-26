import { useState } from "react";
import Sidebar from "./Sidebar";
import MapView from "./MapView";
import StatusBar from "./StatusBar";

export default function Layout() {
  const [sidebarOpen, setSidebarOpen] = useState(true);

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <header className="flex items-center h-11 px-4 bg-surface-900 border-b border-surface-700 shrink-0">
        <button
          onClick={() => setSidebarOpen((v) => !v)}
          className="mr-3 p-1 rounded hover:bg-surface-700 text-surface-300 transition-colors"
          title="Toggle sidebar"
        >
          <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
            <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 6h16M4 12h16M4 18h16" />
          </svg>
        </button>
        <h1 className="text-sm font-semibold text-surface-200 tracking-wide select-none">
          Road Detection - RGB Orthophoto
        </h1>
        <div className="flex-1" />
      </header>

      {/* Body */}
      <div className="flex flex-1 overflow-hidden">
        {sidebarOpen && (
          <aside className="w-80 shrink-0 bg-surface-900 border-r border-surface-700 overflow-y-auto">
            <Sidebar />
          </aside>
        )}
        <main className="flex-1 relative">
          <MapView />
        </main>
      </div>

      {/* Status bar */}
      <StatusBar />
    </div>
  );
}
