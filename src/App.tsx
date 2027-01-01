/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { Download, FolderUp } from 'lucide-react';
import { useEffect, useState } from 'react';
import { BrowserDashboardView } from './components/BrowserDashboardView';
import { DryRunView } from './components/DryRunView';
import { GoogleDriveModal } from './components/GoogleDriveModal';
import { OverviewView } from './components/OverviewView';
import { SetupGuideView } from './components/SetupGuideView';
import { SourceExplorerView } from './components/SourceExplorerView';
import { VoiceCallView } from './components/VoiceCallView';
import {
  DEFAULT_CONFIG,
  type DryRunTurn,
  type PipelineConfig,
} from './lib/pipelineConfig';
import { downloadPipelineZip } from './lib/zipBuilder';

type NavTab = 'overview' | 'call' | 'browser' | 'source' | 'dryrun' | 'setup';

const STORAGE_CONFIG_KEY = 'lvp_config_v1';
const STORAGE_HISTORY_KEY = 'lvp_history_v1';

const NAV_ITEMS: Array<{ id: NavTab; label: string }> = [
  { id: 'overview', label: 'Overview' },
  { id: 'call', label: 'Voice Call' },
  { id: 'browser', label: 'Browser' },
  { id: 'source', label: 'Source Files' },
  { id: 'dryrun', label: 'Dry Run' },
  { id: 'setup', label: 'Setup Guide' },
];

function loadSavedConfig(): PipelineConfig {
  try {
    const raw = localStorage.getItem(STORAGE_CONFIG_KEY);
    if (!raw) return DEFAULT_CONFIG;
    return { ...DEFAULT_CONFIG, ...JSON.parse(raw) };
  } catch {
    return DEFAULT_CONFIG;
  }
}

function loadSavedHistory(): DryRunTurn[] {
  try {
    const raw = localStorage.getItem(STORAGE_HISTORY_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('overview');
  const [config, setConfig] = useState<PipelineConfig>(loadSavedConfig);
  const [selectedFile, setSelectedFile] = useState<string>('voice_bridge.py');
  const [history, setHistory] = useState<DryRunTurn[]>(loadSavedHistory);
  const [zipStatus, setZipStatus] = useState<'idle' | 'building' | 'done' | 'error'>('idle');
  const [driveModalOpen, setDriveModalOpen] = useState(false);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_CONFIG_KEY, JSON.stringify(config));
    } catch {
      // Ignore storage quota errors in private browsing.
    }
  }, [config]);

  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_HISTORY_KEY, JSON.stringify(history));
    } catch {
      // Ignore storage quota errors in private browsing.
    }
  }, [history]);

  const handleDownloadZip = async () => {
    setZipStatus('building');
    try {
      await downloadPipelineZip(config);
      setZipStatus('done');
      window.setTimeout(() => setZipStatus('idle'), 2400);
    } catch {
      setZipStatus('error');
      window.setTimeout(() => setZipStatus('idle'), 2600);
    }
  };

  const handleOpenFile = (path: string) => {
    setSelectedFile(path);
    setActiveTab('source');
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleNavigateTab = (tab: NavTab) => {
    setActiveTab(tab);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleAddTurn = (turn: DryRunTurn) => {
    setHistory((prev) => [turn, ...prev].slice(0, 20));
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#F7F8FA] text-[#111827]">
      {/* Top Bar Contract: 3 zones separated by gap-8 */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-sm border-b border-[#E2E6EC]">
        <div className="max-w-[1280px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-8">
          {/* Zone 1: Single-line brand wordmark */}
          <button
            type="button"
            onClick={() => handleNavigateTab('overview')}
            className="font-display text-lg font-bold tracking-[-0.02em] text-[#111827] whitespace-nowrap shrink-0 cursor-pointer"
          >
            Local Voice Pipeline
          </button>

          {/* Zone 2: 5 concise single-line nav links (desktop) */}
          <nav aria-label="Primary" className="hidden md:flex items-center gap-7">
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNavigateTab(item.id)}
                  aria-current={active ? 'page' : undefined}
                  className={`py-1 text-sm font-medium border-b-2 transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer ${
                    active
                      ? 'text-[#1D4ED8] border-[#1D4ED8]'
                      : 'text-[#4B5563] border-transparent hover:text-[#111827]'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: Save to Drive + Download Zip */}
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setDriveModalOpen(true)}
              aria-label="Save to Google Drive"
              className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium text-[#111827] bg-white border border-[#CBD2DC] hover:bg-[#F1F4F8] rounded-lg transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <FolderUp className="w-3.5 h-3.5 text-[#1D4ED8]" aria-hidden="true" />
              <span className="hidden sm:inline">Save to Drive</span>
            </button>
            <button
              type="button"
              onClick={handleDownloadZip}
              disabled={zipStatus === 'building'}
              className="inline-flex items-center gap-2 px-3.5 sm:px-4 py-2 text-xs font-medium text-white bg-[#1D4ED8] hover:bg-[#1E40AF] disabled:opacity-60 rounded-lg transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span>
                {zipStatus === 'building'
                  ? 'Packing...'
                  : zipStatus === 'done'
                    ? 'Downloaded'
                    : zipStatus === 'error'
                      ? 'Retry Zip'
                      : 'Download Zip'}
              </span>
            </button>
          </div>
        </div>
      </header>

      {/* Non-sticky mobile tab bar so sticky header stays well below 15% of viewport */}
      <nav
        aria-label="Mobile sections"
        className="md:hidden border-b border-[#E2E6EC] bg-white overflow-x-auto"
      >
        <div className="flex items-center gap-1 px-4 py-2 min-w-max">
          {NAV_ITEMS.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleNavigateTab(item.id)}
                aria-current={active ? 'page' : undefined}
                className={`px-3 py-1.5 text-xs font-medium rounded-md whitespace-nowrap shrink-0 cursor-pointer ${
                  active
                    ? 'bg-[#EFF6FF] text-[#1D4ED8]'
                    : 'text-[#4B5563] hover:text-[#111827]'
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </nav>

      {/* Main Content */}
      <main className="flex-1 w-full max-w-[1280px] mx-auto px-4 sm:px-6 py-8 sm:py-10">
        {activeTab === 'overview' && (
          <OverviewView
            config={config}
            onChangeConfig={setConfig}
            onOpenFile={handleOpenFile}
            onNavigateTab={handleNavigateTab}
          />
        )}
        {activeTab === 'call' && (
          <VoiceCallView
            config={config}
            onChangeConfig={setConfig}
            onOpenFile={handleOpenFile}
          />
        )}
        {activeTab === 'browser' && (
          <BrowserDashboardView
            config={config}
            onChangeConfig={setConfig}
            onOpenFile={handleOpenFile}
          />
        )}
        {activeTab === 'source' && (
          <SourceExplorerView
            config={config}
            selectedPath={selectedFile}
            onSelectPath={setSelectedFile}
          />
        )}
        {activeTab === 'dryrun' && (
          <DryRunView
            config={config}
            history={history}
            onAddTurn={handleAddTurn}
            onClearHistory={() => setHistory([])}
            onChangePersona={(persona) => setConfig((prev) => ({ ...prev, persona }))}
          />
        )}
        {activeTab === 'setup' && (
          <SetupGuideView
            config={config}
            onSelectVoice={(voice) => setConfig((prev) => ({ ...prev, voice }))}
          />
        )}
      </main>

      {/* Quiet minimal footer */}
      <footer className="border-t border-[#E2E6EC] bg-white">
        <div className="max-w-[1280px] mx-auto px-4 sm:px-6 py-5 flex flex-wrap items-center justify-between gap-4 text-xs text-[#6B7280]">
          <span>Local Voice Pipeline · faster-whisper + Kokoro-82M</span>
          <span>100% offline Python project · Apache-2.0</span>
        </div>
      </footer>

      <GoogleDriveModal
        open={driveModalOpen}
        onClose={() => setDriveModalOpen(false)}
        config={config}
      />
    </div>
  );
}
