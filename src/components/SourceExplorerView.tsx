import { Download, Search, X } from 'lucide-react';
import { useMemo, useState } from 'react';
import {
  formatBytes,
  isDefaultConfig,
  type PipelineConfig,
} from '../lib/pipelineConfig';
import { tokenizeDocument, type TokenType } from '../lib/pythonTokenizer';
import { getResolvedProjectFiles } from '../lib/rawFiles';
import { downloadSingleFile } from '../lib/zipBuilder';
import { CopyButton } from './CopyButton';

interface SourceExplorerViewProps {
  config: PipelineConfig;
  selectedPath: string;
  onSelectPath: (path: string) => void;
}

const TOKEN_CLASSES: Record<TokenType, string> = {
  plain: 'text-[#1F2937]',
  comment: 'text-[#6B7280] italic',
  string: 'text-[#15803D]',
  keyword: 'text-[#1D4ED8] font-medium',
  number: 'text-[#B45309]',
  decorator: 'text-[#7C3AED]',
  heading: 'text-[#111827] font-semibold',
};

export function SourceExplorerView({
  config,
  selectedPath,
  onSelectPath,
}: SourceExplorerViewProps) {
  const [query, setQuery] = useState('');
  const files = useMemo(() => getResolvedProjectFiles(config), [config]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return files;
    return files.filter(
      (f) =>
        f.path.toLowerCase().includes(q) ||
        f.part.toLowerCase().includes(q) ||
        f.role.toLowerCase().includes(q),
    );
  }, [files, query]);

  const activeFile = files.find((f) => f.path === selectedPath) ?? files[0];
  const tokenizedLines = useMemo(
    () => tokenizeDocument(activeFile.content, activeFile.language),
    [activeFile.content, activeFile.language],
  );
  const byteSize = useMemo(
    () => new Blob([activeFile.content]).size,
    [activeFile.content],
  );
  const customized = activeFile.configurable && !isDefaultConfig(config);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div className="space-y-1">
          <h1 className="text-2xl font-bold tracking-[-0.02em] text-[#111827]">
            Pipeline Source Files
          </h1>
          <p className="text-sm text-[#4B5563]">
            Browse, copy, or download individual files directly from the local Python package.
          </p>
        </div>
        {customized && (
          <p className="text-xs font-medium text-[#1D4ED8]">
            Custom defaults applied ({config.sttModel} · {config.voice} · {config.speed.toFixed(1)}x)
          </p>
        )}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* File List Sidebar */}
        <aside className="lg:col-span-3 bg-white border border-[#E2E6EC] rounded-xl overflow-hidden">
          <div className="p-3 border-b border-[#E2E6EC]">
            <label htmlFor="file-search" className="sr-only">
              Filter project files
            </label>
            <div className="relative flex items-center">
              <Search className="w-3.5 h-3.5 text-[#6B7280] absolute left-3 pointer-events-none" aria-hidden="true" />
              <input
                id="file-search"
                type="search"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Filter files..."
                className="w-full h-9 pl-8 pr-8 text-xs bg-[#F7F8FA] border border-[#E2E6EC] rounded-md text-[#111827] placeholder:text-[#6B7280] focus:bg-white focus:border-[#1D4ED8]"
              />
              {query && (
                <button
                  type="button"
                  onClick={() => setQuery('')}
                  aria-label="Clear file filter"
                  className="absolute right-2 p-1 text-[#6B7280] hover:text-[#111827] cursor-pointer"
                >
                  <X className="w-3.5 h-3.5" aria-hidden="true" />
                </button>
              )}
            </div>
          </div>

          {filtered.length === 0 ? (
            <div className="p-5 text-center space-y-2">
              <p className="text-xs font-medium text-[#374151]">No matching files</p>
              <button
                type="button"
                onClick={() => setQuery('')}
                className="text-xs font-medium text-[#1D4ED8] hover:text-[#1E40AF] cursor-pointer"
              >
                Show all files
              </button>
            </div>
          ) : (
            <nav aria-label="Project source files" className="divide-y divide-[#E2E6EC]">
              {filtered.map((file) => {
                const isSelected = file.path === activeFile.path;
                return (
                  <button
                    key={file.path}
                    type="button"
                    onClick={() => onSelectPath(file.path)}
                    aria-current={isSelected ? 'true' : undefined}
                    className={`w-full text-left px-4 py-3 transition-colors duration-100 cursor-pointer block ${
                      isSelected
                        ? 'bg-[#EFF6FF] text-[#1E3A8A]'
                        : 'bg-white text-[#111827] hover:bg-[#F7F8FA]'
                    }`}
                  >
                    <p className="font-mono text-xs font-medium truncate">{file.path}</p>
                    <p className={`text-[11px] mt-0.5 truncate ${isSelected ? 'text-[#1D4ED8]' : 'text-[#6B7280]'}`}>
                      {file.part}
                    </p>
                  </button>
                );
              })}
            </nav>
          )}
        </aside>

        {/* Code Viewer */}
        <section className="lg:col-span-9 bg-white border border-[#E2E6EC] rounded-xl overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-4 px-5 py-3.5 border-b border-[#E2E6EC]">
            <div className="min-w-0 space-y-0.5">
              <h2 className="font-mono text-sm font-semibold text-[#111827] truncate">
                {activeFile.path}
              </h2>
              <p className="text-xs text-[#6B7280] tabular-nums">
                {activeFile.language} · {tokenizedLines.length} lines · {formatBytes(byteSize)}
              </p>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <CopyButton
                text={activeFile.content}
                label="Copy File"
                copiedLabel="Copied File"
                ariaLabel={`Copy ${activeFile.path}`}
              />
              <button
                type="button"
                onClick={() => downloadSingleFile(activeFile.path, activeFile.content)}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-[#374151] bg-white border border-[#E2E6EC] hover:bg-[#F1F4F8] hover:text-[#111827] rounded-md transition-colors duration-150 whitespace-nowrap shrink-0 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Download</span>
              </button>
            </div>
          </div>

          <div className="overflow-x-auto bg-[#FAFBFC] max-h-[640px] overflow-y-auto">
            <pre className="p-0 m-0 font-mono text-[12.5px] leading-[1.6] text-[#1F2937]">
              <code>
                {tokenizedLines.map((tokens, index) => (
                  <div key={index} className="flex hover:bg-[#F1F4F8]/70 px-4">
                    <span
                      aria-hidden="true"
                      className="w-10 shrink-0 pr-4 text-right select-none text-[#94A3B8] tabular-nums"
                    >
                      {index + 1}
                    </span>
                    <span className="whitespace-pre">
                      {tokens.length === 0 ? ' ' : tokens.map((tok, tIdx) => (
                        <span key={tIdx} className={TOKEN_CLASSES[tok.type]}>
                          {tok.text}
                        </span>
                      ))}
                    </span>
                  </div>
                ))}
              </code>
            </pre>
          </div>
        </section>
      </div>
    </div>
  );
}
