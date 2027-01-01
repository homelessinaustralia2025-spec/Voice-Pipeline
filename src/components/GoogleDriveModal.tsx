import {
  CheckCircle2,
  ExternalLink,
  FolderUp,
  LogOut,
  X,
} from 'lucide-react';
import { useEffect, useState } from 'react';
import type { User } from 'firebase/auth';
import {
  DriveAuthError,
  initDriveAuth,
  signInWithGoogleForDrive,
  signOutFromDrive,
  uploadProjectToGoogleDrive,
  type DriveUploadResult,
} from '../lib/googleDrive';
import type { PipelineConfig } from '../lib/pipelineConfig';
import { PROJECT_FILES } from '../lib/rawFiles';

interface GoogleDriveModalProps {
  open: boolean;
  onClose: () => void;
  config: PipelineConfig;
}

export function GoogleDriveModal({ open, onClose, config }: GoogleDriveModalProps) {
  const [isCheckingAuth, setIsCheckingAuth] = useState(true);
  const [user, setUser] = useState<User | null>(null);
  const [accessToken, setAccessToken] = useState<string | null>(null);
  const [isSigningIn, setIsSigningIn] = useState(false);
  const [authNotice, setAuthNotice] = useState<string | null>(null);

  const [folderName, setFolderName] = useState(
    `local-voice-pipeline-${config.sttModel}-${config.voice}`,
  );
  const [includeZip, setIncludeZip] = useState(true);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [progress, setProgress] = useState<{
    completed: number;
    total: number;
    currentName: string;
  } | null>(null);
  const [result, setResult] = useState<DriveUploadResult | null>(null);

  useEffect(() => {
    const unsubscribe = initDriveAuth(
      (signedInUser, token) => {
        setUser(signedInUser);
        setAccessToken(token);
        setIsCheckingAuth(false);
      },
      () => {
        setUser(null);
        setAccessToken(null);
        setIsCheckingAuth(false);
      },
    );
    return unsubscribe;
  }, []);

  useEffect(() => {
    if (!open) return;
    setFolderName(`local-voice-pipeline-${config.sttModel}-${config.voice}`);
    setUploadError(null);
  }, [open, config.sttModel, config.voice]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && !isUploading) onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, isUploading, onClose]);

  if (!open) return null;

  const handleSignIn = async () => {
    setIsSigningIn(true);
    setAuthNotice(null);
    setUploadError(null);
    try {
      const signed = await signInWithGoogleForDrive();
      setUser(signed.user);
      setAccessToken(signed.accessToken);
    } catch {
      setAuthNotice('Sign-in was cancelled or blocked. Please allow pop-ups and try again.');
    } finally {
      setIsSigningIn(false);
    }
  };

  const handleSignOut = async () => {
    await signOutFromDrive();
    setUser(null);
    setAccessToken(null);
    setResult(null);
    setProgress(null);
    setUploadError(null);
  };

  const handleUpload = async () => {
    if (!accessToken) {
      setAuthNotice('Please sign in with Google to save files to Drive.');
      return;
    }

    setIsUploading(true);
    setUploadError(null);
    setResult(null);
    setProgress({ completed: 0, total: PROJECT_FILES.length + (includeZip ? 1 : 0), currentName: 'Starting...' });

    try {
      const uploaded = await uploadProjectToGoogleDrive({
        accessToken,
        config,
        folderName,
        includeZip,
        onProgress: setProgress,
      });
      setResult(uploaded);
    } catch (err) {
      if (err instanceof DriveAuthError) {
        setAccessToken(null);
        setAuthNotice(err.message);
      } else {
        setUploadError(
          err instanceof Error ? err.message : 'Upload failed. Please try again.',
        );
      }
    } finally {
      setIsUploading(false);
    }
  };

  const pct = progress && progress.total > 0
    ? Math.round((progress.completed / progress.total) * 100)
    : 0;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-[#111827]/45 backdrop-blur-[1px]"
      role="dialog"
      aria-modal="true"
      aria-labelledby="drive-modal-title"
      onClick={() => {
        if (!isUploading) onClose();
      }}
    >
      <div
        className="w-full max-w-lg bg-white border border-[#E2E6EC] rounded-xl shadow-xl overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-5 py-4 border-b border-[#E2E6EC] flex items-center justify-between gap-4">
          <div className="flex items-center gap-2.5">
            <FolderUp className="w-4 h-4 text-[#1D4ED8]" aria-hidden="true" />
            <h2 id="drive-modal-title" className="text-base font-semibold text-[#111827]">
              Save to Google Drive
            </h2>
          </div>
          <button
            type="button"
            disabled={isUploading}
            onClick={onClose}
            aria-label="Close modal"
            className="p-1 text-[#6B7280] hover:text-[#111827] disabled:opacity-40 cursor-pointer"
          >
            <X className="w-4 h-4" aria-hidden="true" />
          </button>
        </div>

        <div className="p-5 space-y-5">
          {isCheckingAuth ? (
            <p className="text-sm text-[#4B5563] py-6 text-center">Checking Google account…</p>
          ) : !user || !accessToken ? (
            <div className="space-y-4">
              <p className="text-sm text-[#4B5563] leading-relaxed">
                Sign in with whichever Google account you prefer to create a new folder in your Google Drive containing all {PROJECT_FILES.length} configured Python project files{includeZip ? ' and the zip archive' : ''}. This only accesses files created by this app.
              </p>

              {authNotice && (
                <p role="alert" className="text-xs text-[#B91C1C]">
                  {authNotice}
                </p>
              )}

              <div className="flex justify-center pt-2">
                <button
                  type="button"
                  disabled={isSigningIn}
                  onClick={handleSignIn}
                  className="inline-flex items-center gap-3 px-5 py-2.5 text-sm font-medium text-[#1F1F1F] bg-white border border-[#747775] hover:bg-[#F7F8FA] disabled:opacity-60 rounded-full transition-colors cursor-pointer"
                >
                  <svg
                    version="1.1"
                    xmlns="http://www.w3.org/2000/svg"
                    viewBox="0 0 48 48"
                    className="w-4 h-4 shrink-0"
                    aria-hidden="true"
                  >
                    <path fill="#EA4335" d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z" />
                    <path fill="#4285F4" d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z" />
                    <path fill="#FBBC05" d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z" />
                    <path fill="#34A853" d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z" />
                    <path fill="none" d="M0 0h48v48H0z" />
                  </svg>
                  <span>{isSigningIn ? 'Signing in…' : 'Sign in with Google'}</span>
                </button>
              </div>
            </div>
          ) : result ? (
            <div className="space-y-4">
              <div className="flex items-start gap-3">
                <CheckCircle2 className="w-5 h-5 text-[#0F766E] shrink-0 mt-0.5" aria-hidden="true" />
                <div className="space-y-1">
                  <p className="text-sm font-semibold text-[#111827]">
                    Saved {result.files.length} files to Google Drive
                  </p>
                  <p className="text-xs text-[#4B5563]">
                    Folder: <span className="font-mono text-[#111827]">{result.folderName}</span>
                  </p>
                </div>
              </div>

              <div className="bg-[#F7F8FA] border border-[#E2E6EC] rounded-lg p-3 max-h-44 overflow-y-auto space-y-1 text-xs font-mono text-[#374151]">
                {result.files.map((file) => (
                  <div key={file.id} className="flex items-center justify-between gap-2">
                    <span className="truncate">{file.path}</span>
                    {file.webViewLink && (
                      <a
                        href={file.webViewLink}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-[#1D4ED8] hover:underline shrink-0"
                      >
                        Open
                      </a>
                    )}
                  </div>
                ))}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                <a
                  href={result.folderUrl}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-[#1D4ED8] hover:bg-[#1E40AF] rounded-lg"
                >
                  <span>Open folder in Google Drive</span>
                  <ExternalLink className="w-3.5 h-3.5" aria-hidden="true" />
                </a>
                <button
                  type="button"
                  onClick={() => {
                    setResult(null);
                    setProgress(null);
                  }}
                  className="text-xs text-[#4B5563] hover:text-[#111827] cursor-pointer"
                >
                  Upload another copy
                </button>
              </div>
            </div>
          ) : (
            <div className="space-y-4">
              <div className="flex items-center justify-between gap-3 text-xs border-b border-[#E2E6EC] pb-3">
                <div className="min-w-0">
                  <p className="text-[#6B7280]">Connected account</p>
                  <p className="font-medium text-[#111827] truncate">{user.email ?? user.displayName ?? 'Google user'}</p>
                </div>
                <button
                  type="button"
                  disabled={isUploading}
                  onClick={handleSignOut}
                  className="inline-flex items-center gap-1.5 text-[#4B5563] hover:text-[#111827] disabled:opacity-40 shrink-0 cursor-pointer"
                >
                  <LogOut className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Switch account</span>
                </button>
              </div>

              <div className="space-y-1.5">
                <label htmlFor="drive-folder-name" className="block text-xs font-medium text-[#374151]">
                  New folder name in Google Drive
                </label>
                <input
                  id="drive-folder-name"
                  type="text"
                  disabled={isUploading}
                  value={folderName}
                  onChange={(e) => setFolderName(e.target.value)}
                  className="w-full h-9 px-3 text-xs font-mono bg-[#F7F8FA] border border-[#CBD2DC] rounded-lg text-[#111827] focus:bg-white focus:border-[#1D4ED8]"
                />
              </div>

              <label className="inline-flex items-center gap-2 text-xs text-[#374151] cursor-pointer select-none">
                <input
                  type="checkbox"
                  disabled={isUploading}
                  checked={includeZip}
                  onChange={(e) => setIncludeZip(e.target.checked)}
                  className="w-3.5 h-3.5 rounded accent-[#1D4ED8]"
                />
                <span>Also include the configured .zip archive</span>
              </label>

              <div className="bg-[#F7F8FA] border border-[#E2E6EC] rounded-lg p-3 space-y-1">
                <p className="text-[11px] font-medium text-[#6B7280] tabular-nums">
                  {PROJECT_FILES.length} project files{includeZip ? ' + 1 zip bundle' : ''} will be uploaded
                </p>
                <p className="text-[11px] font-mono text-[#374151] leading-relaxed">
                  {PROJECT_FILES.map((f) => f.path).join(' · ')}
                </p>
              </div>

              {progress && isUploading && (
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-xs text-[#4B5563] tabular-nums">
                    <span className="truncate">{progress.currentName}</span>
                    <span className="font-mono shrink-0">{pct}%</span>
                  </div>
                  <div className="h-2 bg-[#F1F4F8] rounded-full overflow-hidden">
                    <div
                      className="h-full bg-[#1D4ED8] rounded-full transition-all"
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              )}

              {uploadError && (
                <p role="alert" className="text-xs text-[#B91C1C]">
                  {uploadError}
                </p>
              )}

              <div className="flex items-center justify-end gap-2.5 pt-1">
                <button
                  type="button"
                  disabled={isUploading}
                  onClick={onClose}
                  className="px-4 py-2 text-xs font-medium text-[#374151] bg-white border border-[#CBD2DC] hover:bg-[#F1F4F8] disabled:opacity-40 rounded-lg cursor-pointer"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={isUploading}
                  onClick={handleUpload}
                  className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-white bg-[#1D4ED8] hover:bg-[#1E40AF] disabled:opacity-60 rounded-lg cursor-pointer"
                >
                  <FolderUp className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>{isUploading ? 'Uploading…' : 'Upload to Google Drive'}</span>
                </button>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
