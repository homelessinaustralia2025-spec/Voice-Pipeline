import { getApp, getApps, initializeApp } from 'firebase/app';
import {
  GoogleAuthProvider,
  getAuth,
  onAuthStateChanged,
  signInWithPopup,
  type User,
} from 'firebase/auth';
import firebaseConfig from '../../firebase-applet-config.json';
import type { PipelineConfig } from './pipelineConfig';
import { getResolvedProjectFiles } from './rawFiles';
import { buildPipelineZipBlob } from './zipBuilder';

export const SCOPES = ['https://www.googleapis.com/auth/drive.file'];

const app = getApps().length > 0 ? getApp() : initializeApp(firebaseConfig);
const auth = getAuth(app);

const provider = new GoogleAuthProvider();
for (const scope of SCOPES) {
  provider.addScope(scope);
}
provider.setCustomParameters({ prompt: 'select_account' });

let isSigningIn = false;
// Keep OAuth access token strictly in memory (never localStorage or sessionStorage).
let cachedAccessToken: string | null = null;

export class DriveAuthError extends Error {
  constructor(message = 'Your Google Drive session expired. Please sign in again.') {
    super(message);
    this.name = 'DriveAuthError';
  }
}

export interface UploadedDriveFile {
  id: string;
  name: string;
  path: string;
  webViewLink?: string;
}

export interface DriveUploadResult {
  folderId: string;
  folderName: string;
  folderUrl: string;
  files: UploadedDriveFile[];
}

export function initDriveAuth(
  onAuthSuccess?: (user: User, token: string) => void,
  onAuthFailure?: () => void,
): () => void {
  return onAuthStateChanged(auth, (user: User | null) => {
    if (user && cachedAccessToken) {
      onAuthSuccess?.(user, cachedAccessToken);
      return;
    }
    if (!isSigningIn) {
      cachedAccessToken = null;
      onAuthFailure?.();
    }
  });
}

export async function signInWithGoogleForDrive(): Promise<{
  user: User;
  accessToken: string;
}> {
  try {
    isSigningIn = true;
    const result = await signInWithPopup(auth, provider);
    const credential = GoogleAuthProvider.credentialFromResult(result);
    if (!credential?.accessToken) {
      throw new DriveAuthError('Could not obtain a Google Drive access token. Please try again.');
    }
    cachedAccessToken = credential.accessToken;
    return { user: result.user, accessToken: cachedAccessToken };
  } finally {
    isSigningIn = false;
  }
}

export function getCachedDriveToken(): string | null {
  return cachedAccessToken;
}

export async function signOutFromDrive(): Promise<void> {
  await auth.signOut();
  cachedAccessToken = null;
}

function getMimeTypeForFile(path: string): string {
  if (path.endsWith('.py')) return 'text/x-python';
  if (path.endsWith('.md')) return 'text/markdown';
  if (path.endsWith('.zip')) return 'application/zip';
  return 'text/plain';
}

async function createDriveFolder(
  accessToken: string,
  name: string,
  parentId?: string,
): Promise<{ id: string; name: string; webViewLink?: string }> {
  const metadata: Record<string, unknown> = {
    name,
    mimeType: 'application/vnd.google-apps.folder',
  };
  if (parentId) {
    metadata.parents = [parentId];
  }

  const res = await fetch(
    'https://www.googleapis.com/drive/v3/files?fields=id,name,webViewLink',
    {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${accessToken}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify(metadata),
    },
  );

  if (res.status === 401 || res.status === 403) {
    cachedAccessToken = null;
    throw new DriveAuthError(
      res.status === 401
        ? 'Your Google sign-in expired. Please sign in again to upload to Drive.'
        : 'Permission to save files to Google Drive was denied.',
    );
  }
  if (!res.ok) {
    const body = await res.text().catch(() => '');
    throw new Error(`Failed to create Google Drive folder (${res.status}). ${body.slice(0, 140)}`);
  }
  return res.json();
}

async function uploadMultipartFile(
  accessToken: string,
  name: string,
  content: Blob,
  mimeType: string,
  parentId: string,
): Promise<{ id: string; name: string; webViewLink?: string }> {
  const boundary = `lvp_${Date.now()}_${Math.random().toString(36).slice(2, 10)}`;
  const metadata = {
    name,
    parents: [parentId],
  };

  const body = new Blob(
    [
      `--${boundary}\r\n`,
      'Content-Type: application/json; charset=UTF-8\r\n\r\n',
      JSON.stringify(metadata),
      `\r\n--${boundary}\r\n`,
      `Content-Type: ${mimeType}\r\n\r\n`,
      content,
      `\r\n--${boundary}--`,
    ],
    { type: `multipart/related; boundary=${boundary}` },
  );

  const res = await fetch(
    'https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id,name,webViewLink',
    {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${accessToken}`,
      },
      body,
    },
  );

  if (res.status === 401 || res.status === 403) {
    cachedAccessToken = null;
    throw new DriveAuthError(
      res.status === 401
        ? 'Your Google sign-in expired during upload. Please sign in again.'
        : 'Permission denied while uploading files to Google Drive.',
    );
  }
  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    throw new Error(`Failed to upload ${name} (${res.status}). ${errText.slice(0, 140)}`);
  }
  return res.json();
}

export async function uploadProjectToGoogleDrive(options: {
  accessToken: string;
  config: PipelineConfig;
  folderName: string;
  includeZip: boolean;
  onProgress?: (status: { completed: number; total: number; currentName: string }) => void;
}): Promise<DriveUploadResult> {
  const { accessToken, config, includeZip, onProgress } = options;
  const safeFolderName = options.folderName.trim() || 'local-voice-pipeline';

  const projectFiles = getResolvedProjectFiles(config);
  const totalUploads = projectFiles.length + (includeZip ? 1 : 0);

  onProgress?.({ completed: 0, total: totalUploads, currentName: `Creating "${safeFolderName}" folder...` });
  const rootFolder = await createDriveFolder(accessToken, safeFolderName);

  const subfolderCache = new Map<string, string>();
  const uploaded: UploadedDriveFile[] = [];

  for (let i = 0; i < projectFiles.length; i += 1) {
    const file = projectFiles[i];
    const parts = file.path.split('/');
    const fileName = parts.pop() ?? file.path;
    let parentId = rootFolder.id;

    if (parts.length > 0) {
      const folderKey = parts.join('/');
      const existing = subfolderCache.get(folderKey);
      if (existing) {
        parentId = existing;
      } else {
        let cursorParent = rootFolder.id;
        for (const segment of parts) {
          const created = await createDriveFolder(accessToken, segment, cursorParent);
          cursorParent = created.id;
        }
        subfolderCache.set(folderKey, cursorParent);
        parentId = cursorParent;
      }
    }

    onProgress?.({ completed: i, total: totalUploads, currentName: file.path });
    const mimeType = getMimeTypeForFile(file.path);
    const blob = new Blob([file.content], { type: mimeType });
    const saved = await uploadMultipartFile(accessToken, fileName, blob, mimeType, parentId);
    uploaded.push({
      id: saved.id,
      name: saved.name,
      path: file.path,
      webViewLink: saved.webViewLink,
    });
  }

  if (includeZip) {
    const { blob, filename } = await buildPipelineZipBlob(config);
    onProgress?.({
      completed: projectFiles.length,
      total: totalUploads,
      currentName: filename,
    });
    const savedZip = await uploadMultipartFile(
      accessToken,
      filename,
      blob,
      'application/zip',
      rootFolder.id,
    );
    uploaded.push({
      id: savedZip.id,
      name: savedZip.name,
      path: filename,
      webViewLink: savedZip.webViewLink,
    });
  }

  onProgress?.({ completed: totalUploads, total: totalUploads, currentName: 'Complete' });

  return {
    folderId: rootFolder.id,
    folderName: rootFolder.name,
    folderUrl: rootFolder.webViewLink ?? `https://drive.google.com/drive/folders/${rootFolder.id}`,
    files: uploaded,
  };
}
