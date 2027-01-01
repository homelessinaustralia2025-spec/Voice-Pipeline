import JSZip from 'jszip';
import type { PipelineConfig } from './pipelineConfig';
import { getResolvedProjectFiles } from './rawFiles';

export async function buildPipelineZipBlob(
  config: PipelineConfig,
): Promise<{ blob: Blob; filename: string; fileCount: number }> {
  const zip = new JSZip();
  const folder = zip.folder('local-voice-pipeline');
  if (!folder) {
    throw new Error('Could not initialize zip archive folder.');
  }

  const files = getResolvedProjectFiles(config);
  for (const file of files) {
    folder.file(file.path, file.content);
  }

  const blob = await zip.generateAsync({ type: 'blob' });
  const filename = `local-voice-pipeline-${config.sttModel}-${config.voice}.zip`;
  return { blob, filename, fileCount: files.length };
}

export async function downloadPipelineZip(config: PipelineConfig): Promise<number> {
  const { blob, filename, fileCount } = await buildPipelineZipBlob(config);
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
  return fileCount;
}

export function downloadSingleFile(filename: string, content: string): void {
  const baseName = filename.split('/').pop() ?? filename;
  const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = baseName;
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  URL.revokeObjectURL(url);
}
