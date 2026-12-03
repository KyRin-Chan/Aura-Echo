export interface CropOffset {
  x: number;
  y: number;
}

export interface CropSourceRect {
  sx: number;
  sy: number;
  sSize: number;
}

export interface RenderCroppedImageOptions {
  viewportSize: number;
  zoom: number;
  offsetX: number;
  offsetY: number;
  outputSize?: number;
  mimeType?: string;
  fileName?: string;
}

export interface CroppedImageResult {
  file: File;
  previewUrl: string;
}

/**
 * Clamp pan offsets so the scaled image always covers the square crop viewport.
 */
export function clampCropOffset(
  offsetX: number,
  offsetY: number,
  naturalWidth: number,
  naturalHeight: number,
  viewportSize: number,
  zoom: number
): CropOffset {
  if (naturalWidth <= 0 || naturalHeight <= 0 || viewportSize <= 0 || zoom <= 0) {
    return { x: 0, y: 0 };
  }

  const baseScale = Math.max(viewportSize / naturalWidth, viewportSize / naturalHeight);
  const totalScale = baseScale * zoom;
  const dispW = naturalWidth * totalScale;
  const dispH = naturalHeight * totalScale;

  const maxX = Math.max(0, (dispW - viewportSize) / 2);
  const maxY = Math.max(0, (dispH - viewportSize) / 2);

  return {
    x: Math.min(maxX, Math.max(-maxX, offsetX)),
    y: Math.min(maxY, Math.max(-maxY, offsetY)),
  };
}

/**
 * Compute the square source rectangle in natural image pixel coordinates.
 */
export function computeSourceRect(
  naturalWidth: number,
  naturalHeight: number,
  viewportSize: number,
  zoom: number,
  offsetX: number,
  offsetY: number
): CropSourceRect {
  const baseScale = Math.max(viewportSize / naturalWidth, viewportSize / naturalHeight);
  const totalScale = baseScale * zoom;
  const dispW = naturalWidth * totalScale;
  const dispH = naturalHeight * totalScale;

  const clamped = clampCropOffset(offsetX, offsetY, naturalWidth, naturalHeight, viewportSize, zoom);
  const imgLeft = (viewportSize - dispW) / 2 + clamped.x;
  const imgTop = (viewportSize - dispH) / 2 + clamped.y;

  const sSize = Math.min(naturalWidth, naturalHeight, viewportSize / totalScale);
  const sx = Math.max(0, Math.min(naturalWidth - sSize, -imgLeft / totalScale));
  const sy = Math.max(0, Math.min(naturalHeight - sSize, -imgTop / totalScale));

  return { sx, sy, sSize };
}

function resolveOutputFormat(mimeType?: string, fileName?: string): { outMime: string; outName: string } {
  const normalizedMime = (mimeType || '').toLowerCase();
  const normalizedName = (fileName || '').toLowerCase();
  const isJpeg =
    normalizedMime === 'image/jpeg' ||
    normalizedMime === 'image/jpg' ||
    normalizedName.endsWith('.jpg') ||
    normalizedName.endsWith('.jpeg');

  if (isJpeg) {
    return { outMime: 'image/jpeg', outName: 'thumbnail.jpg' };
  }
  return { outMime: 'image/png', outName: 'thumbnail.png' };
}

/**
 * Render the cropped square region of an HTMLImageElement onto an offscreen canvas
 * and export it as a File along with a preview data URL.
 */
export async function renderCroppedImage(
  img: HTMLImageElement,
  options: RenderCroppedImageOptions
): Promise<CroppedImageResult> {
  const {
    viewportSize,
    zoom,
    offsetX,
    offsetY,
    outputSize = 512,
    mimeType,
    fileName,
  } = options;

  const naturalWidth = img.naturalWidth;
  const naturalHeight = img.naturalHeight;
  if (!naturalWidth || !naturalHeight) {
    throw new Error('Image has invalid dimensions');
  }

  const { sx, sy, sSize } = computeSourceRect(
    naturalWidth,
    naturalHeight,
    viewportSize,
    zoom,
    offsetX,
    offsetY
  );

  const canvas = document.createElement('canvas');
  canvas.width = outputSize;
  canvas.height = outputSize;

  const ctx = canvas.getContext('2d');
  if (!ctx) {
    throw new Error('Failed to create 2D canvas context');
  }

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = 'high';
  ctx.drawImage(img, sx, sy, sSize, sSize, 0, 0, outputSize, outputSize);

  const { outMime, outName } = resolveOutputFormat(mimeType, fileName);
  const quality = outMime === 'image/jpeg' ? 0.92 : undefined;

  const blob = await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (result) => {
        if (result) {
          resolve(result);
        } else {
          reject(new Error('Failed to export cropped image blob'));
        }
      },
      outMime,
      quality
    );
  });

  const file = new File([blob], outName, {
    type: outMime,
    lastModified: Date.now(),
  });
  const previewUrl = canvas.toDataURL(outMime, quality);

  return { file, previewUrl };
}
