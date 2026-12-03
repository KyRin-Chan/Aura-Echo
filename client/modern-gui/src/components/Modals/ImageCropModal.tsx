import React, { JSX, useCallback, useEffect, useId, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { FontAwesomeIcon } from '@fortawesome/react-fontawesome';
import {
  faCropSimple,
  faMagnifyingGlassMinus,
  faMagnifyingGlassPlus,
  faRotateLeft,
  faTimes,
} from '@fortawesome/free-solid-svg-icons';
import { CSS_CLASSES } from '../../styles/constants';
import { t } from '../../locales';
import { clampCropOffset, CropOffset, renderCroppedImage } from '../../utils/imageCrop';

const VIEWPORT_SIZE = 280;
const MIN_ZOOM = 1;
const MAX_ZOOM = 4;
const ZOOM_STEP = 0.1;

export type CropPreviewShape = 'circular' | 'rounded';

interface ImageCropModalProps {
  isOpen: boolean;
  imageSrc: string | null;
  fileName?: string;
  mimeType?: string;
  initialShape?: CropPreviewShape;
  onCancel: () => void;
  onConfirm: (croppedFile: File, previewDataUrl: string) => void;
}

interface NaturalSize {
  width: number;
  height: number;
}

interface DragState {
  pointerId: number;
  startX: number;
  startY: number;
  startOffsetX: number;
  startOffsetY: number;
}

function ImageCropModal({
  isOpen,
  imageSrc,
  fileName,
  mimeType,
  initialShape = 'circular',
  onCancel,
  onConfirm,
}: ImageCropModalProps): JSX.Element | null {
  const maskId = useId();
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const dragRef = useRef<DragState | null>(null);

  const [naturalSize, setNaturalSize] = useState<NaturalSize | null>(null);
  const [zoom, setZoom] = useState<number>(1);
  const [offset, setOffset] = useState<CropOffset>({ x: 0, y: 0 });
  const [shape, setShape] = useState<CropPreviewShape>(initialShape);
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [isProcessing, setIsProcessing] = useState<boolean>(false);
  const [hasError, setHasError] = useState<boolean>(false);

  const zoomRef = useRef<number>(zoom);
  const offsetRef = useRef<CropOffset>(offset);
  const naturalSizeRef = useRef<NaturalSize | null>(naturalSize);
  zoomRef.current = zoom;
  offsetRef.current = offset;
  naturalSizeRef.current = naturalSize;

  // Reset crop state whenever modal opens or image source changes
  useEffect(() => {
    if (!isOpen) return;
    setNaturalSize(null);
    setZoom(1);
    setOffset({ x: 0, y: 0 });
    setShape(initialShape);
    setIsDragging(false);
    setIsProcessing(false);
    setHasError(false);
    dragRef.current = null;
  }, [isOpen, imageSrc, initialShape]);

  // Capture-phase Escape handling so Escape closes only ImageCropModal
  useEffect(() => {
    if (!isOpen) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        e.stopImmediatePropagation();
        if (!isProcessing) {
          onCancel();
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown, true);
    return () => {
      window.removeEventListener('keydown', handleKeyDown, true);
    };
  }, [isOpen, isProcessing, onCancel]);

  const applyZoom = useCallback((nextZoomRaw: number) => {
    const nextZoom = Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, nextZoomRaw));
    const currentZoom = zoomRef.current;
    const currentOffset = offsetRef.current;
    const size = naturalSizeRef.current;

    if (!size || currentZoom <= 0) {
      setZoom(nextZoom);
      return;
    }

    const ratio = nextZoom / currentZoom;
    const scaledOffsetX = currentOffset.x * ratio;
    const scaledOffsetY = currentOffset.y * ratio;
    const clamped = clampCropOffset(
      scaledOffsetX,
      scaledOffsetY,
      size.width,
      size.height,
      VIEWPORT_SIZE,
      nextZoom
    );

    setZoom(nextZoom);
    setOffset(clamped);
  }, []);

  // Non-passive wheel listener to zoom smoothly without scrolling parent modal
  useEffect(() => {
    if (!isOpen || !imageSrc) return;
    const el = viewportRef.current;
    if (!el) return;

    const handleWheel = (e: WheelEvent) => {
      e.preventDefault();
      e.stopPropagation();
      if (!naturalSizeRef.current || isProcessing) return;
      const delta = -e.deltaY * 0.0015;
      applyZoom(zoomRef.current + delta);
    };

    el.addEventListener('wheel', handleWheel, { passive: false });
    return () => {
      el.removeEventListener('wheel', handleWheel);
    };
  }, [isOpen, imageSrc, isProcessing, applyZoom]);

  const handleImageLoad = (e: React.SyntheticEvent<HTMLImageElement>) => {
    const img = e.currentTarget;
    const width = img.naturalWidth;
    const height = img.naturalHeight;
    if (width > 0 && height > 0) {
      setNaturalSize({ width, height });
      setZoom(1);
      setOffset({ x: 0, y: 0 });
      setHasError(false);
    } else {
      setHasError(true);
    }
  };

  const handleImageError = () => {
    setNaturalSize(null);
    setHasError(true);
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!naturalSize || hasError || isProcessing) return;
    if (e.button !== 0 && e.pointerType === 'mouse') return;

    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = {
      pointerId: e.pointerId,
      startX: e.clientX,
      startY: e.clientY,
      startOffsetX: offset.x,
      startOffsetY: offset.y,
    };
    setIsDragging(true);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId || !naturalSize) return;

    const dx = e.clientX - drag.startX;
    const dy = e.clientY - drag.startY;
    const clamped = clampCropOffset(
      drag.startOffsetX + dx,
      drag.startOffsetY + dy,
      naturalSize.width,
      naturalSize.height,
      VIEWPORT_SIZE,
      zoom
    );
    setOffset(clamped);
  };

  const handlePointerUpOrCancel = (e: React.PointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    dragRef.current = null;
    setIsDragging(false);
  };

  const handleReset = () => {
    setZoom(1);
    setOffset({ x: 0, y: 0 });
  };

  const handleConfirm = async () => {
    const img = imgRef.current;
    if (!img || !naturalSize || hasError || isProcessing) return;

    setIsProcessing(true);
    try {
      const { file, previewUrl } = await renderCroppedImage(img, {
        viewportSize: VIEWPORT_SIZE,
        zoom,
        offsetX: offset.x,
        offsetY: offset.y,
        outputSize: 512,
        mimeType,
        fileName,
      });
      onConfirm(file, previewUrl);
    } catch (err) {
      console.error('Failed to crop image:', err);
      setHasError(true);
    } finally {
      setIsProcessing(false);
    }
  };

  if (!isOpen || !imageSrc) {
    return null;
  }

  const modalRoot = document.getElementById('modal-root');
  if (!modalRoot) {
    return null;
  }

  const isLocalSource = imageSrc.startsWith('data:') || imageSrc.startsWith('blob:');

  let dispW = VIEWPORT_SIZE;
  let dispH = VIEWPORT_SIZE;
  let imgLeft = 0;
  let imgTop = 0;

  if (naturalSize) {
    const baseScale = Math.max(
      VIEWPORT_SIZE / naturalSize.width,
      VIEWPORT_SIZE / naturalSize.height
    );
    const totalScale = baseScale * zoom;
    dispW = naturalSize.width * totalScale;
    dispH = naturalSize.height * totalScale;
    imgLeft = (VIEWPORT_SIZE - dispW) / 2 + offset.x;
    imgTop = (VIEWPORT_SIZE - dispH) / 2 + offset.y;
  }

  const isReady = Boolean(naturalSize) && !hasError;
  const zoomPercent = Math.round(zoom * 100);
  const sliderPercent = ((zoom - MIN_ZOOM) / (MAX_ZOOM - MIN_ZOOM)) * 100;

  return createPortal(
    <div
      className="fixed inset-0 bg-scrim/60 backdrop-blur-sm flex justify-center items-center z-50 p-4 transition-opacity duration-200"
      onClick={() => {
        if (!isProcessing) onCancel();
      }}
    >
      <div
        className="p-6 rounded-xl shadow-elevation-3 w-full max-w-md flex flex-col bg-surface-container-high border border-outline-variant/60 animate-modalFadeInScaleUp overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex justify-between items-center mb-4 pb-3 border-b border-outline-variant">
          <div className="flex items-center gap-2.5">
            <FontAwesomeIcon icon={faCropSimple} className="h-4 w-4 text-primary" />
            <h3 className="text-lg font-semibold text-on-surface">{t('cropImageTitle')}</h3>
          </div>
          <button
            type="button"
            onClick={onCancel}
            disabled={isProcessing}
            className="p-1 rounded-full focus:outline-none focus:ring-2 focus:ring-primary transition-all text-on-surface-variant hover:bg-surface-variant/20 disabled:opacity-50"
            aria-label={t('cancelLabel')}
          >
            <FontAwesomeIcon icon={faTimes} className="h-5 w-5" />
          </button>
        </div>

        {/* Body */}
        <div className="flex flex-col items-center space-y-4">
          {/* Shape preview toggle */}
          <div className="flex items-center justify-between w-full">
            <span className="text-xs font-bold text-on-surface-variant uppercase tracking-wider">
              {t('previewShapeLabel')}
            </span>
            <div className="flex space-x-2">
              <button
                type="button"
                onClick={() => setShape('circular')}
                disabled={isProcessing}
                className={`px-3 py-1 text-[10px] font-semibold rounded-full transition-all ${
                  shape === 'circular'
                    ? 'bg-secondary-container text-on-secondary-container shadow-elevation-1'
                    : 'text-on-surface-variant hover:bg-surface-variant/20'
                }`}
              >
                {t('circularLabel')}
              </button>
              <button
                type="button"
                onClick={() => setShape('rounded')}
                disabled={isProcessing}
                className={`px-3 py-1 text-[10px] font-semibold rounded-full transition-all ${
                  shape === 'rounded'
                    ? 'bg-secondary-container text-on-secondary-container shadow-elevation-1'
                    : 'text-on-surface-variant hover:bg-surface-variant/20'
                }`}
              >
                {t('roundedLabel')}
              </button>
            </div>
          </div>

          {/* Square Crop Viewport */}
          <div
            ref={viewportRef}
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUpOrCancel}
            onPointerCancel={handlePointerUpOrCancel}
            className={`w-[280px] h-[280px] relative overflow-hidden select-none touch-none rounded-xl bg-surface-container-highest border border-outline-variant ${
              isReady
                ? isDragging
                  ? 'cursor-grabbing'
                  : 'cursor-grab'
                : 'cursor-default'
            }`}
          >
            {!hasError ? (
              <img
                ref={imgRef}
                src={imageSrc}
                alt="Crop target"
                crossOrigin={isLocalSource ? undefined : 'anonymous'}
                draggable={false}
                onLoad={handleImageLoad}
                onError={handleImageError}
                style={
                  naturalSize
                    ? {
                        position: 'absolute',
                        left: 0,
                        top: 0,
                        maxWidth: 'none',
                        maxHeight: 'none',
                        width: `${dispW}px`,
                        height: `${dispH}px`,
                        transform: `translate3d(${imgLeft}px, ${imgTop}px, 0)`,
                        pointerEvents: 'none',
                        userSelect: 'none',
                      }
                    : {
                        opacity: 0,
                        position: 'absolute',
                        pointerEvents: 'none',
                      }
                }
              />
            ) : (
              <div className="w-full h-full flex items-center justify-center p-4 text-center text-xs text-error">
                {t('cropLoadError')}
              </div>
            )}

            {/* SVG Mask & Guide Overlay */}
            {isReady && (
              <svg
                className="absolute inset-0 w-full h-full pointer-events-none"
                viewBox={`0 0 ${VIEWPORT_SIZE} ${VIEWPORT_SIZE}`}
              >
                <defs>
                  <mask id={maskId}>
                    <rect width={VIEWPORT_SIZE} height={VIEWPORT_SIZE} fill="white" />
                    {shape === 'circular' ? (
                      <circle
                        cx={VIEWPORT_SIZE / 2}
                        cy={VIEWPORT_SIZE / 2}
                        r={VIEWPORT_SIZE / 2 - 2}
                        fill="black"
                      />
                    ) : (
                      <rect
                        x={2}
                        y={2}
                        width={VIEWPORT_SIZE - 4}
                        height={VIEWPORT_SIZE - 4}
                        rx={28}
                        ry={28}
                        fill="black"
                      />
                    )}
                  </mask>
                </defs>

                {/* Scrim outside cutout */}
                <rect
                  width={VIEWPORT_SIZE}
                  height={VIEWPORT_SIZE}
                  fill="rgba(0, 0, 0, 0.45)"
                  mask={`url(#${maskId})`}
                />

                {/* 3x3 guide lines while dragging */}
                {isDragging && (
                  <g stroke="rgba(255, 255, 255, 0.35)" strokeWidth="1">
                    <line x1={VIEWPORT_SIZE / 3} y1={0} x2={VIEWPORT_SIZE / 3} y2={VIEWPORT_SIZE} />
                    <line x1={(VIEWPORT_SIZE * 2) / 3} y1={0} x2={(VIEWPORT_SIZE * 2) / 3} y2={VIEWPORT_SIZE} />
                    <line x1={0} y1={VIEWPORT_SIZE / 3} x2={VIEWPORT_SIZE} y2={VIEWPORT_SIZE / 3} />
                    <line x1={0} y1={(VIEWPORT_SIZE * 2) / 3} x2={VIEWPORT_SIZE} y2={(VIEWPORT_SIZE * 2) / 3} />
                  </g>
                )}

                {/* Crisp ring/frame border */}
                {shape === 'circular' ? (
                  <circle
                    cx={VIEWPORT_SIZE / 2}
                    cy={VIEWPORT_SIZE / 2}
                    r={VIEWPORT_SIZE / 2 - 2}
                    fill="none"
                    stroke="rgba(255, 255, 255, 0.85)"
                    strokeWidth="1.5"
                  />
                ) : (
                  <rect
                    x={2}
                    y={2}
                    width={VIEWPORT_SIZE - 4}
                    height={VIEWPORT_SIZE - 4}
                    rx={28}
                    ry={28}
                    fill="none"
                    stroke="rgba(255, 255, 255, 0.85)"
                    strokeWidth="1.5"
                  />
                )}
              </svg>
            )}
          </div>

          <p className="text-[11px] text-on-surface-variant text-center">{t('cropHintText')}</p>

          {/* Zoom Controls */}
          <div className="w-full space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-medium text-on-surface-variant">
                {t('cropZoomLabel')}: <span className="font-semibold text-on-surface">{zoomPercent}%</span>
              </span>
              <button
                type="button"
                onClick={handleReset}
                disabled={!isReady || isProcessing}
                className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-[11px] font-medium text-primary hover:bg-primary/10 transition-colors disabled:opacity-40"
              >
                <FontAwesomeIcon icon={faRotateLeft} className="h-3 w-3" />
                <span>{t('cropResetButton')}</span>
              </button>
            </div>

            <div className="flex items-center gap-2.5">
              <button
                type="button"
                onClick={() => applyZoom(zoom - ZOOM_STEP)}
                disabled={!isReady || isProcessing || zoom <= MIN_ZOOM}
                className="p-1.5 rounded-full text-on-surface-variant hover:text-primary hover:bg-primary/10 transition-colors disabled:opacity-40"
                aria-label="Zoom out"
              >
                <FontAwesomeIcon icon={faMagnifyingGlassMinus} className="h-3.5 w-3.5" />
              </button>

              <input
                type="range"
                min={MIN_ZOOM}
                max={MAX_ZOOM}
                step={0.01}
                value={zoom}
                disabled={!isReady || isProcessing}
                onChange={(e) => applyZoom(parseFloat(e.target.value))}
                style={{
                  background: `linear-gradient(to right, var(--md-sys-color-primary) 0%, var(--md-sys-color-primary) ${sliderPercent}%, var(--md-sys-color-surface-container-highest) ${sliderPercent}%, var(--md-sys-color-surface-container-highest) 100%)`,
                }}
                className="w-full h-1.5 rounded-full appearance-none cursor-pointer accent-primary disabled:opacity-50"
              />

              <button
                type="button"
                onClick={() => applyZoom(zoom + ZOOM_STEP)}
                disabled={!isReady || isProcessing || zoom >= MAX_ZOOM}
                className="p-1.5 rounded-full text-on-surface-variant hover:text-primary hover:bg-primary/10 transition-colors disabled:opacity-40"
                aria-label="Zoom in"
              >
                <FontAwesomeIcon icon={faMagnifyingGlassPlus} className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        </div>

        {/* Footer */}
        <div className="flex justify-end space-x-3 pt-4 mt-5 border-t border-outline-variant">
          <button
            type="button"
            onClick={onCancel}
            disabled={isProcessing}
            className={`${CSS_CLASSES.modalSecondaryButton} text-xs ${
              isProcessing ? 'opacity-50 cursor-not-allowed' : ''
            }`}
          >
            {t('cancelLabel')}
          </button>
          <button
            type="button"
            onClick={handleConfirm}
            disabled={!isReady || isProcessing}
            className={`${CSS_CLASSES.modalPrimaryButton} text-xs ${
              !isReady || isProcessing ? 'opacity-50 cursor-not-allowed' : ''
            }`}
          >
            {t('cropConfirmButton')}
          </button>
        </div>
      </div>
    </div>,
    modalRoot
  );
}

export default ImageCropModal;
