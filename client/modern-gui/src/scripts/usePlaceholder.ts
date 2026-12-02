import { useMemo } from 'react';

export interface InitialPlaceholderOptions {
    size?: number;
    backgroundColor?: string;
    textColor?: string;
    shape?: string;
    fontSize?: number;
    fontFamily?: string;
}

const DEFAULT_FONT_FAMILY = "Comfortaa, Outfit, 'Noto Sans SC', 'Microsoft YaHei', sans-serif";

const MD3_PLACEHOLDER_PALETTES = [
    { from: '#FFD6E0', to: '#FFB8CE', text: '#7A2842' }, // Sakura Pink
    { from: '#E5D4FF', to: '#CBB2FE', text: '#4A2B7C' }, // Lavender
    { from: '#CFF5E7', to: '#A8E6CF', text: '#1F5E48' }, // Mint
    { from: '#D0E8FF', to: '#A9D2FF', text: '#1D4B7A' }, // Baby Blue
    { from: '#FFE0C2', to: '#FFC499', text: '#7A3E14' }, // Peach
    { from: '#FFF2B2', to: '#FFE082', text: '#6E5209' }, // Buttercream
    { from: '#E2F4C5', to: '#C6E89C', text: '#3C5E18' }, // Matcha
    { from: '#F6D5F7', to: '#E4B4EC', text: '#63286B' }  // Lilac Rose
];

const escapeXml = (value: string): string =>
    value
        .replace(/&/g, '&amp;')
        .replace(/</g, '&lt;')
        .replace(/>/g, '&gt;')
        .replace(/"/g, '&quot;')
        .replace(/'/g, '&#39;');

// Pure generator for model initial-letter SVG data URL
export const generateInitialPlaceholder = (name: string, options?: InitialPlaceholderOptions): string => {
    const {
        size = 100,
        backgroundColor = null,
        textColor = null,
        shape = 'rounded',
        fontSize = null,
        fontFamily = DEFAULT_FONT_FAMILY
    } = options || {};

    const trimmed = (name || '').trim();
    const firstChar = Array.from(trimmed)[0]?.toUpperCase() || '?';
    const safeInitial = escapeXml(firstChar);
    const safeFontFamily = escapeXml(fontFamily.replace(/"/g, "'"));

    const hashSource = trimmed || '?';
    const hash = hashSource.split('').reduce((a, b) => {
        a = ((a << 5) - a) + b.charCodeAt(0);
        return a & a;
    }, 0);
    const palette = MD3_PLACEHOLDER_PALETTES[Math.abs(hash) % MD3_PLACEHOLDER_PALETTES.length];

    const hasCustomBg = Boolean(backgroundColor);
    const fillValue = hasCustomBg ? escapeXml(backgroundColor as string) : 'url(#bg)';
    const resolvedTextColor = escapeXml(textColor || (hasCustomBg ? '#ffffff' : palette.text));
    const gradientDef = hasCustomBg
        ? ''
        : `<linearGradient id="bg" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" stop-color="${palette.from}"/>
                    <stop offset="100%" stop-color="${palette.to}"/>
                </linearGradient>`;

    const calculatedFontSize = fontSize || size * 0.42;
    const radius = shape === 'circle' ? size / 2 : (shape === 'rounded' ? size * 0.1 : 0);

    const svgString = `
        <svg width="${size}" height="${size}" xmlns="http://www.w3.org/2000/svg">
            <defs>
                ${gradientDef}
                <clipPath id="clip">
                    <rect width="${size}" height="${size}" rx="${radius}" ry="${radius}"/>
                </clipPath>
            </defs>
            <rect width="100%" height="100%" fill="${fillValue}" clip-path="url(#clip)"/>
            <text x="50%" y="50%" font-family="${safeFontFamily}" font-size="${calculatedFontSize}" font-weight="600"
                  fill="${resolvedTextColor}" text-anchor="middle" dy=".35em" clip-path="url(#clip)">${safeInitial}</text>
        </svg>
    `;
    return `data:image/svg+xml;base64,${btoa(unescape(encodeURIComponent(svgString.trim())))}`;
};

// Placeholder for pictures (model icons)
export const useInitialPlaceholder = (name: string, options?: InitialPlaceholderOptions): string => {
    // ---------------- Hooks ----------------
    return useMemo(() => generateInitialPlaceholder(name, options), [name, options]);
};