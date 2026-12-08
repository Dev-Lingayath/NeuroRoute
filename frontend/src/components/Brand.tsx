// The official brand artwork from public/brand/. The files are not edited:
// each use shows one rectangle of an image, scaled evenly so nothing is
// stretched. The illustration and cube files carry captions from the
// reference sheet, which the rectangles leave out. The reference sheet
// itself is never shown.
import type { CSSProperties } from 'react'
import { cn } from 'cn'

// `fade` is how far in from each edge the image fades out, as a percentage.
interface Art { src: string; size: [number, number]; box: [x: number, y: number, w: number, h: number]; fade: number }

const LOGO = '/brand/neuroroute_primary_logo.png'
const ART = {
  symbol: { src: LOGO, size: [1672, 285], box: [234, 24, 360, 228], fade: 3 },
  lockup: { src: LOGO, size: [1672, 285], box: [214, 22, 1320, 232], fade: 3 },
  routing: { src: '/brand/neuroroute_adaptive_routing_illustration.png', size: [645, 310], box: [112, 66, 420, 230], fade: 6 },
  cube: { src: '/brand/neuroroute_route_cube.png', size: [505, 300], box: [106, 70, 322, 228], fade: 6 },
} satisfies Record<string, Art>

// The files have dark backgrounds and no transparency: fade the edges.
const feather = (fade: number): CSSProperties => ({
  maskImage: ['right', 'bottom'].map((side) =>
    `linear-gradient(to ${side}, transparent, #000 ${fade}%, #000 ${100 - fade}%, transparent)`).join(', '),
  maskComposite: 'intersect',
  mixBlendMode: 'lighten',
})

// `alt` empty means decorative: hidden from screen readers.
export function Artwork({ art, alt = '', className }: { art: keyof typeof ART; alt?: string; className?: string }) {
  const { src, size: [width, height], box: [x, y, w, h], fade } = ART[art]
  return (
    <span className={cn('relative block shrink-0 overflow-hidden', className)} style={{ aspectRatio: `${w} / ${h}`, ...feather(fade) }}>
      <img src={src} alt={alt} width={width} height={height} className="absolute h-auto max-w-none"
        style={{ width: `${(width / w) * 100}%`, left: `${(-x / w) * 100}%`, top: `${(-y / h) * 100}%` }} />
    </span>
  )
}

// Compact form for the sidebar: the symbol from the logo, and the wordmark
// as text so that it stays sharp at small sizes.
export function SidebarBrand() {
  return (
    <div className="flex items-center gap-2 px-1 pt-1">
      <Artwork art="symbol" className="w-14" />
      <p className="text-[1.1875rem] leading-tight font-bold tracking-tight" translate="no">
        Neuro<span className="wordmark-accent">Route</span>
        <span className="block text-xs font-normal tracking-normal text-muted-foreground">Inference engine</span>
      </p>
    </div>
  )
}
