import { useEffect, useRef, useState } from "react"
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from "@/components/ui/dialog"
import { interactionLogger } from "@/lib/interactionLogger"

const BACKEND_URL = import.meta.env.VITE_BACKEND_URL || ""

interface BrowseFrame {
  id: string
  payload: {
    frame_idx?: number
    timestamp?: number
    caption?: string
  }
}

interface BrowseVideoDialogProps {
  videoName: string | null
  onClose: () => void
  onPlayFrame: (videoName: string, time: number, frameIdx?: number | null) => void
}

/**
 * Full keyframe browse for one video (GET /api/browse-video/{video_name},
 * which reuses HybridSearcher.get_all_points_for_video verbatim) - lets
 * the operator page through everything indexed for a video they've
 * spotted as promising, separate from the single-frame video-modal
 * player already used elsewhere in SearchView.
 */
export function BrowseVideoDialog({ videoName, onClose, onPlayFrame }: BrowseVideoDialogProps) {
  const [frames, setFrames] = useState<BrowseFrame[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const scrollContainerRef = useRef<HTMLDivElement>(null)
  const openAtRef = useRef<number | null>(null)
  const viewedFramesRef = useRef<Set<string>>(new Set())
  const pendingVisibleRef = useRef<Array<{ frame_idx: number | null; timestamp_ms: number | null }>>([])
  const visibleFlushTimerRef = useRef<number | null>(null)
  const lastScrollLogRef = useRef<number>(0)
  const hoverStartRef = useRef<Map<string, number>>(new Map())

  useEffect(() => {
    if (!videoName) return
    openAtRef.current = Date.now()
    viewedFramesRef.current = new Set()
    pendingVisibleRef.current = []
    interactionLogger.track("open_summary", { source_file: videoName }, videoName)

    setLoading(true)
    setError(null)
    fetch(`${BACKEND_URL}/api/browse-video/${encodeURIComponent(videoName)}`)
      .then((res) => res.json())
      .then((data) => setFrames(data.frames || []))
      .catch((err) => setError(err.message || "Failed to load video frames"))
      .finally(() => setLoading(false))

    return () => {
      if (visibleFlushTimerRef.current !== null) {
        window.clearTimeout(visibleFlushTimerRef.current)
        visibleFlushTimerRef.current = null
      }
      if (pendingVisibleRef.current.length > 0) {
        interactionLogger.track("summary_visible", {
          source_file: videoName,
          frames: pendingVisibleRef.current.splice(0),
        })
      }
      const durationMs = openAtRef.current ? Date.now() - openAtRef.current : 0
      openAtRef.current = null
      interactionLogger.track("close_summary", {
        source_file: videoName,
        duration_ms: durationMs,
        unique_frames_viewed: viewedFramesRef.current.size,
      }, videoName)
    }
  }, [videoName])

  useEffect(() => {
    const root = scrollContainerRef.current
    if (!videoName || !root || frames.length === 0 || typeof IntersectionObserver === "undefined") return

    const flushVisible = () => {
      visibleFlushTimerRef.current = null
      if (pendingVisibleRef.current.length === 0) return
      const batch = pendingVisibleRef.current.splice(0)
      interactionLogger.track("summary_visible", {
        source_file: videoName,
        frames: batch,
      })
    }

    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting || entry.intersectionRatio < 0.5) continue
          const target = entry.target as HTMLElement
          const key = target.dataset.frameKey
          if (!key || viewedFramesRef.current.has(key)) continue
          viewedFramesRef.current.add(key)
          const rawIdx = target.dataset.frameIdx
          const rawTs = target.dataset.timestampMs
          pendingVisibleRef.current.push({
            frame_idx: rawIdx !== undefined && rawIdx !== "" ? Number(rawIdx) : null,
            timestamp_ms: rawTs !== undefined && rawTs !== "" ? Number(rawTs) : null,
          })
        }
        if (pendingVisibleRef.current.length > 0 && visibleFlushTimerRef.current === null) {
          visibleFlushTimerRef.current = window.setTimeout(flushVisible, 250)
        }
      },
      { root, threshold: 0.5 }
    )

    const items = root.querySelectorAll<HTMLElement>("[data-frame-key]")
    items.forEach((item) => observer.observe(item))
    return () => {
      observer.disconnect()
      if (visibleFlushTimerRef.current !== null) {
        window.clearTimeout(visibleFlushTimerRef.current)
        visibleFlushTimerRef.current = null
      }
    }
  }, [videoName, frames])

  const handleSummaryScroll = () => {
    if (!videoName || !scrollContainerRef.current) return
    const now = Date.now()
    if (now - lastScrollLogRef.current < 400) return
    lastScrollLogRef.current = now
    const el = scrollContainerRef.current
    interactionLogger.track("summary_scroll", {
      source_file: videoName,
      scroll_top: Math.round(el.scrollTop),
      scroll_height: Math.round(el.scrollHeight),
      client_height: Math.round(el.clientHeight),
    })
  }

  return (
    <Dialog open={!!videoName} onOpenChange={(open) => !open && onClose()}>
      <DialogContent className="border-slate-200 bg-white p-0 overflow-hidden shadow-2xl rounded-xl max-w-3xl">
        <DialogHeader className="p-6 pb-2">
          <DialogTitle className="text-slate-800 truncate pr-6">{videoName}</DialogTitle>
          <DialogDescription className="text-slate-500">
            {loading ? "Loading indexed frames..." : `${frames.length} indexed keyframes`}
          </DialogDescription>
        </DialogHeader>

        <div
          ref={scrollContainerRef}
          onScroll={handleSummaryScroll}
          className="p-6 pt-2 max-h-[60vh] overflow-y-auto"
        >
          {error && <div className="text-red-600 text-sm font-semibold">{error}</div>}
          <div className="grid grid-cols-4 gap-2">
            {frames.map((frame) => {
              const timestamp = typeof frame.payload.timestamp === "number" && Number.isFinite(frame.payload.timestamp)
                ? frame.payload.timestamp : null
              const frameIdx = Number.isInteger(frame.payload.frame_idx) ? frame.payload.frame_idx : null
              const timestampMs = timestamp != null ? Math.round(timestamp * 1000) : null
              const frameParams = new URLSearchParams({ video_name: videoName || "" })
              if (frameIdx != null) frameParams.set("frame_idx", String(frameIdx))
              else if (timestamp != null) frameParams.set("timestamp", String(timestamp))
              const frameUrl = `${BACKEND_URL}/api/media/frame?${frameParams.toString()}`
              return (
                <button
                  key={frame.id}
                  data-frame-key={frame.id}
                  data-frame-idx={frameIdx ?? ""}
                  data-timestamp-ms={timestampMs ?? ""}
                  onMouseEnter={() => {
                    hoverStartRef.current.set(frame.id, Date.now())
                  }}
                  onMouseLeave={() => {
                    const start = hoverStartRef.current.get(frame.id)
                    hoverStartRef.current.delete(frame.id)
                    if (start !== undefined && videoName) {
                      const dwellMs = Date.now() - start
                      if (dwellMs >= 300) {
                        interactionLogger.track("summary_hover", {
                          source_file: videoName,
                          frame_idx: frameIdx,
                          timestamp_ms: timestampMs,
                          dwell_ms: dwellMs,
                        })
                      }
                    }
                  }}
                  onClick={() => {
                    if (videoName) {
                      interactionLogger.track("summary_select_frame", {
                        source_file: videoName,
                        frame_idx: frameIdx,
                        timestamp_ms: timestampMs,
                      })
                      onPlayFrame(videoName, timestamp ?? 0.0, frameIdx)
                    }
                  }}
                  className="relative aspect-video bg-slate-100 rounded-lg overflow-hidden border border-slate-200 hover:border-indigo-400 transition-colors"
                  title={`frame_idx ${frame.payload.frame_idx ?? "N/A"}`}
                >
                  <img src={frameUrl} alt="" className="object-cover w-full h-full" loading="lazy" />
                  <span className="absolute bottom-0.5 right-0.5 bg-slate-900/80 text-white text-[9px] font-mono px-1 rounded">
                    {frame.payload.frame_idx ?? "?"}
                  </span>
                </button>
              )
            })}
          </div>
        </div>
      </DialogContent>
    </Dialog>
  )
}