const BACKEND_URL = import.meta.env.VITE_BACKEND_URL || ""

export interface ClientLogPayload {
  action: string
  details?: Record<string, unknown>
  value?: string
  timestamp_ms?: number
  task_mode?: string
  task_id?: string
  task_name?: string
}

export interface LoggerContext {
  taskMode?: string
  taskId?: string
  taskName?: string
}

type StatusListener = (pendingCount: number) => void

class InteractionLogger {
  private queue: ClientLogPayload[] = []
  private flushTimer: number | null = null
  private enabled = true
  private context: LoggerContext = {}
  private listeners: Set<StatusListener> = new Set()
  private lifecycleBound = false

  constructor() {
    this.bindLifecycleFlush()
  }

  private bindLifecycleFlush() {
    if (this.lifecycleBound || typeof window === "undefined") return
    this.lifecycleBound = true
    window.addEventListener("pagehide", () => {
      this.flushWithBeacon()
    })
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "hidden") {
        this.flushWithBeacon()
      }
    })
  }

  setContext(next: LoggerContext) {
    this.context = { ...this.context, ...next }
  }

  setEnabled(enabled: boolean) {
    this.enabled = enabled
    if (!enabled) {
      this.queue = []
      if (this.flushTimer !== null) {
        window.clearTimeout(this.flushTimer)
        this.flushTimer = null
      }
      this.notify()
    }
  }

  isEnabled(): boolean {
    return this.enabled
  }

  subscribe(listener: StatusListener): () => void {
    this.listeners.add(listener)
    return () => {
      this.listeners.delete(listener)
    }
  }

  private notify() {
    const count = this.queue.length
    this.listeners.forEach((fn) => fn(count))
  }

  track(action: string, details: Record<string, unknown> = {}, value?: string) {
    if (!this.enabled) return
    const event: ClientLogPayload = {
      action,
      details,
      timestamp_ms: Date.now(),
      ...(value !== undefined ? { value } : {}),
      ...(this.context.taskMode ? { task_mode: this.context.taskMode } : {}),
      ...(this.context.taskId ? { task_id: this.context.taskId } : {}),
      ...(this.context.taskName ? { task_name: this.context.taskName } : {}),
    }
    this.queue.push(event)
    this.notify()

    if (this.queue.length >= 20) {
      void this.flush()
    } else if (this.flushTimer === null && typeof window !== "undefined") {
      this.flushTimer = window.setTimeout(() => {
        this.flushTimer = null
        void this.flush()
      }, 1500)
    }
  }

  async flush(): Promise<void> {
    if (this.flushTimer !== null && typeof window !== "undefined") {
      window.clearTimeout(this.flushTimer)
      this.flushTimer = null
    }
    if (this.queue.length === 0) return
    const batch = this.queue.splice(0, this.queue.length)
    this.notify()
    try {
      await fetch(`${BACKEND_URL}/api/logs/events`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ events: batch }),
        keepalive: true,
      })
    } catch {
      // Telemetry failures must never disrupt live search
    }
  }

  flushWithBeacon() {
    if (this.flushTimer !== null && typeof window !== "undefined") {
      window.clearTimeout(this.flushTimer)
      this.flushTimer = null
    }
    if (this.queue.length === 0) return
    const batch = this.queue.splice(0, this.queue.length)
    this.notify()
    const url = `${BACKEND_URL}/api/logs/events`
    const body = JSON.stringify({ events: batch })
    try {
      if (typeof navigator !== "undefined" && typeof navigator.sendBeacon === "function") {
        const blob = new Blob([body], { type: "application/json" })
        if (navigator.sendBeacon(url, blob)) return
      }
      void fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body,
        keepalive: true,
      })
    } catch {
      // Telemetry failures must never disrupt page unload
    }
  }
}

export const interactionLogger = new InteractionLogger()
