import { getInitData } from './telegram';
import type {
  AccountFilterValue,
  ConnectionStatus,
  HistoryResultFilter,
  MeResponse,
  WsFullDataPayload,
  WsLiveDataPayload,
  WsServerMessage,
} from '../types/api';

export interface WsSubscriptionParams {
  account: AccountFilterValue;
  equityDays: number;
  historyResult: HistoryResultFilter;
  historyLimit: number;
  historyOffset: number;
  eventsLimit: number;
}

export interface DashboardWsCallbacks {
  onStatusChange: (status: ConnectionStatus) => void;
  onSnapshot: (
    data: WsFullDataPayload,
    serverTime: string,
    me?: MeResponse,
    account?: string,
  ) => void;
  onLive: (data: WsLiveDataPayload, serverTime: string, account?: string) => void;
  onDbUpdate: (
    data: WsFullDataPayload,
    serverTime: string,
    me?: MeResponse,
    account?: string,
  ) => void;
  onUnauthorized: (reason: string, closeCode?: number) => void;
}

const BACKOFF_DELAYS_MS = [1_000, 2_000, 5_000, 10_000] as const;
const WS_CLOSE_UNAUTHORIZED = 4001;
const WS_CLOSE_ACCESS_REVOKED = 4003;
const HEARTBEAT_SILENCE_MS = 40_000;
const HANDSHAKE_TIMEOUT_MS = 8_000;
const PROBE_TIMEOUT_MS = 3_500;
const STALE_ACTIVITY_MS = 15_000;
const PROBE_DEBOUNCE_MS = 1_500;

export function buildDashboardWsUrl(): string {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${window.location.host}/api/ws`;
}

export class DashboardWsClient {
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private heartbeatTimer: number | null = null;
  private handshakeTimer: number | null = null;
  private probeTimer: number | null = null;
  private reconnectAttempt = 0;
  private lastActivityAt = 0;
  private lastProbeCompletedAt = 0;
  private isAuthenticated = false;
  private hasEverConnected = false;
  private closedManually = false;
  private authRejected = false;
  private params: WsSubscriptionParams;
  private readonly callbacks: DashboardWsCallbacks;

  constructor(initialParams: WsSubscriptionParams, callbacks: DashboardWsCallbacks) {
    this.params = { ...initialParams };
    this.callbacks = callbacks;
  }

  public start(): void {
    this.closedManually = false;
    this.authRejected = false;
    this.reconnectAttempt = 0;
    this.connect();
  }

  public stop(): void {
    this.closedManually = true;
    this.clearReconnectTimer();
    this.closeSocket();
  }

  public isLive(): boolean {
    return this.isAuthenticated && this.ws?.readyState === WebSocket.OPEN;
  }

  public updateSubscription(nextParams: WsSubscriptionParams): boolean {
    this.params = { ...nextParams };
    if (!this.isLive()) {
      return false;
    }
    return this.sendJson({
      type: 'subscribe',
      account: this.params.account,
      equity_days: this.params.equityDays,
      history_result: this.params.historyResult,
      history_limit: this.params.historyLimit,
      history_offset: this.params.historyOffset,
      events_limit: this.params.eventsLimit,
    });
  }

  public requestRefresh(nextParams?: WsSubscriptionParams): boolean {
    if (nextParams) {
      this.params = { ...nextParams };
    }
    if (!this.isLive()) {
      return false;
    }
    return this.sendJson({
      type: 'refresh',
      account: this.params.account,
      equity_days: this.params.equityDays,
      history_result: this.params.historyResult,
      history_limit: this.params.historyLimit,
      history_offset: this.params.historyOffset,
      events_limit: this.params.eventsLimit,
    });
  }

  public reconnectNow(resetAuthRejection = false): void {
    if (this.closedManually) {
      return;
    }
    if (resetAuthRejection) {
      this.authRejected = false;
    }
    if (this.authRejected) {
      return;
    }
    if (
      this.ws &&
      (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)
    ) {
      return;
    }
    this.clearReconnectTimer();
    this.reconnectAttempt = 0;
    this.connect();
  }

  public probeOrReconnect(): void {
    if (this.closedManually || this.authRejected) {
      return;
    }
    if (
      !this.ws ||
      this.ws.readyState === WebSocket.CLOSED ||
      this.ws.readyState === WebSocket.CLOSING
    ) {
      this.reconnectNow(false);
      return;
    }
    if (this.ws.readyState === WebSocket.CONNECTING || !this.isAuthenticated) {
      // Handshake timeout guards stalled CONNECTING / auth sockets
      return;
    }

    if (this.probeTimer !== null) {
      return;
    }

    const now = Date.now();
    const isStale = now - this.lastActivityAt > STALE_ACTIVITY_MS;
    if (!isStale && now - this.lastProbeCompletedAt < PROBE_DEBOUNCE_MS) {
      return;
    }

    const socket = this.ws;
    const sent = this.sendJson({ type: 'ping' });
    if (!sent) {
      this.forceReconnectImmediate();
      return;
    }

    this.probeTimer = window.setTimeout(() => {
      this.probeTimer = null;
      if (this.ws !== socket || this.closedManually || this.authRejected) {
        return;
      }
      this.forceReconnectImmediate();
    }, PROBE_TIMEOUT_MS);
  }

  private forceReconnectImmediate(): void {
    if (this.closedManually || this.authRejected) {
      return;
    }
    this.clearReconnectTimer();
    this.closeSocket();
    this.isAuthenticated = false;
    this.reconnectAttempt = 0;
    this.connect();
  }

  private connect(): void {
    if (this.closedManually || this.authRejected) {
      return;
    }
    this.clearReconnectTimer();
    this.closeSocket();
    this.isAuthenticated = false;

    if (!this.hasEverConnected && this.reconnectAttempt === 0) {
      this.callbacks.onStatusChange('connecting');
    } else if (this.reconnectAttempt < 2) {
      this.callbacks.onStatusChange('reconnecting');
    }

    let socket: WebSocket;
    try {
      socket = new WebSocket(buildDashboardWsUrl());
    } catch {
      this.scheduleReconnect();
      return;
    }

    this.ws = socket;
    this.startHandshakeTimeout(socket);

    socket.onopen = () => {
      if (this.ws !== socket) {
        return;
      }
      this.lastActivityAt = Date.now();
      this.resetHeartbeatWatchdog(socket);
      this.sendJson({
        type: 'auth',
        init_data: getInitData(),
        account: this.params.account,
        equity_days: this.params.equityDays,
        history_result: this.params.historyResult,
        history_limit: this.params.historyLimit,
        history_offset: this.params.historyOffset,
        events_limit: this.params.eventsLimit,
      });
    };

    socket.onmessage = (event: MessageEvent) => {
      if (this.ws !== socket || typeof event.data !== 'string') {
        return;
      }
      this.lastActivityAt = Date.now();
      this.resetHeartbeatWatchdog(socket);

      const hadPendingProbe = this.probeTimer !== null;
      if (hadPendingProbe) {
        this.clearProbeTimer();
        this.lastProbeCompletedAt = Date.now();
      }

      let msg: WsServerMessage;
      try {
        msg = JSON.parse(event.data) as WsServerMessage;
      } catch {
        if (hadPendingProbe) {
          this.requestRefresh();
        }
        return;
      }
      if (!msg || typeof msg !== 'object') {
        if (hadPendingProbe) {
          this.requestRefresh();
        }
        return;
      }

      if (msg.type === 'ping') {
        this.sendJson({ type: 'pong' });
        if (hadPendingProbe) {
          this.requestRefresh();
        }
        return;
      }
      if (msg.type === 'pong') {
        if (hadPendingProbe) {
          this.requestRefresh();
        }
        return;
      }

      if (msg.type === 'snapshot') {
        this.clearHandshakeTimer();
        this.isAuthenticated = true;
        this.hasEverConnected = true;
        this.reconnectAttempt = 0;
        this.callbacks.onStatusChange('live');

        if (msg.account && msg.account !== this.params.account) {
          // User switched accounts while auth/snapshot was in flight; re-subscribe cleanly
          this.updateSubscription(this.params);
          return;
        }
        this.callbacks.onSnapshot(msg.data, msg.server_time, msg.me, msg.account);
        return;
      }

      if (msg.type === 'live') {
        if (!msg.account || msg.account === this.params.account) {
          this.callbacks.onLive(msg.data, msg.server_time, msg.account);
        }
        if (hadPendingProbe) {
          this.requestRefresh();
        }
        return;
      }

      if (msg.type === 'db_update') {
        if (msg.account && msg.account !== this.params.account) {
          if (hadPendingProbe) {
            this.requestRefresh();
          }
          return;
        }
        this.callbacks.onDbUpdate(msg.data, msg.server_time, msg.me, msg.account);
      }
    };

    socket.onerror = () => {
      // Browser fires onclose immediately after onerror; reconnect handled in onclose
    };

    socket.onclose = (event: CloseEvent) => {
      if (this.ws !== socket) {
        return;
      }
      this.ws = null;
      this.isAuthenticated = false;
      this.clearSocketTimers();

      if (this.closedManually) {
        return;
      }

      if (event.code === WS_CLOSE_UNAUTHORIZED || event.code === WS_CLOSE_ACCESS_REVOKED) {
        this.authRejected = true;
        this.clearReconnectTimer();
        this.callbacks.onStatusChange('fallback');
        this.callbacks.onUnauthorized(
          event.reason ||
            (event.code === WS_CLOSE_ACCESS_REVOKED ? 'Access revoked' : 'Unauthorized'),
          event.code,
        );
        return;
      }

      this.scheduleReconnect();
    };
  }

  private startHandshakeTimeout(socket: WebSocket): void {
    this.clearHandshakeTimer();
    this.handshakeTimer = window.setTimeout(() => {
      this.handshakeTimer = null;
      if (this.ws !== socket || this.closedManually || this.authRejected || this.isAuthenticated) {
        return;
      }
      this.closeSocket();
      this.isAuthenticated = false;
      this.scheduleReconnect();
    }, HANDSHAKE_TIMEOUT_MS);
  }

  private resetHeartbeatWatchdog(socket: WebSocket): void {
    this.clearHeartbeatTimer();
    this.heartbeatTimer = window.setTimeout(() => {
      this.heartbeatTimer = null;
      if (this.ws !== socket || this.closedManually || this.authRejected) {
        return;
      }
      this.forceReconnectImmediate();
    }, HEARTBEAT_SILENCE_MS);
  }

  private scheduleReconnect(): void {
    if (this.closedManually || this.authRejected) {
      return;
    }
    const idx = Math.min(this.reconnectAttempt, BACKOFF_DELAYS_MS.length - 1);
    const delayMs = BACKOFF_DELAYS_MS[idx];
    this.reconnectAttempt += 1;

    if (this.reconnectAttempt >= 2) {
      this.callbacks.onStatusChange('fallback');
    } else {
      this.callbacks.onStatusChange('reconnecting');
    }

    this.clearReconnectTimer();
    this.reconnectTimer = window.setTimeout(() => {
      this.reconnectTimer = null;
      this.connect();
    }, delayMs);
  }

  private sendJson(payload: Record<string, unknown>): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) {
      return false;
    }
    try {
      this.ws.send(JSON.stringify(payload));
      return true;
    } catch {
      return false;
    }
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private clearHeartbeatTimer(): void {
    if (this.heartbeatTimer !== null) {
      window.clearTimeout(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  private clearHandshakeTimer(): void {
    if (this.handshakeTimer !== null) {
      window.clearTimeout(this.handshakeTimer);
      this.handshakeTimer = null;
    }
  }

  private clearProbeTimer(): void {
    if (this.probeTimer !== null) {
      window.clearTimeout(this.probeTimer);
      this.probeTimer = null;
    }
  }

  private clearSocketTimers(): void {
    this.clearHeartbeatTimer();
    this.clearHandshakeTimer();
    this.clearProbeTimer();
  }

  private closeSocket(): void {
    this.clearSocketTimers();
    if (!this.ws) {
      return;
    }
    const old = this.ws;
    this.ws = null;
    try {
      old.onopen = null;
      old.onmessage = null;
      old.onerror = null;
      old.onclose = null;
      if (old.readyState === WebSocket.OPEN || old.readyState === WebSocket.CONNECTING) {
        old.close(1000, 'Client disconnect');
      }
    } catch {
      // Ignore close errors
    }
  }
}
