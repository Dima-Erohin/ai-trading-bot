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
  onSnapshot: (data: WsFullDataPayload, serverTime: string, me?: MeResponse) => void;
  onLive: (data: WsLiveDataPayload, serverTime: string) => void;
  onDbUpdate: (data: WsFullDataPayload, serverTime: string, me?: MeResponse) => void;
  onUnauthorized: (reason: string, closeCode?: number) => void;
}

const BACKOFF_DELAYS_MS = [1_000, 2_000, 5_000, 10_000] as const;
const WS_CLOSE_UNAUTHORIZED = 4001;
const WS_CLOSE_ACCESS_REVOKED = 4003;

export function buildDashboardWsUrl(): string {
  const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${protocol}//${window.location.host}/api/ws`;
}

export class DashboardWsClient {
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private reconnectAttempt = 0;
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
    if (this.ws && (this.ws.readyState === WebSocket.OPEN || this.ws.readyState === WebSocket.CONNECTING)) {
      return;
    }
    this.clearReconnectTimer();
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

    socket.onopen = () => {
      if (this.ws !== socket) {
        return;
      }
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
      let msg: WsServerMessage;
      try {
        msg = JSON.parse(event.data) as WsServerMessage;
      } catch {
        return;
      }
      if (!msg || typeof msg !== 'object') {
        return;
      }

      if (msg.type === 'ping') {
        this.sendJson({ type: 'pong' });
        return;
      }
      if (msg.type === 'pong') {
        return;
      }

      if (msg.type === 'snapshot') {
        this.isAuthenticated = true;
        this.hasEverConnected = true;
        this.reconnectAttempt = 0;
        this.callbacks.onStatusChange('live');
        this.callbacks.onSnapshot(msg.data, msg.server_time, msg.me);
        return;
      }

      if (msg.type === 'live') {
        this.callbacks.onLive(msg.data, msg.server_time);
        return;
      }

      if (msg.type === 'db_update') {
        this.callbacks.onDbUpdate(msg.data, msg.server_time, msg.me);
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

      if (this.closedManually) {
        return;
      }

      if (event.code === WS_CLOSE_UNAUTHORIZED || event.code === WS_CLOSE_ACCESS_REVOKED) {
        this.authRejected = true;
        this.clearReconnectTimer();
        this.callbacks.onStatusChange('fallback');
        this.callbacks.onUnauthorized(
          event.reason || (event.code === WS_CLOSE_ACCESS_REVOKED ? 'Access revoked' : 'Unauthorized'),
          event.code,
        );
        return;
      }

      this.scheduleReconnect();
    };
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

  private closeSocket(): void {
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
