interface TelegramWebAppInstance {
  initData?: string;
  initDataUnsafe?: {
    user?: {
      id: number;
      username?: string;
      first_name?: string;
    };
  };
  colorScheme?: 'light' | 'dark';
  ready?: () => void;
  expand?: () => void;
  openTelegramLink?: (url: string) => void;
  shareMessage?: (msgId: string, callback?: (sent: boolean) => void) => void;
  onEvent?: (eventType: string, eventHandler: () => void) => void;
  offEvent?: (eventType: string, eventHandler: () => void) => void;
  HapticFeedback?: {
    impactOccurred?: (style: 'light' | 'medium' | 'heavy' | 'rigid' | 'soft') => void;
  };
}

declare global {
  interface Window {
    Telegram?: {
      WebApp?: TelegramWebAppInstance;
    };
  }
}

function getWebApp(): TelegramWebAppInstance | null {
  if (typeof window === 'undefined') {
    return null;
  }
  return window.Telegram?.WebApp ?? null;
}

export function initTelegramWebApp(): void {
  const webApp = getWebApp();
  if (!webApp) {
    return;
  }
  try {
    webApp.ready?.();
    webApp.expand?.();
  } catch {
    // Safe fallback when opened in a standard desktop/mobile browser
  }
}

export function getInitData(): string {
  const webApp = getWebApp();
  return typeof webApp?.initData === 'string' ? webApp.initData : '';
}

export function triggerLightHaptic(): void {
  const webApp = getWebApp();
  try {
    webApp?.HapticFeedback?.impactOccurred?.('light');
  } catch {
    // Ignore outside Telegram Mini App
  }
}

export function supportsNativeShareMessage(): boolean {
  const webApp = getWebApp();
  return typeof webApp?.shareMessage === 'function';
}

export function sharePreparedMessage(
  preparedMessageId: string,
  onComplete?: (sent: boolean) => void,
): boolean {
  const cleanId = preparedMessageId.trim();
  if (!cleanId) {
    return false;
  }
  const webApp = getWebApp();
  if (typeof webApp?.shareMessage !== 'function') {
    return false;
  }
  try {
    webApp.shareMessage(cleanId, (sent: boolean) => {
      onComplete?.(Boolean(sent));
    });
    return true;
  } catch {
    return false;
  }
}

export function openTelegramShareLink(url: string, text: string): void {
  const shareUrl = `https://t.me/share/url?url=${encodeURIComponent(url)}&text=${encodeURIComponent(text)}`;
  const webApp = getWebApp();
  try {
    if (typeof webApp?.openTelegramLink === 'function') {
      webApp.openTelegramLink(shareUrl);
      return;
    }
  } catch {
    // Fall back to standard browser window.open
  }
  window.open(shareUrl, '_blank', 'noopener,noreferrer');
}
