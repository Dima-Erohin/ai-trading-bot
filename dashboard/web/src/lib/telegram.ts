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

export function isInsideTelegram(): boolean {
  return Boolean(getInitData());
}

export function triggerLightHaptic(): void {
  const webApp = getWebApp();
  try {
    webApp?.HapticFeedback?.impactOccurred?.('light');
  } catch {
    // Ignore outside Telegram Mini App
  }
}
