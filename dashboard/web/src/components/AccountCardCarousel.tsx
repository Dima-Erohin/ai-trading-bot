import { useCallback, useEffect, useRef } from 'react';
import type { ReactNode } from 'react';
import { ChevronLeft, ChevronRight } from 'lucide-react';
import type { AccountCardModel } from '../lib/selectors';
import type { AccountFilterValue } from '../types/api';

interface AccountCardCarouselProps {
  cards: AccountCardModel[];
  activeAccount: AccountFilterValue;
  onSelectAccount: (account: AccountFilterValue) => void;
  renderCard: (card: AccountCardModel, isActive: boolean, onSelect: () => void) => ReactNode;
  ariaLabel?: string;
}

interface ScrollSnapChangeEvent extends Event {
  snapTargetInline?: Element | null;
}

export function AccountCardCarousel({
  cards,
  activeAccount,
  onSelectAccount,
  renderCard,
  ariaLabel = 'Карусель счетов Qweser',
}: AccountCardCarouselProps) {
  const scrollerRef = useRef<HTMLDivElement | null>(null);
  const cardRefs = useRef<Map<string, HTMLDivElement>>(new Map());
  const programmaticScrollRef = useRef(false);
  const programmaticTimeoutRef = useRef<number | null>(null);
  const lastSwipedAccountRef = useRef<AccountFilterValue | null>(null);
  const activeRef = useRef<AccountFilterValue>(activeAccount);

  activeRef.current = activeAccount;

  const activeIndex = Math.max(
    0,
    cards.findIndex((c) => c.id === activeAccount),
  );

  const scrollCardIntoView = useCallback((accountId: AccountFilterValue, smooth = true) => {
    const scroller = scrollerRef.current;
    const node = cardRefs.current.get(accountId);
    if (!scroller || !node) return;
    if (scroller.scrollWidth <= scroller.clientWidth + 4) return;

    programmaticScrollRef.current = true;
    if (programmaticTimeoutRef.current !== null) {
      window.clearTimeout(programmaticTimeoutRef.current);
    }

    const targetLeft = node.offsetLeft - (scroller.clientWidth - node.clientWidth) / 2;
    scroller.scrollTo({
      left: Math.max(0, targetLeft),
      behavior: smooth ? 'smooth' : 'auto',
    });

    programmaticTimeoutRef.current = window.setTimeout(() => {
      programmaticScrollRef.current = false;
    }, 450);
  }, []);

  const handleSelect = useCallback(
    (accountId: AccountFilterValue) => {
      lastSwipedAccountRef.current = null;
      if (accountId !== activeRef.current) {
        onSelectAccount(accountId);
      }
      scrollCardIntoView(accountId, true);
    },
    [onSelectAccount, scrollCardIntoView],
  );

  useEffect(() => {
    if (lastSwipedAccountRef.current === activeAccount) {
      lastSwipedAccountRef.current = null;
      return;
    }
    scrollCardIntoView(activeAccount, true);
  }, [activeAccount, scrollCardIntoView]);

  useEffect(() => {
    const scroller = scrollerRef.current;
    if (!scroller) return;

    const commitByElement = (el: Element | null | undefined) => {
      if (!el || programmaticScrollRef.current) return;
      const id = el.getAttribute('data-account-id');
      if (id && id !== activeRef.current) {
        lastSwipedAccountRef.current = id;
        onSelectAccount(id);
      }
    };

    const supportsSnapEvents = 'onscrollsnapchange' in HTMLElement.prototype;

    const handleSnapChange = (ev: Event) => {
      const snapEv = ev as ScrollSnapChangeEvent;
      commitByElement(snapEv.snapTargetInline);
    };

    if (supportsSnapEvents) {
      scroller.addEventListener('scrollsnapchange', handleSnapChange);
      return () => {
        scroller.removeEventListener('scrollsnapchange', handleSnapChange);
      };
    }

    let scrollTimer: number | null = null;
    const detectCenteredCard = () => {
      if (programmaticScrollRef.current) return;
      if (scroller.scrollWidth <= scroller.clientWidth + 4) return;
      const rect = scroller.getBoundingClientRect();
      const centerX = rect.left + rect.width / 2;
      let closestId: string | null = null;
      let closestDist = Number.POSITIVE_INFINITY;

      cardRefs.current.forEach((el, id) => {
        const r = el.getBoundingClientRect();
        const cardCenter = r.left + r.width / 2;
        const dist = Math.abs(cardCenter - centerX);
        if (dist < closestDist) {
          closestDist = dist;
          closestId = id;
        }
      });

      if (closestId && closestId !== activeRef.current) {
        lastSwipedAccountRef.current = closestId;
        onSelectAccount(closestId);
      }
    };

    const handleScroll = () => {
      if (programmaticScrollRef.current) return;
      if (scrollTimer !== null) window.clearTimeout(scrollTimer);
      scrollTimer = window.setTimeout(detectCenteredCard, 120);
    };

    scroller.addEventListener('scroll', handleScroll, { passive: true });
    return () => {
      scroller.removeEventListener('scroll', handleScroll);
      if (scrollTimer !== null) window.clearTimeout(scrollTimer);
    };
  }, [onSelectAccount, cards.length]);

  useEffect(() => {
    return () => {
      if (programmaticTimeoutRef.current !== null) {
        window.clearTimeout(programmaticTimeoutRef.current);
      }
    };
  }, []);

  const stepAccount = (delta: number) => {
    if (cards.length <= 1) return;
    const nextIdx = (activeIndex + delta + cards.length) % cards.length;
    handleSelect(cards[nextIdx].id);
  };

  const gridColsClass =
    cards.length === 1
      ? 'md:grid md:grid-cols-1 md:max-w-md md:mx-auto'
      : cards.length === 2
        ? 'md:grid md:grid-cols-2 md:gap-4'
        : 'md:grid md:grid-cols-3 md:gap-4';

  return (
    <section
      aria-label={ariaLabel}
      className="relative w-full"
      onKeyDown={(e) => {
        if (e.key === 'ArrowRight') {
          e.preventDefault();
          stepAccount(1);
        } else if (e.key === 'ArrowLeft') {
          e.preventDefault();
          stepAccount(-1);
        }
      }}
    >
      <div
        ref={scrollerRef}
        tabIndex={0}
        role="region"
        aria-label={ariaLabel}
        className={`no-scrollbar flex snap-x snap-mandatory gap-3 overflow-x-auto scroll-px-4 pb-1 pt-1 focus:outline-none md:overflow-visible md:snap-none ${gridColsClass}`}
      >
        {cards.map((card) => {
          const isActive = card.id === activeAccount;
          return (
            <div
              key={card.id}
              data-account-id={card.id}
              ref={(el) => {
                if (el) cardRefs.current.set(card.id, el);
                else cardRefs.current.delete(card.id);
              }}
              className="w-[87%] shrink-0 snap-center sm:w-[70%] md:w-auto md:shrink"
            >
              {renderCard(card, isActive, () => handleSelect(card.id))}
            </div>
          );
        })}
      </div>

      {cards.length > 1 && (
        <div className="mt-3 flex items-center justify-between gap-3">
          <div className="flex items-center gap-1.5" role="tablist" aria-label="Выбор счёта">
            {cards.map((card) => {
              const isActive = card.id === activeAccount;
              return (
                <button
                  key={card.id}
                  type="button"
                  role="tab"
                  aria-selected={isActive}
                  aria-label={`Выбрать ${card.title}`}
                  onClick={() => handleSelect(card.id)}
                  className="group flex h-6 items-center justify-center rounded-full px-1 focus-visible:outline focus-visible:outline-white/70"
                >
                  <span
                    className={`block rounded-full transition-[width,background-color,opacity] duration-200 ease-[cubic-bezier(0.22,1,0.36,1)] ${
                      isActive
                        ? 'h-1.5 w-7 bg-white shadow-[0_0_10px_rgba(255,255,255,0.45)]'
                        : 'h-1.5 w-1.5 bg-zinc-600 group-hover:bg-zinc-400'
                    }`}
                  />
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-1.5">
            <span className="font-mono text-[11px] tabular-nums text-zinc-500">
              {activeIndex + 1}/{cards.length}
            </span>
            <button
              type="button"
              aria-label="Предыдущий счёт"
              onClick={() => stepAccount(-1)}
              className="inline-flex h-9 w-9 min-h-9 min-w-9 items-center justify-center rounded-lg border border-white/10 bg-zinc-950/80 text-zinc-400 transition-colors duration-150 hover:border-white/25 hover:text-white"
            >
              <ChevronLeft className="h-4 w-4" aria-hidden="true" />
            </button>
            <button
              type="button"
              aria-label="Следующий счёт"
              onClick={() => stepAccount(1)}
              className="inline-flex h-9 w-9 min-h-9 min-w-9 items-center justify-center rounded-lg border border-white/10 bg-zinc-950/80 text-zinc-400 transition-colors duration-150 hover:border-white/25 hover:text-white"
            >
              <ChevronRight className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>
        </div>
      )}
    </section>
  );
}
