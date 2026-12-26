import type { AccountFilterValue, AccountOverview } from '../types/api';

interface AccountFilterProps {
  value: AccountFilterValue;
  accounts: AccountOverview[];
  onChange: (next: AccountFilterValue) => void;
}

export function AccountFilter({ value, accounts, onChange }: AccountFilterProps) {
  const options: Array<{ id: AccountFilterValue; label: string }> = [
    { id: 'all', label: 'Все счета' },
    ...(accounts.length > 0
      ? accounts.map((a) => ({ id: a.account, label: a.label }))
      : [
          { id: 'demo_1pct', label: 'DEMO 1%' },
          { id: 'demo_2pct', label: 'DEMO 2%' },
        ]),
  ];

  return (
    <div
      role="group"
      aria-label="Фильтр торгового счёта"
      className="inline-flex flex-wrap items-center gap-1 rounded-lg border border-slate-200 bg-white p-1"
    >
      {options.map((opt) => {
        const active = value === opt.id;
        return (
          <button
            key={opt.id}
            type="button"
            aria-pressed={active}
            onClick={() => onChange(opt.id)}
            className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
              active
                ? 'bg-slate-900 text-white shadow-xs'
                : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
            }`}
          >
            {opt.label}
          </button>
        );
      })}
    </div>
  );
}
