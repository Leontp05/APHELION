export function OrbitMark({ size = 26, color = "var(--amber)" }: { size?: number; color?: string }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden>
      <ellipse cx="16" cy="16" rx="13" ry="6.5" stroke="rgba(255,255,255,0.35)" strokeWidth="1.1" transform="rotate(-24 16 16)" />
      <circle cx="16" cy="16" r="4.2" stroke={color} strokeWidth="1.3" />
      <circle cx="27.2" cy="9.4" r="2.1" fill={color} />
      <circle cx="16" cy="16" r="1.5" fill={color} />
    </svg>
  );
}

export function SectionHead({
  index,
  kicker,
  title,
  children,
}: {
  index: string;
  kicker: string;
  title: string;
  children?: React.ReactNode;
}) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <div className="mono-label flex items-center gap-3">
          <span className="text-[var(--amber)]">{index}</span>
          <span>{kicker}</span>
        </div>
        <h2 className="display mt-2 text-[28px] text-[var(--text)] md:text-[34px]">{title}</h2>
      </div>
      {children}
    </div>
  );
}

export function Note({ children, className }: { children: React.ReactNode; className?: string }) {
  return (
    <p className={`text-[12.5px] leading-relaxed text-[var(--muted)] ${className ?? ""}`}>{children}</p>
  );
}

export function Stat({
  value,
  label,
  accent,
}: {
  value: string;
  label: string;
  accent?: string;
}) {
  return (
    <div>
      <div className="display text-[30px] leading-none" style={{ color: accent ?? "var(--text)" }}>
        {value}
      </div>
      <div className="mono-label mt-2">{label}</div>
    </div>
  );
}

export function Spinner({ label = "loading" }: { label?: string }) {
  return (
    <div className="flex h-40 items-center justify-center gap-3">
      <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--amber)]" />
      <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--amber)] [animation-delay:150ms]" />
      <span className="h-2 w-2 animate-pulse rounded-full bg-[var(--amber)] [animation-delay:300ms]" />
      <span className="mono-label ml-2 !text-[var(--faint)]">{label}</span>
    </div>
  );
}

/**
 * Honest empty state for when the committed data bundle (web/public/data) is
 * absent — e.g. the site was deployed before the bundle was pushed. The site
 * itself is fine; the recorded flights just are not on this deployment.
 */
export function DataMissing({ label }: { label: string }) {
  return (
    <div className="panel p-10">
      <div className="mono-label text-center !text-[var(--red)]">{label} not found</div>
      <p className="mx-auto mt-4 max-w-[500px] text-center text-[12.5px] leading-relaxed text-[var(--faint)]">
        The recorded-flight data bundle (web/public/data — 84 episodes, maps, time-lapse,
        gallery) is not part of this deployment. It is pushed separately: see the README
        section <span className="text-[var(--muted)]">Deploy on Vercel, step 1</span>. Push it
        once, redeploy, reload.
      </p>
    </div>
  );
}
