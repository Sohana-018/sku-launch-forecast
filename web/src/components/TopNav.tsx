import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { NavLink, useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { useArtifacts } from "../lib/ArtifactsContext";
import { useDecisions } from "../lib/decisions";
import { useFilters } from "../lib/filters";

const NAV_ITEMS = [
  { to: "/overview", label: "Overview" },
  { to: "/buy", label: "Order plan" },
  { to: "/new", label: "Add new product" },
  { to: "/holidays", label: "Holiday impact" },
  { to: "/accuracy", label: "Accuracy" },
] as const;

type DrawerIconKey = "overview" | "catalogue" | "review" | "buy" | "new" | "accuracy";

function DrawerIcon({ name }: { name: DrawerIconKey }) {
  const props = {
    width: 16,
    height: 16,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.75,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
    "aria-hidden": true,
  };

  switch (name) {
    case "overview":
      return (
        <svg {...props}>
          <rect x="3" y="3" width="7" height="7" rx="1" />
          <rect x="14" y="3" width="7" height="7" rx="1" />
          <rect x="14" y="14" width="7" height="7" rx="1" />
          <rect x="3" y="14" width="7" height="7" rx="1" />
        </svg>
      );
    case "catalogue":
      return (
        <svg {...props}>
          <path d="M4 6h16M4 12h16M4 18h10" />
        </svg>
      );
    case "review":
      return (
        <svg {...props}>
          <circle cx="12" cy="12" r="9" />
          <path d="M12 8v4l2.5 2.5" />
        </svg>
      );
    case "buy":
      return (
        <svg {...props}>
          <path d="M6 2 3 6v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2V6l-3-4Z" />
          <path d="M3 6h18" />
          <path d="M16 10a4 4 0 0 1-8 0" />
        </svg>
      );
    case "new":
      return (
        <svg {...props}>
          <path d="M12 5v14M5 12h14" />
        </svg>
      );
    case "accuracy":
      return (
        <svg {...props}>
          <path d="M3 3v18h18" />
          <path d="m7 14 4-4 4 4 5-6" />
        </svg>
      );
  }
}

const THEME_STORAGE_KEY = "launchline-theme";

function getInitialTheme(): "dark" | "light" {
  try {
    const saved = localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    // ignore storage failures
  }
  return "light";
}

export default function TopNav() {
  const [searchParams] = useSearchParams();
  const location = useLocation();
  const navigate = useNavigate();
  const { cu, co, query, allRows, totalCount, setCu, setCo, setQuery } = useFilters();
  const { data } = useArtifacts();
  const [decisions] = useDecisions();
  const [costsOpen, setCostsOpen] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [theme, setTheme] = useState<"dark" | "light">(getInitialTheme);
  const popoverRef = useRef<HTMLDivElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);

  const search = searchParams.toString();
  const suffix = search ? `?${search}` : "";

  const pendingQueueCount = useMemo(() => {
    const queue = data?.leastConfident ?? [];
    let pending = 0;
    for (const row of queue) {
      if (!Object.prototype.hasOwnProperty.call(decisions, row.sku_id)) {
        pending += 1;
      }
    }
    return pending;
  }, [data, decisions]);

  const drawerGroups = useMemo<
    {
      heading: string;
      items: {
        to: string;
        matchPath: string;
        matchHash?: string;
        icon: DrawerIconKey;
        label: string;
        hint: string;
        badge?: ReactNode;
      }[];
    }[]
  >(
    () => [
      {
        heading: "Workspace",
        items: [
          {
            to: "/overview",
            matchPath: "/overview",
            icon: "overview",
            label: "Launch overview",
            hint: "Summary & buffer comparison",
          },
          {
            to: "/overview#review-queue",
            matchPath: "/overview",
            matchHash: "#review-queue",
            icon: "review",
            label: "Priority review queue",
            hint: "Widest forecast ranges",
            badge: pendingQueueCount > 0 ? String(pendingQueueCount) : "Done",
          },
          {
            to: "/overview#catalogue",
            matchPath: "/overview",
            matchHash: "#catalogue",
            icon: "catalogue",
            label: "Catalogue",
            hint: "Paginated launch table",
            badge: totalCount > 0 ? String(totalCount) : undefined,
          },
        ],
      },
      {
        heading: "Planning",
        items: [
          {
            to: "/buy",
            matchPath: "/buy",
            icon: "buy",
            label: "Order plan",
            hint: "Pack rounding & budgets",
          },
          {
            to: "/new",
            matchPath: "/new",
            icon: "new",
            label: "Add new product",
            hint: "Single-SKU estimate flow",
          },
        ],
      },
      {
        heading: "Validation",
        items: [
          {
            to: "/holidays",
            matchPath: "/holidays",
            icon: "review",
            label: "Holiday impact",
            hint: "Flagged-week demand lift",
          },
          {
            to: "/accuracy",
            matchPath: "/accuracy",
            icon: "accuracy",
            label: "Accuracy",
            hint: "Rolling origins & CIs",
            badge: "O1–O4",
          },
        ],
      },
    ],
    [pendingQueueCount, totalCount],
  );

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignore storage failures
    }
  }, [theme]);

  useEffect(() => {
    function handleKeyDown(e: KeyboardEvent) {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        searchInputRef.current?.focus();
      } else if (e.key === "Escape") {
        setCostsOpen(false);
        setDrawerOpen(false);
      }
    }

    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, []);

  useEffect(() => {
    if (!costsOpen) return;

    function handleClickOutside(e: MouseEvent) {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        setCostsOpen(false);
      }
    }

    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, [costsOpen]);

  function handleDrawerLink(target: string) {
    setDrawerOpen(false);
    const [path, hash] = target.split("#");
    navigate(`${path}${suffix}${hash ? `#${hash}` : ""}`);
    if (hash) {
      window.setTimeout(() => {
        document.getElementById(hash)?.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 60);
    }
  }

  let animIndex = 0;

  return (
    <>
      <header className="top-nav">
        <div className="top-nav-inner">
          <div className="top-nav-left">
            <button
              type="button"
              className="drawer-trigger"
              aria-label="Open navigation menu"
              aria-expanded={drawerOpen}
              onClick={() => setDrawerOpen(true)}
            >
              <span className="drawer-trigger-bars" aria-hidden="true">
                <span />
                <span />
                <span />
              </span>
            </button>

            <NavLink to={`/overview${suffix}`} className="top-nav-brand">
              <span className="top-nav-mark" aria-hidden="true">
                <span />
                <span />
                <span />
              </span>
              <span className="top-nav-brand-name">Launchline</span>
            </NavLink>

            <nav className="top-nav-links" aria-label="Primary">
              {NAV_ITEMS.map((item) => (
                <NavLink
                  key={item.to}
                  to={`${item.to}${suffix}`}
                  className={({ isActive }) =>
                    isActive ? "top-nav-link is-active" : "top-nav-link"
                  }
                >
                  {item.label}
                </NavLink>
              ))}
            </nav>
          </div>

          <div className="top-nav-right">
            <label className="top-nav-search">
              <span className="sr-only">Search SKU or name</span>
              <input
                ref={searchInputRef}
                type="search"
                aria-label="Quick search"
                list="topnav-product-names"
                placeholder="Search name or SKU..."
                value={query}
                onChange={(e) => setQuery(e.target.value)}
              />
              <kbd className="top-nav-kbd" aria-hidden="true">
                Ctrl K
              </kbd>
              <datalist id="topnav-product-names">
                {allRows.map((row) => (
                  <option key={row.sku_id} value={row.sku_name}>
                    {row.sku_id}
                  </option>
                ))}
              </datalist>
            </label>

            <div className="cost-anchor" ref={popoverRef}>
              <button
                type="button"
                className={costsOpen ? "cost-trigger is-open" : "cost-trigger"}
                aria-expanded={costsOpen}
                aria-controls="cost-weights-popover"
                onClick={() => setCostsOpen((open) => !open)}
              >
                <span className="cost-trigger-label">Costs</span>
                <span className="cost-trigger-values">
                  {cu} / {co}
                </span>
              </button>

              {costsOpen && (
                <div
                  id="cost-weights-popover"
                  className="cost-popover"
                  role="dialog"
                  aria-label="Cost weights"
                >
                  <p className="cost-popover-note">
                    Relative penalty per unit missed (stockout) vs left unsold (leftover).
                  </p>
                  <div className="cost-popover-grid">
                    <label className="filter-field">
                      <span className="filter-label">Stockout cost</span>
                      <input
                        type="number"
                        aria-label="Stockout cost weight"
                        min={0}
                        step={1}
                        value={cu}
                        onChange={(e) => {
                          const next = Number(e.target.value);
                          if (Number.isFinite(next) && next >= 0) setCu(next);
                        }}
                      />
                    </label>

                    <label className="filter-field">
                      <span className="filter-label">Leftover cost</span>
                      <input
                        type="number"
                        aria-label="Leftover cost weight"
                        min={0}
                        step={1}
                        value={co}
                        onChange={(e) => {
                          const next = Number(e.target.value);
                          if (Number.isFinite(next) && next >= 0) setCo(next);
                        }}
                      />
                    </label>
                  </div>
                  <div className="cost-popover-footer">
                    <span className="cost-popover-source">R4 final · 8-week horizon</span>
                    <button
                      type="button"
                      className="btn-secondary btn-sm"
                      onClick={() => setCostsOpen(false)}
                    >
                      Done
                    </button>
                  </div>
                </div>
              )}
            </div>

            <button
              type="button"
              className="theme-toggle"
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
            >
              {theme === "dark" ? "☀" : "☾"}
            </button>
          </div>
        </div>
      </header>

      <div
        className={drawerOpen ? "drawer-backdrop is-open" : "drawer-backdrop"}
        aria-hidden={!drawerOpen}
        onClick={() => setDrawerOpen(false)}
      />

      <aside
        className={drawerOpen ? "drawer-panel is-open" : "drawer-panel"}
        aria-label="Workspace navigation drawer"
        aria-hidden={!drawerOpen}
      >
        <div className="drawer-header">
          <div className="top-nav-brand">
            <span className="top-nav-mark" aria-hidden="true">
              <span />
              <span />
              <span />
            </span>
            <div>
              <span className="top-nav-brand-name">Launchline</span>
              <span className="drawer-brand-sub">Demand &amp; buy planner</span>
            </div>
          </div>
          <button
            type="button"
            className="drawer-close"
            aria-label="Close navigation menu"
            onClick={() => setDrawerOpen(false)}
          >
            ✕
          </button>
        </div>

        <div className="drawer-body">
          {drawerGroups.map((group) => (
            <div key={group.heading} className="drawer-group">
              <span className="drawer-group-title">{group.heading}</span>
              <div className="drawer-group-list">
                {group.items.map((item) => {
                  const delay = `${animIndex * 32}ms`;
                  animIndex += 1;
                  const isActive = item.matchHash
                    ? location.pathname === item.matchPath && location.hash === item.matchHash
                    : location.pathname === item.matchPath && !location.hash;

                  return (
                    <button
                      key={item.label}
                      type="button"
                      className={isActive ? "drawer-item is-active" : "drawer-item"}
                      style={{ transitionDelay: drawerOpen ? delay : "0ms" }}
                      onClick={() => handleDrawerLink(item.to)}
                    >
                      <span className="drawer-item-icon">
                        <DrawerIcon name={item.icon} />
                      </span>
                      <span className="drawer-item-copy">
                        <span className="drawer-item-label">{item.label}</span>
                        <span className="drawer-item-hint">{item.hint}</span>
                      </span>
                      {item.badge && <span className="drawer-item-badge">{item.badge}</span>}
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </div>

        <div className="drawer-footer">
          <span className="drawer-footer-dot" aria-hidden="true" />
          <div>
            <strong>R4 final snapshot</strong>
            <span>Conformal bands · 8-week horizon</span>
          </div>
        </div>
      </aside>
    </>
  );
}
